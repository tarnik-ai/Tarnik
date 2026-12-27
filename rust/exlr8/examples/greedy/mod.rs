//! Shared greedy decoding and logit export for the CPU examples.
mod dump;
pub use dump::dump;
#[cfg(feature = "native-projection")]
mod native;
mod worker;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};
use tarnik_exlr8::Manifest;

#[derive(clap::Args)]
pub struct Decode {
    /// Serve greedy GEN nospec requests over stdin
    #[arg(long, conflicts_with_all = ["max_new_tokens", "logits_out"])]
    pub serve_stdin: bool,
    /// Keep the live sequence for a following request with an identical or extended prefix
    #[arg(long, requires = "serve_stdin")]
    reuse_prefix: bool,
    /// Worker context including the 16-token native reserve
    #[arg(long, requires = "serve_stdin", default_value_t=65536, value_parser=clap::value_parser!(u32).range(18..=super::MAX_CONTEXT as i64))]
    max_seq: u32,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    pub max_new_tokens: u32,
    /// Save the final logits in a new file as little-endian f32 values
    #[arg(long)]
    logits_out: Option<PathBuf>,
    /// Read corpus metadata on stdin and save all teacher-forced rows as f32 Q4LG
    #[arg(long, value_name="FILE", conflicts_with_all = ["serve_stdin", "logits_out", "max_new_tokens"])]
    pub dump_logits: Option<PathBuf>,
    /// Use the linked C++ or CUDA expert projection
    #[cfg(feature = "native-projection")]
    #[arg(long)]
    native_projection: bool,
}

pub fn greedy(logits: &[f32]) -> usize {
    (1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best })
}

impl Decode {
    /// The CLI opens exactly one model and runs it on the calling thread.
    pub fn with_workspace(
        &self,
        run: impl FnOnce() -> Result<(), Box<dyn std::error::Error>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(feature = "native-projection")]
        if self.native_projection {
            unsafe extern "C" {
                fn tarnik_exlr8_projection_scope(enter: u32) -> i32;
            }
            struct Scope<'a>(&'a mut i32);
            impl Drop for Scope<'_> {
                fn drop(&mut self) {
                    // SAFETY: the guard never leaves this synchronous call.
                    *self.0 = unsafe { tarnik_exlr8_projection_scope(0) };
                }
            }
            // SAFETY: no pointers cross the ABI. Nested scopes are rejected.
            if unsafe { tarnik_exlr8_projection_scope(1) } != 0 {
                return Err("nested CUDA projection scope".into());
            }
            let mut released = 0;
            {
                let _scope = Scope(&mut released);
                run()?;
            }
            if released != 0 {
                return Err(format!("CUDA workspace release error {released}").into());
            }
            return Ok(());
        }
        run()
    }

    pub fn configure(&self, manifest: Manifest) -> Manifest {
        #[cfg(feature = "native-projection")]
        if self.native_projection {
            return manifest.with_projector(native::project);
        }
        manifest
    }

    pub fn operator(&self) -> &'static str {
        #[cfg(feature = "native-projection")]
        if self.native_projection {
            return env!("TARNIK_EXLR8_OPERATOR");
        }
        if cfg!(feature = "parallel") {
            "rust-cpu-parallel"
        } else {
            "rust-cpu"
        }
    }

    pub fn run(
        &self,
        profile: &str,
        input_tokens: usize,
        mut logits: Vec<f32>,
        eos: Option<u32>,
        mut step_one: impl FnMut(u32) -> io::Result<Vec<f32>>,
    ) -> io::Result<(Value, Vec<u32>)> {
        let limit = self.max_new_tokens as usize;
        let mut generated = Vec::new();
        let mut scores = Vec::new();
        let mut stop_reason = "length";
        for step in 0..limit {
            let id = greedy(&logits);
            scores.push(logits[id]);
            generated.push(id as u32);
            if Some(id as u32) == eos {
                stop_reason = "eos";
                break;
            }
            if step + 1 < limit {
                logits = step_one(id as u32)?;
            }
        }
        let bytes: Vec<_> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
        if let Some(path) = &self.logits_out {
            fs::File::create_new(path)?.write_all(&bytes)?;
        }
        let result = json!({"profile":profile,"input_tokens":input_tokens,"generated_ids":generated,
        "expert_projection":self.operator(),
        "selected_logits":scores,"stop_reason":stop_reason,
        "final_logits_sha256":format!("{:x}",Sha256::digest(&bytes))});
        Ok((result, generated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_stop_at_first_and_eos_skips_the_next_step() -> io::Result<()> {
        let opts = Decode {
            serve_stdin: false,
            reuse_prefix: false,
            max_seq: 256,
            max_new_tokens: 3,
            logits_out: None,
            dump_logits: None,
            #[cfg(feature = "native-projection")]
            native_projection: false,
        };
        let (result, ids) = opts.run(
            "fixture",
            4,
            vec![-1., -0.2, -0.2, -1.],
            Some(1),
            |_| unreachable!(),
        )?;
        assert_eq!(ids, [1]);
        assert_eq!(result["stop_reason"], "eos");
        Ok(())
    }
}
