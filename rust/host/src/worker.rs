//! Persistent CUDA worker. Only an accepted generation replaces the delta base.
use crate::prefix::tarnik_host_prefix_matches;
use std::ffi::{CString, c_char, c_void};
use std::io::{self, BufRead, Write};
use std::str::FromStr;

#[repr(C)]
#[derive(Default)]
struct Generation {
    prompt: *const i64,
    stops: *const i64,
    length: usize,
    stop_count: usize,
    suffix: usize,
    offset: usize,
    request_id: u64,
    seed: u64,
    mode: i32,
    max_new: i32,
    top_k: i32,
    temp: f32,
    top_p: f32,
    presence: f32,
    frequency: f32,
    repetition: f32,
    min_p: f32,
    sampled: bool,
    resume: bool,
    default_stops: bool,
}

type Dispatch = unsafe extern "C" fn(*mut c_void, *const Generation, *const c_char, usize) -> i32;
type Parsed<T> = Result<T, &'static str>;
const BAD: &str = "bad_request";

fn number<T: FromStr>(s: &str) -> Parsed<T> {
    // std::from_chars rejects unary plus, including for signed fields.
    if s.starts_with('+') {
        return Err(BAD);
    }
    s.parse().map_err(|_| BAD)
}

fn real(s: &str) -> Parsed<f32> {
    // Match the native strtof syntax and rounding, including hexadecimal floats.
    let s = CString::new(s).map_err(|_| BAD)?;
    let mut end = std::ptr::null_mut();
    // SAFETY: s is terminated and end is writable for the duration of strtof.
    let value = unsafe { libc::strtof(s.as_ptr(), &mut end) };
    if !value.is_finite() || end.cast_const() != s.as_ptr().wrapping_add(s.as_bytes().len()) {
        return Err(BAD);
    }
    Ok(value)
}

struct Worker {
    max_seq: usize,
    vocab: i32,
    draft: bool,
    sampling: bool,
    tagged: bool,
    iq: bool,
}

impl Worker {
    fn ids(&self, csv: &str, out: &mut Vec<i64>) -> Parsed<()> {
        let invalid = if self.iq { "invalid_token_id" } else { BAD };
        for item in csv.split(',').filter(|s| !s.is_empty()) {
            let id: i64 = number(item).map_err(|_| invalid)?;
            if !(0..i64::from(self.vocab)).contains(&id) {
                return Err(invalid);
            }
            out.push(id);
        }
        Ok(())
    }

    fn parse(
        &self,
        line: &[u8],
        previous: &[i64],
        prompt: &mut Vec<i64>,
        stops: &mut Vec<i64>,
    ) -> Parsed<Generation> {
        let mut fields = std::str::from_utf8(line)
            .map_err(|_| BAD)?
            .split([' ', '\t'])
            .filter(|s| !s.is_empty());
        let mut next = || fields.next().ok_or(BAD);
        let mut cmd = next()?;
        let mut req = Generation {
            top_p: 1.,
            repetition: 1.,
            ..Default::default()
        };
        if cmd == "REQ" {
            req.request_id = number(next()?)?;
            if !self.tagged || req.request_id == 0 {
                return Err(BAD);
            }
            cmd = next()?;
        }
        let (delta, kind) = match cmd {
            "GEN" => (false, ""),
            "GEN_D" => (true, ""),
            _ => {
                let suffix = cmd.strip_prefix("GEN_").ok_or(BAD)?;
                let kind = suffix.strip_prefix('D').unwrap_or(suffix);
                if !matches!(kind, "S" | "SP" | "SPC" | "SPCR") {
                    return Err(BAD);
                }
                (suffix.starts_with('D'), kind)
            }
        };
        req.sampled = !kind.is_empty();
        req.resume = kind == "SPCR";
        let history = kind.starts_with("SPC");
        if history && !self.sampling {
            return Err("sampling_disabled");
        }
        let mode = next()?;
        req.max_new = number(next()?)?;
        req.mode = match mode {
            "nospec" => 0,
            "dflash2" => 1,
            "hybrid" => 2,
            _ => return Err("invalid_mode"),
        };
        if req.mode != 0 && !self.draft {
            return Err("missing_dflash");
        }
        if req.sampled {
            req.temp = real(next()?)?;
            req.top_p = real(next()?)?;
            req.top_k = number(next()?)?;
            req.seed = number(next()?)?;
        }
        if kind.starts_with("SP") {
            req.presence = real(next()?)?;
            req.frequency = real(next()?)?;
            req.repetition = real(next()?)?;
            req.min_p = real(next()?)?;
        }
        if history {
            req.suffix = number(next()?)?;
        }
        if req.resume {
            req.offset = number(next()?)?;
            if req.offset > req.suffix || req.offset > 1_048_576 {
                return Err(BAD);
            }
        }
        let stop_csv = next()?;
        req.default_stops = stop_csv == "-";
        stops.clear();
        if !req.default_stops {
            self.ids(stop_csv, stops)?;
        }
        let (prefix, crc) = if delta {
            let prefix = number(next()?)?;
            let crc = next()?;
            if crc.starts_with('+') {
                return Err(BAD);
            }
            (prefix, u32::from_str_radix(crc, 16).map_err(|_| BAD)?)
        } else {
            (0, 0)
        };
        let csv = next()?;
        if fields.next().is_some() {
            return Err(BAD);
        }
        // SAFETY: the matcher checks prefix against this live slice before reading.
        if delta
            && !unsafe {
                tarnik_host_prefix_matches(previous.as_ptr(), previous.len(), prefix, crc)
            }
        {
            return Err("prefix_mismatch");
        }
        prompt.clear();
        prompt.extend_from_slice(&previous[..prefix]);
        if !delta || csv != "-" {
            self.ids(csv, prompt)?;
        }
        if prompt.is_empty() {
            return Err("empty_prompt");
        }
        if req.suffix > prompt.len() {
            return Err(BAD);
        }
        req.length = prompt.len();
        req.stop_count = stops.len();
        req.prompt = prompt.as_ptr();
        req.stops = stops.as_ptr();
        Ok(req)
    }

    fn run(
        &self,
        mut input: impl BufRead,
        mut output: impl Write,
        mut dispatch: impl FnMut(Option<&Generation>, &[u8]) -> i32,
    ) -> io::Result<()> {
        let (mut previous, mut prompt, mut stops, mut line) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line)? == 0 {
                break;
            }
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if line.is_empty() {
                continue;
            }
            if line == b"QUIT" {
                break;
            }
            let cmd = line
                .split(|b| matches!(b, b' ' | b'\t'))
                .find(|s| !s.is_empty());
            if self.iq && matches!(cmd, Some(b"IMG" | b"IMG2")) {
                if dispatch(None, &line) < 0 {
                    return Err(io::Error::other("image dispatch failed"));
                }
                continue;
            }
            let parsed = self.parse(&line, &previous, &mut prompt, &mut stops);
            let error = match parsed {
                Ok(mut req) if req.length + 16 < self.max_seq => {
                    req.max_new = req
                        .max_new
                        .clamp(1, (self.max_seq - req.length - 16) as i32);
                    match dispatch(Some(&req), &[]) {
                        0 => std::mem::swap(&mut previous, &mut prompt),
                        1 => (), // Failed growth does not invalidate the last accepted prompt.
                        2 => previous.clear(),
                        _ => return Err(io::Error::other("generation dispatch failed")),
                    }
                    continue;
                }
                Ok(req) => format!("prompt_too_long {} {}", req.length, self.max_seq),
                Err(message) => message.to_owned(),
            };
            if self.iq && dispatch(None, &[]) < 0 {
                return Err(io::Error::other("image reset failed"));
            }
            writeln!(output, "ERR {error}")?;
            output.flush()?;
        }
        Ok(())
    }
}

/// # Safety
/// The worker exclusively owns stdin. The synchronous callback must not unwind,
/// mutate or retain request data. Its context must live until this call returns.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_serve(
    context: *mut c_void,
    dispatch: Option<Dispatch>,
    max_seq: i32,
    vocab: i32,
    draft: bool,
    sampling: bool,
    tagged: bool,
    iq: bool,
) -> i32 {
    let Some(dispatch) = dispatch else { return 1 };
    if max_seq < 1 || vocab < 1 {
        return 1;
    }
    let worker = Worker {
        max_seq: max_seq as usize,
        vocab,
        draft,
        sampling,
        tagged,
        iq,
    };
    // Older launchers scan the executable for GEN_S before enabling sampling.
    let _ = writeln!(
        io::stderr(),
        "[rust-host] GEN_S sampling enabled={sampling}"
    );
    let result = worker.run(io::stdin().lock(), io::stdout(), |req, image| {
        // SAFETY: prompt and stops remain live and unchanged during the call.
        unsafe {
            dispatch(
                context,
                req.map_or(std::ptr::null(), std::ptr::from_ref),
                image.as_ptr().cast(),
                image.len(),
            )
        }
    });
    if let Err(e) = result {
        eprintln!("worker: {e}");
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_generation_preserves_delta_but_cancel_discards_it() {
        let worker = Worker {
            max_seq: 20,
            vocab: 16,
            draft: false,
            sampling: true,
            tagged: true,
            iq: true,
        };
        let input = b"GEN nospec 50 - 7,8,7\nIMG placeholder\nGEN nospec 1 - 7,8,7,9\nGEN nospec 1 - 9\nREQ 4 GEN_D nospec 2 - 3 eb0f6b01 -\nGEN_D nospec 2 - 3 eb0f6b01 -\n";
        let mut errors = Vec::new();
        let mut actions = Vec::new();
        worker
            .run(&input[..], &mut errors, |req, image| {
                if let Some(req) = req {
                    assert_eq!(req.max_new, 1);
                    actions.push(req.request_id as i32);
                    if req.request_id == 4 {
                        return 2;
                    }
                    if req.length == 1 {
                        return 1;
                    }
                } else {
                    actions.push(if image.is_empty() { -1 } else { -2 });
                }
                0
            })
            .unwrap();
        assert_eq!(actions, [0, -2, -1, 0, 4, -1]);
        assert_eq!(errors, b"ERR prompt_too_long 4 20\nERR prefix_mismatch\n");
    }
}
