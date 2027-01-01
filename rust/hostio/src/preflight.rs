use super::{Format, ModelFile, PLE_TENSOR, Tensor, ggml, invalid};
use std::io::{Error, Result};

const VOCAB: u64 = 248_320;
const HIDDEN: u64 = 2048;
const PLE_ROWS: u64 = 160_003_584;

// Types dispatched by the IQ backend for routed experts.
fn expert_type(t: u32) -> bool {
    matches!(t, 2 | 8 | 12..=14 | 16..=18 | 20..=23 | 29)
}

// GGUF may pad the outer dimensions with ones. The reader reverses GGUF axes.
fn matches_shape(format: Format, actual: &[u64], expected: &[u64]) -> bool {
    actual == expected
        || (format == Format::Gguf(3)
            && actual
                .strip_suffix(expected)
                .is_some_and(|outer| outer.iter().all(|&d| d == 1)))
}

impl ModelFile {
    fn names(&self, prefix: &str, names: &str) -> Result<()> {
        for suffix in names.split_ascii_whitespace() {
            let key = format!("{prefix}{suffix}");
            if self.require(&key)?.nbytes.is_none() {
                return Err(invalid(format!("unsupported GGML type for {key}")));
            }
        }
        Ok(())
    }

    fn shaped(&self, name: &str, shape: &[u64]) -> Result<&Tensor> {
        let t = self.require(name)?;
        if !matches_shape(self.format, &t.shape, shape) || t.nbytes.is_none() {
            return Err(invalid(format!(
                "wrong shape or unsupported type for {name}"
            )));
        }
        Ok(t)
    }

    fn validate_ple(&self) -> Result<()> {
        let p = self.ple_metadata();
        if (p.multipliers.len(), p.offsets.len(), p.vocab_sizes.len()) != (3, 16, 16) {
            return Err(invalid("expected Qwen4 PLE arrays of length 3,16,16"));
        }
        for (&offset, &rows) in p.offsets.iter().zip(&p.vocab_sizes) {
            if offset < 0 || rows <= 0 || rows > PLE_ROWS as i64 - offset {
                return Err(invalid("PLE head range exceeds the lookup table"));
            }
        }
        Ok(())
    }

    fn gguf_trunk(&self) -> Result<()> {
        if self.format != Format::Gguf(3) {
            return Err(invalid("expected GGUF v3 trunk"));
        }
        // Match the three conversion paths in gguf_trunk.hpp.
        let f32_source = |t| matches!(t, 0 | 1 | 30);
        let bf16_source = |t| matches!(t, 0 | 1 | 2 | 8 | 12..=14 | 20 | 23 | 30);
        let dense = |t| matches!(t, 0 | 1 | 30) || expert_type(t);
        let check = |key: &str, shape: &[u64], accepts: fn(u32) -> bool| -> Result<()> {
            let t = self.shaped(key, shape)?;
            if !accepts(t.dtype) {
                return Err(invalid(format!("unsupported GGML type for {key}")));
            }
            Ok(())
        };
        check("token_embd.weight", &[VOCAB, HIDDEN], bf16_source)?;
        check("output.weight", &[VOCAB, HIDDEN], dense)?;
        check("output_hc_norm.weight", &[8192], f32_source)?;
        check("output_hc_down.weight", &[256, 8192], bf16_source)?;
        check("output_hc_up.weight", &[8192, 256], bf16_source)?;
        check("blk.1.ple_key.weight", &[8192, HIDDEN], bf16_source)?;
        check("blk.1.ple_value.weight", &[HIDDEN, HIDDEN], bf16_source)?;
        for kind in ["key", "query", "conv"] {
            check(
                &format!("blk.1.ple_norm_{kind}.weight"),
                &[8192],
                f32_source,
            )?;
        }
        check("blk.1.ple_conv1d.weight", &[8192, 4], bf16_source)?;
        for layer in 0..40 {
            let p = format!("blk.{layer}.");
            let need =
                |name: &str, shape: &[u64], accepts| check(&format!("{p}{name}"), shape, accepts);
            for kind in ["attn", "ffn"] {
                need(&format!("hc_{kind}_norm.weight"), &[8192], f32_source)?;
                need(
                    &format!("hc_{kind}_down_inject.weight"),
                    &[260, 8192],
                    dense,
                )?;
                need(&format!("hc_{kind}_up.weight"), &[8192, 256], dense)?;
            }
            if layer % 4 == 3 {
                need("attn_q.weight", &[8192, HIDDEN], dense)?;
                need("attn_k.weight", &[512, HIDDEN], dense)?;
                need("attn_v.weight", &[512, HIDDEN], dense)?;
                need("attn_output.weight", &[HIDDEN, 4096], dense)?;
                need("indexer.q_proj.weight", &[512, HIDDEN], bf16_source)?;
                need("indexer.k_proj.weight", &[128, HIDDEN], bf16_source)?;
                for kind in ["q", "k"] {
                    need(&format!("attn_{kind}_norm.weight"), &[256], f32_source)?;
                    need(&format!("indexer.{kind}_norm.weight"), &[128], f32_source)?;
                }
            } else {
                need("attn_qkv_gate.weight", &[12288, HIDDEN], dense)?;
                need("ssm_beta_alpha.weight", &[64, HIDDEN], dense)?;
                need("ssm_conv1d.weight", &[8192, 4], f32_source)?;
                need("ssm_a", &[32], f32_source)?;
                need("ssm_dt.bias", &[32], f32_source)?;
                need("ssm_norm.weight", &[128], f32_source)?;
                need("ssm_out.weight", &[HIDDEN, 4096], dense)?;
            }
            need("ffn_gate_inp.weight", &[256, HIDDEN], dense)?;
            need("ffn_gate_inp_shexp.weight", &[HIDDEN], f32_source)?;
            need("ffn_gate_shexp.weight", &[512, HIDDEN], dense)?;
            need("ffn_up_shexp.weight", &[512, HIDDEN], dense)?;
            need("ffn_down_shexp.weight", &[HIDDEN, 512], dense)?;
            let gate_up_shape = &[256, 512, HIDDEN];
            let gate = self.shaped(&format!("{p}ffn_gate_exps.weight"), gate_up_shape)?;
            let up = self.shaped(&format!("{p}ffn_up_exps.weight"), gate_up_shape)?;
            let down = self.shaped(&format!("{p}ffn_down_exps.weight"), &[256, HIDDEN, 512])?;
            if gate.dtype != up.dtype || !expert_type(gate.dtype) || !expert_type(down.dtype) {
                return Err(invalid(format!(
                    "unsupported or inconsistent expert types in layer {layer}"
                )));
            }
        }
        Ok(())
    }

    fn iq_expert(&mut self, prefix: &str) -> Result<()> {
        let mut raw = [0; 56];
        self.read_tensor_at(&format!("{prefix}moe.meta"), 0, &mut raw)?;
        let [gate, down, g_row, d_row, up_at, down_at, stride] =
            std::array::from_fn(|i| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()));
        let row = |kind: u64, cols: u64| -> Result<u64> {
            let t = u32::try_from(kind)
                .ok()
                .filter(|&t| expert_type(t))
                .and_then(ggml)
                .ok_or_else(|| invalid(format!("unsupported expert type in {prefix}moe.meta")))?;
            Ok(cols / t.0 * t.1)
        };
        if g_row != row(gate, HIDDEN)?
            || d_row != row(down, 512)?
            || up_at < g_row * 512
            || down_at < up_at
            || down_at - up_at < g_row * 512
            || stride < down_at
            || stride - down_at < d_row * HIDDEN
        {
            return Err(invalid(format!(
                "invalid expert offsets or strides in {prefix}moe.meta"
            )));
        }
        self.shaped(&format!("{prefix}moe.blobs"), &[256, stride])?;
        Ok(())
    }

    fn packed_trunk(&mut self) -> Result<()> {
        let black = self.format == Format::Q4B;
        let embed = self.shaped("embed_tokens", &[VOCAB, HIDDEN])?;
        let head = self.shaped("lm_head", &[VOCAB, HIDDEN])?;
        if black && (embed.dtype != 0 || head.dtype != 0)
            || !black
                && (embed.dtype != 30 || !(matches!(head.dtype, 0 | 30) || expert_type(head.dtype)))
        {
            return Err(invalid("unexpected embedding or LM head dtype"));
        }
        self.names(
            "ple.",
            "key_proj value_proj norm_key norm_query norm_conv conv1d",
        )?;
        if black {
            self.names("", "lm_head_fp8.w lm_head_fp8.s hc_mixer.norm hc_mixer.down hc_mixer.up ple.weight_scale")?;
        } else {
            self.names("output_hc.", "norm down up")?;
        }
        for layer in 0..40 {
            let p = format!("L{layer}.");
            self.names(&p, "ahc.norm ahc.up mhc.norm mhc.up moe.router moe.sh_gate")?;
            if black {
                self.names(
                    &p,
                    "ahc.down ahc.inj mhc.down mhc.inj moe.sh_gu moe.sh_down",
                )?;
                for (key, dtype, shape) in [
                    ("gu_w", 3, &[256, 1024, 1024][..]),
                    ("gu_s", 2, &[256, 1024, 128]),
                    ("gu_s2", 1, &[256, 2]),
                    ("dn_w", 3, &[256, 2048, 256]),
                    ("dn_s", 2, &[256, 2048, 32]),
                    ("dn_s2", 1, &[256]),
                ] {
                    let name = format!("{p}moe.{key}");
                    if self.shaped(&name, shape)?.dtype != dtype {
                        return Err(invalid(format!("unexpected NVFP4 bank type for {name}")));
                    }
                }
            } else {
                self.names(&p, "ahc.down_inj mhc.down_inj moe.sh_g moe.sh_u moe.sh_d")?;
                self.iq_expert(&p)?;
            }
            if layer % 4 == 3 {
                self.names(
                    &p,
                    "attn.q_norm attn.k_norm attn.idx_qk attn.idx_qn attn.idx_kn",
                )?;
                self.names(
                    &p,
                    if black {
                        "attn.qkv.w attn.qkv.s attn.o.w attn.o.s"
                    } else {
                        "attn.q attn.k attn.v attn.o"
                    },
                )?;
            } else {
                self.names(&p, "gdn.conv gdn.neg_A gdn.dt_bias gdn.norm")?;
                self.names(
                    &p,
                    if black {
                        "gdn.qkvz.w gdn.qkvz.s gdn.ba.w gdn.out.w gdn.out.s"
                    } else {
                        "gdn.qkvz gdn.ba gdn.out"
                    },
                )?;
            }
        }
        Ok(())
    }

    fn draft(&self, target: Option<Format>) -> Result<()> {
        let black = self.format == Format::Q4B;
        if matches!(self.format, Format::Gguf(_))
            || target.is_some_and(|t| (t == Format::Q4B) != black)
        {
            return Err(invalid("DFlash2 requires Q4IQ for IQ or Q4B for NVFP4"));
        }
        self.names("", "hidden_norm norm sel.hproj sel.pred_cb sel.succ_cb")?;
        self.names(
            "",
            if black {
                "fc.bf16 fc.fp8_w fc.fp8_s"
            } else {
                "fc"
            },
        )?;
        for layer in 0..5 {
            let p = format!("D{layer}.");
            self.names(
                &p,
                "in_norm post_norm q_norm k_norm aconv.base aconv.proj mconv.base mconv.proj",
            )?;
            if black {
                for key in ["qkv", "o", "gu", "dn"] {
                    self.names(&format!("{p}{key}."), "bf16 fp8_w fp8_s")?;
                }
            } else {
                self.names(&p, "qkv o gu dn")?;
            }
        }
        Ok(())
    }
}

/// Check explicit model arguments from the built-in worker's complete argv.
/// Paths are relative to the current process. Optional expert profiles retain
/// their native fallback. Backend mode and device checks remain with the engine.
pub fn preflight(args: &[String]) -> Result<()> {
    let mut paths = std::collections::HashMap::new();
    let mut values = args.iter().skip(1).map(String::as_str);
    while let Some(arg) = values.next() {
        let (key, path) = match arg {
            "--model" | "--ple-gguf" | "--ple-dir" | "--dflash" | "--cvec" | "--mmproj" => (
                arg,
                values
                    .next()
                    .ok_or_else(|| invalid(format!("{arg} expects a path")))?,
            ),
            _ => match arg.strip_prefix("--dflash=") {
                Some(p) => ("--dflash", p),
                None => continue,
            },
        };
        paths.insert(key, path);
    }
    let mut target = None;
    for flag in [
        "--model",
        "--ple-gguf",
        "--ple-dir",
        "--dflash",
        "--cvec",
        "--mmproj",
    ] {
        let Some(&path) = paths.get(flag) else {
            continue;
        };
        let mut check = || -> Result<()> {
            match flag {
                "--model" => {
                    let mut model = ModelFile::open(path)?;
                    target = Some(model.format);
                    model.validate_ple()?;
                    match model.format {
                        Format::Gguf(_) => model.gguf_trunk()?,
                        _ => model.packed_trunk()?,
                    }
                }
                "--ple-gguf" => {
                    let table = ModelFile::open_ple(path)?;
                    if target == Some(Format::Q4B)
                        || table.require(PLE_TENSOR)?.shape[0] != PLE_ROWS
                    {
                        return Err(invalid("expected a Qwen4 IQ PLE table with 160003584 rows"));
                    }
                }
                "--ple-dir" => {
                    if target.is_some_and(|t| t != Format::Q4B) {
                        return Err(invalid("expected a Blackwell PLE safetensors directory"));
                    }
                    super::fp8_ple(path)?;
                }
                "--dflash" => ModelFile::open(path)?.draft(target)?,
                "--cvec" if !path.is_empty() => {
                    let cv = ModelFile::open(path)?;
                    if cv.format != Format::Q4IQ {
                        return Err(invalid("expected Q4IQ control vector"));
                    }
                    cv.names("", "cvec.dirs cvec.scales")?;
                }
                "--mmproj"
                    if !path.is_empty()
                        && !matches!(ModelFile::open(path)?.format, Format::Gguf(_)) =>
                {
                    return Err(invalid("expected a GGUF vision projection"));
                }
                _ => {}
            }
            Ok(())
        };
        check().map_err(|e| Error::new(e.kind(), format!("{flag} {path}: {e}")))?;
    }
    Ok(())
}

#[test]
fn only_gguf_trunks_allow_extra_outer_unit_dimensions() {
    let gguf = Format::Gguf(3);
    assert!(matches_shape(gguf, &[1, 1, 1, 8192], &[8192]));
    assert!(matches_shape(
        gguf,
        &[1, 256, 512, HIDDEN],
        &[256, 512, HIDDEN]
    ));
    let matrix = &[VOCAB, HIDDEN];
    let padded = &[1, 1, VOCAB, HIDDEN];
    assert!(matches_shape(gguf, padded, matrix));
    assert!(!matches_shape(gguf, &[2, 1, VOCAB, HIDDEN], matrix));
    assert!(!matches_shape(gguf, &[VOCAB, 1, HIDDEN], matrix));
    assert!(!matches_shape(gguf, &[HIDDEN], matrix));
    for packed in [Format::Q4IQ, Format::Q4B] {
        assert!(matches_shape(packed, matrix, matrix));
        assert!(!matches_shape(packed, padded, matrix));
    }
}
