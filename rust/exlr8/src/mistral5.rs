//! Mistral 5 Nano 95B preview. Model math accepts dequantized inputs.
//! Layout checks and its EXLR8 adapter bind expert projections to shards.
use crate::{invalid, Codebook, Expert, Manifest, Projection};
use serde_json::Value;
use std::io::Result;

mod text;
pub use text::{Nano, MAX_CONTEXT, VOCAB};

mod residual;
pub use residual::{dense_ffn, Connection, Readout, Sublayer};

mod ffn;
pub use ffn::{ffn, FfnInputs};

mod attention;
pub use attention::{sparse_index_row, sparse_mqa_row, MqaCache, MqaWeights};
mod gdp;
pub use gdp::{gdp_head_step, gdp_row, GdpHeadInput, GdpState, GdpWeights};

const EXPERTS: usize = 512;
const TOP: usize = 10;
const SCALE: f32 = 3.16;

#[derive(Debug)]
pub struct Layout {
    routed: Vec<u32>,
    sublayers: Vec<Sublayer>,
}

impl Layout {
    /// Check text architecture and routing invariants in params.json.
    /// This is a structural check. The example also pins the release hashes.
    pub fn from_params(bytes: &[u8]) -> Result<Self> {
        let p: Value = serde_json::from_slice(bytes)?;
        for (key, expected) in [
            ("/dim", ffn::HIDDEN as u64),
            ("/n_layers", 72),
            ("/n_heads", attention::HEADS as u64),
            ("/n_kv_heads", 1),
            ("/head_dim", attention::DIM as u64),
            ("/hidden_dim", residual::DENSE as u64),
            ("/vocab_size", VOCAB as u64),
            ("/max_position_embeddings", MAX_CONTEXT as u64),
            ("/residual/wide_residual/num_residuals", 3),
            ("/gdp/n_qk_heads", 24),
            ("/gdp/n_v_heads", 24),
            ("/gdp/qk_head_dim", 128),
            ("/gdp/v_head_dim", 64),
            ("/gdp/conv_kernel_size", 4),
            ("/gdp/num_householder", 3),
            ("/dsa/topk", attention::TOP_K as u64),
            ("/dsa/n_heads", attention::INDEX_HEADS as u64),
            ("/dsa/head_dim", attention::INDEX_DIM as u64),
            ("/dsa/rope_head_dim", 0),
            ("/moe/num_experts", EXPERTS as u64),
            ("/moe/num_experts_per_tok", TOP as u64),
            ("/moe/num_shared_experts", 1),
            ("/moe/num_expert_groups", 1),
            ("/moe/num_expert_groups_per_tok", 1),
            ("/moe/expert_latent_dim", 768),
            ("/moe/expert_hidden_dim", 4096),
        ] {
            if p.pointer(key).and_then(Value::as_u64) != Some(expected) {
                return Err(invalid(format!("expected {key} = {expected}")));
            }
        }
        for key in [
            "/unemb_logits_in_fp32",
            "/dsa/match_nope",
            "/moe/shortcut_moe_pos1",
            "/moe/expert_latent_rms_norm",
            "/moe/use_load_balancing_bias",
        ] {
            if p.pointer(key).and_then(Value::as_bool) != Some(true) {
                return Err(invalid(format!("expected {key} = true")));
            }
        }
        for key in [
            "/ssmax_scaling",
            "/dsa/ssmax_scaling",
            "/tied_embeddings",
            "/lerope",
        ] {
            if p.pointer(key).and_then(Value::as_bool) != Some(false) {
                return Err(invalid(format!("expected {key} = false")));
            }
        }
        if p.pointer("/residual/wide_residual/wide_embedding")
            .and_then(Value::as_bool)
            != Some(false)
        {
            return Err(invalid(
                "expected one embedding repeated across three streams",
            ));
        }
        let text = |key: &str| {
            p.pointer(key)
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("missing string {key}")))
        };
        for (key, expected) in [
            ("/nope", "nope"),
            ("/ffn_type", "squared_relu"),
            ("/moe/router_bias_space", "score"),
            ("/moe/renorm_strategy", "NORMALIZED_SIGMOID"),
        ] {
            if text(key)? != expected {
                return Err(invalid(format!("expected {key} = {expected}")));
            }
        }
        for (key, expected) in [
            ("/moe/routed_scale", SCALE),
            ("/squared_relu_tanh_clamp_scale", ffn::CLAMP),
            ("/norm_eps", ffn::EPS),
            ("/dsa/norm_eps", attention::INDEX_EPS),
            (
                "/residual/wide_residual/retention/max_forget",
                residual::MAX_FORGET,
            ),
        ] {
            if p.pointer(key).and_then(Value::as_f64).map(|x| x as f32) != Some(expected) {
                return Err(invalid(format!("expected {key} = {expected}")));
            }
        }
        Self::pattern(text("/hybrid_layer_pattern")?, text("/dsa/sharing")?)
    }

    fn pattern(pattern: &str, sharing: &str) -> Result<Self> {
        if pattern.len() != 72 {
            return Err(invalid("expected a 72-sublayer hybrid pattern"));
        }
        let mut routed = Vec::new();
        let mut sublayers = Vec::with_capacity(pattern.len());
        let mut indexers = sharing.split(',');
        let (mut gdp, mut mqa, mut dense) = (0, 0, 0);
        let mut mixer = false;
        for (i, ch) in pattern.bytes().enumerate() {
            if indexers.next() != Some(if ch == b'*' { "full" } else { "off" }) {
                return Err(invalid(format!("wrong DSA sharing at sublayer {i}")));
            }
            let id = i as u32;
            sublayers.push(match ch {
                b'M' => {
                    gdp += 1;
                    Sublayer::Gdp(id)
                }
                b'*' => {
                    mqa += 1;
                    Sublayer::SparseMqa(id)
                }
                b'-' if mixer => {
                    dense += 1;
                    Sublayer::Dense(id)
                }
                // Shortcut MoE weights belong to the preceding mixer.
                b'E' if mixer => {
                    routed.push(id - 1);
                    Sublayer::Routed(id - 1)
                }
                _ => return Err(invalid(format!("invalid hybrid sublayer {i}"))),
            });
            mixer = matches!(ch, b'M' | b'*');
        }
        if indexers.next().is_some() || (gdp, mqa, dense) != (32, 8, 4) || routed.len() != 28 {
            return Err(invalid(
                "expected 32 GDP, 8 sparse MQA, 4 dense and 28 routed sublayers",
            ));
        }
        Ok(Self { routed, sublayers })
    }

    /// The manifest's nonconsecutive IDs in execution order.
    pub fn routed_layers(&self) -> &[u32] {
        &self.routed
    }

    /// Check the two-projection layout and allowed widths of the Nano release.
    /// No binary index, checkpoint or tokenizer is opened.
    pub fn check_experts(&self, m: &Manifest) -> Result<()> {
        if !m.layers().eq(self.routed.iter().copied()) {
            return Err(invalid(
                "manifest IDs disagree with the routed mixer sublayers",
            ));
        }
        if m.num_experts() != EXPERTS || !m.has_shared() {
            return Err(invalid(
                "expected 512 routed experts plus one shared expert",
            ));
        }
        // Manifest enforces common dimensions and projection presence within
        // each group. Check both groups in every layer and all routed widths.
        for &id in &self.routed {
            for (expert, hidden) in [(Expert::Routed(0), 768), (Expert::Shared, 3072)] {
                let up = m.matrix(id, expert, Projection::Up)?;
                let down = m.matrix(id, expert, Projection::Down)?;
                if up.shape() != (hidden, 4096)
                    || down.shape() != (4096, hidden)
                    || m.matrix(id, expert, Projection::Gate).is_ok()
                {
                    return Err(invalid(format!(
                        "expected up/down only with H={hidden} and I=4096 at layer {id}"
                    )));
                }
                if expert == Expert::Shared
                    && [up, down].iter().any(|m| {
                        let e = m.encoding();
                        e.codebook() != Codebook::Mul1F16 || e.twice_k() != 12
                    })
                {
                    return Err(invalid(format!(
                        "expected shared K6 mul1-f16 at layer {id}"
                    )));
                }
            }
        }
        if m.routed_counts()
            .keys()
            .any(|e| e.codebook() != Codebook::Pmul1xF16 || !matches!(e.twice_k(), 3 | 4 | 6))
        {
            return Err(invalid("expected routed K1.5, K2 or K3 pmul1x-f16"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pick {
    pub expert: usize,
    pub weight: f32,
}

/// Select ten experts for one token from the shortcut router's pre-sigmoid
/// logits. Score bias affects selection only. The CPU reference breaks ties
/// by ascending expert ID and rejects zero normalization mass.
pub fn route(logits: &[f32], bias: &[f32]) -> Result<[Pick; TOP]> {
    if logits.len() != EXPERTS || bias.len() != EXPERTS {
        return Err(invalid("expected 512 logits and 512 score biases"));
    }
    let mut scores = [0.0; EXPERTS];
    for (i, &x) in logits.iter().enumerate() {
        if !x.is_finite() || !bias[i].is_finite() {
            return Err(invalid(format!("non-finite routing input at expert {i}")));
        }
        let t = (-x.abs()).exp();
        let numerator = if x < 0.0 { t } else { 1.0 };
        scores[i] = numerator / (1.0 + t);
    }
    let mut ids: [usize; EXPERTS] = std::array::from_fn(|i| i);
    let key = |i: usize| scores[i] + bias[i];
    let order = |&a: &usize, &b: &usize| key(b).total_cmp(&key(a)).then(a.cmp(&b));
    let (selected, _, _) = ids.select_nth_unstable_by(TOP, order);
    selected.sort_unstable_by(order);
    let sum: f32 = selected.iter().map(|&i| scores[i]).sum();
    if sum == 0.0 {
        return Err(invalid("zero selected sigmoid mass"));
    }
    Ok(std::array::from_fn(|n| {
        let expert = selected[n];
        Pick {
            expert,
            weight: (scores[expert] / sum) * SCALE,
        }
    }))
}
