#[path = "mistral5/mqa.rs"]
mod mqa;

#[path = "mistral5/residual.rs"]
mod residual;

#[path = "mistral5/ffn.rs"]
mod ffn;

use serde_json::{json, Value};
use tarnik_exlr8::{
    mistral5::{route, Layout},
    Manifest,
};

#[test]
fn selection_bias_does_not_modify_the_normalized_weights() {
    let mut logits = [0.0; 512];
    let mut bias = [0.0; 512];
    assert_eq!(
        route(&logits, &bias).unwrap().map(|p| p.expert),
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    );
    // sigmoid(-ln 3) = 1/4. The score bias moves this expert ahead of
    // the others, but its contribution is still half the weight of each.
    logits[511] = -3.0f32.ln();
    bias[511] = 0.6;
    let selected = route(&logits, &bias).unwrap();
    assert_eq!(selected.map(|p| p.expert), [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert!((selected[0].weight - 3.16 / 19.0).abs() < 1e-6);
    assert!((selected[1].weight - 2.0 * selected[0].weight).abs() < 1e-6);
    assert!((selected.iter().map(|x| x.weight).sum::<f32>() - 3.16).abs() < 1e-6);
}

#[test]
fn invalid_router_inputs_and_zero_normalization_are_rejected() {
    let zeros = [0.; 512];
    assert!(route(&[], &zeros).is_err());
    assert!(route(&zeros, &zeros[1..]).is_err());
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut invalid = zeros;
        invalid[511] = value;
        assert!(route(&invalid, &zeros).is_err());
        assert!(route(&zeros, &invalid).is_err());
    }
    assert!(route(&[-1000.; 512], &zeros).is_err());
    assert!(route(&[1000.; 512], &zeros)
        .unwrap()
        .iter()
        .all(|p| p.weight.is_finite()));
}

// Synthetic order, different from the published model.
fn params() -> Value {
    let pattern = [
        "M-".repeat(4),
        "ME".repeat(20),
        "*E".repeat(8),
        "M".repeat(8),
    ]
    .concat();
    let sharing = pattern
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect::<Vec<_>>()
        .join(",");
    json!({
        "dim":3072, "hidden_dim":12288, "vocab_size":262144, "n_layers":72,
        "max_position_embeddings":1048576, "unemb_logits_in_fp32":true,
        "tied_embeddings":false, "lerope":false,
        "n_heads":16, "n_kv_heads":1, "head_dim":256, "nope":"nope", "ssmax_scaling":false,
        "hybrid_layer_pattern":pattern, "residual":{"wide_residual":{
            "num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
        "ffn_type":"squared_relu", "squared_relu_tanh_clamp_scale":16, "norm_eps":1e-5,
        "gdp":{"n_qk_heads":24, "n_v_heads":24, "qk_head_dim":128, "v_head_dim":64,
               "conv_kernel_size":4, "num_householder":3},
        "dsa":{"n_heads":4, "head_dim":128, "topk":2048, "rope_head_dim":0, "sharing":sharing,
               "match_nope":true, "ssmax_scaling":false, "norm_eps":1e-6},
        "moe":{"num_experts":512, "num_experts_per_tok":10, "num_shared_experts":1,
               "num_expert_groups":1, "num_expert_groups_per_tok":1, "expert_latent_dim":768,
               "expert_hidden_dim":4096, "shortcut_moe_pos1":true, "expert_latent_rms_norm":true,
               "use_load_balancing_bias":true, "router_bias_space":"score",
               "renorm_strategy":"NORMALIZED_SIGMOID", "routed_scale":3.16}
    })
}

#[test]
fn architecture_and_expert_layout_are_checked_independently() {
    let parse = |p: &Value| Layout::from_params(p.to_string().as_bytes());
    let model = parse(&params()).unwrap();
    assert_eq!(
        model.routed_layers(),
        (8..64).step_by(2).collect::<Vec<_>>()
    );
    for (field, bad) in [
        ("/moe/router_bias_space", json!("logit")),
        ("/max_position_embeddings", json!(0)),
        ("/tied_embeddings", json!(true)),
        ("/unemb_logits_in_fp32", json!(false)),
        ("/lerope", json!(true)),
        ("/norm_eps", json!(1e-6)),
        ("/residual/wide_residual/wide_embedding", json!(true)),
        ("/residual/wide_residual/retention/max_forget", json!(0.2)),
        ("/moe/routed_scale", json!(1.0)),
        ("/dsa/sharing", json!("off")),
        ("/dsa/norm_eps", json!(1e-5)),
        ("/dsa/match_nope", json!(false)),
        ("/ssmax_scaling", json!(true)),
        ("/dsa/ssmax_scaling", json!(true)),
        ("/hybrid_layer_pattern", json!("E")),
    ] {
        let mut p = params();
        *p.pointer_mut(field).unwrap() = bad;
        assert!(parse(&p).is_err());
    }

    let mut m = json!({
        "format":"exlr8-v4-manifest", "set_id":"a".repeat(64), "num_experts":512,
        "hidden_size":768, "moe_intermediate_size":4096, "nh":32,
        "shared_expert":true, "shared_hidden_size":3072,
        "requires":{"trellis":["k2 pmul1x-f16","k6 mul1-f16"],"mixing":"uniform","stores":[]},
        "layers":{}
    });
    for layer in model.routed_layers() {
        m["layers"][layer.to_string()] = json!({"up":2,"down":2,"shared":{"up":6,"down":6}});
    }
    let check =
        |m: &Value| model.check_experts(&Manifest::parse(m.to_string().as_bytes()).unwrap());
    check(&m).unwrap();
    for (field, bad) in [
        ("/hidden_size", json!(896)),
        ("/shared_hidden_size", json!(2048)),
        ("/requires/trellis/0", json!("k2 mul1-f16")),
        ("/requires/trellis/1", json!("k6 pmul1x-f16")),
    ] {
        let mut candidate = m.clone();
        *candidate.pointer_mut(field).unwrap() = bad;
        assert!(check(&candidate).is_err());
    }
    m["layers"]["62"]["gate"] = json!(2);
    assert!(check(&m).is_err());
    m["layers"].as_object_mut().unwrap().remove("62");
    assert!(check(&m).is_err());
}

#[path = "mistral5/gdp.rs"]
mod gdp;
