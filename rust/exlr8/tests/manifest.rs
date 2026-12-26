use serde_json::{json, Value};
use tarnik_exlr8::{Codebook, Expert, Manifest, Projection::*};

fn document() -> Value {
    json!({
        "format":"exlr8-v4-manifest", "set_id":"a".repeat(64),
        "hidden_size":768, "shared_hidden_size":3072, "shared_expert":true,
        "moe_intermediate_size":4096, "nh":32, "num_experts":2,
        "requires":{"trellis":["k1p5 pmul1x-f16", "k2 pmul1x-f16", "k3 pmul1x-f16", "k6 mul1-f16"],
                    "mixing":"per_expert", "stores":[]},
        "layers":{
            "5":{"up":[1.5,2], "down":[3,2], "shared":{"up":6,"down":6}},
            "12":{"up":3, "down":2, "shared":{"up":6,"down":6}}
        }
    })
}

fn parse(doc: Value) -> std::io::Result<Manifest> {
    Manifest::parse(&serde_json::to_vec(&doc)?)
}

#[test]
fn nonconsecutive_layers_and_independent_projection_widths() {
    let m = parse(document()).unwrap();
    assert_eq!(m.layers().collect::<Vec<_>>(), [5, 12]);
    assert_eq!(m.routed_counts().values().sum::<u128>(), 8);
    let a = Expert::Routed(0);
    let b = Expert::Routed(1);
    for (l, e, p, size) in [
        (5, a, Up, 18432),
        (5, a, Down, 36864),
        (5, b, Up, 24576),
        (12, b, Up, 36864),
        (12, b, Down, 24576),
        (5, Expert::Shared, Up, 294912),
    ] {
        assert_eq!(m.matrix(l, e, p).unwrap().unit_bytes(), size);
    }
    let shared = m.matrix(5, Expert::Shared, Down).unwrap();
    assert_eq!(shared.shape(), (4096, 3072));
    assert_eq!(shared.encoding().codebook(), Codebook::Mul1F16);
    assert!(m.matrix(0, a, Up).is_err());
    assert!(m.matrix(5, a, Gate).is_err());
    assert!(m.matrix(5, Expert::Routed(2), Up).is_err());
}

#[test]
fn three_projection_and_uniform_manifests() {
    let mut d = document();
    d["requires"] =
        json!({"trellis":["k5 mul1-f16","k6 mul1-f16"],"mixing":"per_projection","stores":[]});
    d.as_object_mut().unwrap().remove("shared_expert");
    d.as_object_mut().unwrap().remove("shared_hidden_size");
    d["layers"] = json!({"0":{"gate":5,"up":5,"down":6}});
    let m = parse(d.clone()).unwrap();
    assert_eq!(
        m.matrix(0, Expert::Routed(1), Gate)
            .unwrap()
            .encoding()
            .twice_k(),
        10
    );
    assert!(m.matrix(0, Expert::Shared, Down).is_err());
    d["requires"]["mixing"] = json!("uniform");
    assert!(parse(d.clone()).is_err());
    d["requires"]["trellis"] = json!(["k5 mul1-f16"]);
    d["layers"]["0"]["down"] = json!(5);
    assert!(parse(d).is_ok());
}

#[test]
fn malformed_metadata_and_overflows_are_errors() {
    for (pointer, val) in [
        ("/format", json!("exlr8-v2-manifest")),
        ("/set_id", json!("abcd")),
        ("/num_experts", json!(0)),
        ("/num_experts", json!(-1)),
        ("/num_experts", json!(u64::MAX)),
        ("/nh", json!(31)),
        ("/hidden_size", json!(0)),
        ("/shared_hidden_size", json!(127)),
        ("/hidden_size", json!(u64::MAX - 127)),
        ("/moe_intermediate_size", json!(4095)),
        ("/requires/trellis/0", json!("k1p5 mul1-f16")),
        ("/requires/trellis/0", json!("k2 mul1-f16")),
        ("/requires/stores", json!(["mxfp4"])),
        ("/requires/mixing", json!("none")),
        ("/layers/5/up", json!([1.5])),
        ("/layers/5/down", json!([3, 2, 2])),
        ("/layers/5/up/0", json!(1.25)),
        ("/layers/5/up/0", json!("k2")),
        ("/layers/5/up/0", json!([1.5, 2])),
        ("/layers/5/shared", Value::Null),
        ("/layers/5/shared/down", json!(-2)),
        ("/layers", json!({})),
    ] {
        let mut doc = document();
        *doc.pointer_mut(pointer).unwrap() = val;
        assert!(parse(doc).is_err(), "accepted {pointer}");
    }
    let doc = document().to_string();
    for bad in [
        doc.replace("\"12\":", "\"5\":"),
        doc.replace("\"5\":", "\"4294967296\":"),
        doc.replace("\"nh\":", "\"nh\":32,\"nh\":"),
    ] {
        assert!(Manifest::parse(bad.as_bytes()).is_err());
    }
}
