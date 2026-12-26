//! Synthetic Qwen4 layer. Only the selected experts and one damaged expert
//! populate their native offsets in the sparse width files.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Seek, SeekFrom, Write};
use tarnik_exlr8::qwen4::{mix, route, Inputs};
use Projection::{Down, Gate, Up};

const H: usize = 2048;
const I: usize = 512;
const N: usize = 256;
const U: usize = I / 128;
const IDS: [usize; 8] = [255, 0, 113, 7, 128, 14, 5, 40];
const BAD: usize = 254;

// Gate/up/down width combinations used by the two public profiles.
// Cycle synthetic expert IDs through the choices, including mixed gate and up.
const HALF: &[[f64; 3]] = &[[4., 3., 4.5], [3., 3., 4.5], [4., 4., 4.5], [3., 4., 4.5]];
const INTEGER: &[[f64; 3]] = &[
    [3., 3., 3.],
    [4., 3., 4.],
    [4., 4., 4.],
    [3., 4., 4.],
    [3., 3., 4.],
    [3., 4., 3.],
];

struct Layer {
    manifest: Manifest,
    index: Shard<fs::File>,
    codes: BTreeMap<Encoding, Shard<fs::File>>,
}

impl Layer {
    fn one(&mut self, id: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.manifest.swiglu(
            5,
            Expert::Routed(id),
            &mut self.index,
            &mut self.codes,
            x,
            y,
        )
    }

    fn mix(&mut self, input: Inputs<'_>) -> Result<Vec<f32>> {
        mix(&self.manifest, 5, &mut self.index, &mut self.codes, input)
    }
}

fn seed(id: usize, p: Projection) -> usize {
    37 * id + 59 * p as usize
}

fn layer(plan: &[[f64; 3]]) -> Result<Layer> {
    use tarnik_exlr8::Codebook::*;
    let (mixing, book, factors) = if plan.len() > 1 {
        ("per_expert", Pmul1xF16, "0x13755EC1 0xF8D9B559")
    } else {
        ("per_projection", Mul1F16, "0x83DCD12D")
    };
    let mut widths = BTreeSet::new();
    for k in plan.iter().flatten() {
        let e = Encoding::new(book, (2. * k) as u8)?;
        widths.insert(format!("{} {}", e.tag(), book.name()));
    }
    let column = |p: usize| {
        if plan.iter().all(|row| row[p] == plan[0][p]) {
            json!(plan[0][p])
        } else {
            json!((0..N)
                .map(|id| plan[id % plan.len()][p])
                .collect::<Vec<_>>())
        }
    };
    let size = if plan.len() > 1 { "24g" } else { "32g" };
    let manifest = Manifest::parse(&serde_json::to_vec(&json!({
        "format":"exlr8-v4-manifest", "set_id": SET, "hidden_size": H,
        "model":"Qwen4MoeForConditionalGeneration", "name":format!("v3-{size}"),
        "dense":{"overrides":[format!("v3-healed-{size}")]},
        "moe_intermediate_size": I, "nh": U, "num_experts": N,
        "requires": {"trellis": widths, "mixing":mixing, "stores":[]},
        "layers": {"5":{"gate":column(0), "up":column(1), "down":column(2)}}
    }))?)?;
    let mut index = File::new();
    for (side, period) in [("in", 3), ("out", 5)] {
        let signs: Vec<_> = (0..H)
            .map(|j| if j % period == 0 { 255 } else { 1 })
            .collect();
        index.add(&format!("signs.{side}"), "I8", &[H], &signs);
    }
    let channels = 0x3000u16.to_le_bytes().repeat(N * I); // 1/8
    let blocks = 0x3400u16.to_le_bytes().repeat(N * H / 128); // 1/4
    let dir = tempfile::tempdir()?;
    for e in manifest.routed_counts().into_keys() {
        let path = dir
            .path()
            .join(format!("exlr8-layer-005.{}.safetensors", e.tag()));
        let mut file = fs::File::create_new(path)?;
        let mut header = File::new();
        let meta = &mut header.header["__metadata__"];
        meta["k"] = json!((f32::from(e.twice_k()) / 2.).to_string());
        meta["codebook"] = json!(format!("{} {factors}", book.name()));
        meta["gate_up_order"] = json!("grouped");
        meta["down_order"] = json!("item128");
        meta["pad_halves"] = json!("false");

        let tag = e.tag();
        let mut offsets = vec![0; N * 3 * U * 16];
        let mut checksums = vec![0; N * 3 * U * 8];
        let mut start = 0;
        for (p, name) in [(Gate, "gate"), (Up, "up"), (Down, "down")] {
            let mut end = start;
            for id in IDS.into_iter().chain([BAD]) {
                let m = manifest.matrix(5, Expert::Routed(id), p)?;
                if m.encoding() != e {
                    continue;
                }
                let size = m.unit_bytes();
                end = start + N * U * size;
                for u in 0..U {
                    let off = (ALIGN + start + (id * U + u) * size) as u64;
                    let mut raw: Vec<_> = (0..size)
                        .map(|j| pattern(seed(id, p) + u * size + j))
                        .collect();
                    let row = (id * 3 + p as usize) * U + u;
                    offsets[16 * row..16 * row + 8].copy_from_slice(&off.to_le_bytes());
                    offsets[16 * row + 8..16 * row + 16]
                        .copy_from_slice(&(size as u64).to_le_bytes());
                    let hash = xxh64(&[&raw[..], &channels[..256], &blocks[..H / 64]].concat(), 0);
                    checksums[8 * row..8 * row + 8].copy_from_slice(&hash.to_le_bytes());
                    if id == BAD && p == Down && u == U - 1 {
                        raw[0] ^= 1;
                    }
                    file.seek(SeekFrom::Start(off))?;
                    file.write_all(&raw)?;
                }
            }
            if start == end {
                continue;
            }
            header.header[format!("trellis.{name}.{}", e.codebook().name())] =
                json!({"dtype":"U8", "shape":[end-start], "data_offsets":[start,end]});
            let (a, b) = if p == Down {
                ("suh", "sv_block")
            } else {
                ("svh", "su_block")
            };
            index.add(&format!("{tag}.{name}.{a}"), "F16", &[N, I], &channels);
            index.add(&format!("{tag}.{name}.{b}"), "F16", &[N, H / 128], &blocks);
            start = end;
        }
        file.rewind()?;
        file.write_all(&header.bytes())?;
        file.set_len((ALIGN + start) as u64)?;
        index.add(&format!("{tag}.index"), "I64", &[N, 3, U, 2], &offsets);
        index.add(&format!("{tag}.checksum"), "U64", &[N, 3, U], &checksums);
    }
    fs::write(
        dir.path().join("exlr8-layer-005.index.safetensors"),
        index.bytes(),
    )?;
    let files = manifest.open_experts(dir.path(), 5)?;
    Ok(Layer {
        manifest,
        index: files.index,
        codes: files.codes,
    })
}

fn dense_expert(manifest: &Manifest, id: usize, x: &[f32]) -> Vec<f64> {
    let project = |p, x: &[f64]| {
        let m = manifest.matrix(5, Expert::Routed(id), p).unwrap();
        let down = p == Down;
        let period = if down { 5 } else { 3 };
        let hidden = (0..H)
            .map(|j| if j % period == 0 { -0.25 } else { 0.25 })
            .collect();
        let inner = vec![0.125; I];
        let diag = if down {
            (inner, hidden)
        } else {
            (hidden, inner)
        };
        dense_with(m, down, x, diag, seed(id, p))
    };
    let x: Vec<_> = x.iter().copied().map(f64::from).collect();
    let act: Vec<_> = project(Gate, &x)
        .into_iter()
        .zip(project(Up, &x))
        .map(|(g, u)| g * u / (1. + (-g).exp()))
        .collect();
    project(Down, &act)
}

fn compare(label: &str, computed: &[f32], expected: &[f64]) {
    assert_eq!(computed.len(), expected.len());
    assert!(computed.iter().all(|v| v.is_finite()));
    let mut max_error = 0.0f64;
    let mut error = 0.;
    let mut norm = 0.;
    for (&v, &target) in computed.iter().zip(expected) {
        let diff = f64::from(v) - target;
        max_error = max_error.max(diff.abs());
        error += diff * diff;
        norm += target * target;
    }
    let relative = (error / norm).sqrt();
    println!("{label} max_abs={max_error:.6e} relative_l2={relative:.6e}");
    assert!(relative < 1e-5 && max_error < 1e-5);
}

#[test]
fn routes_renormalize_and_break_ties_by_id() {
    let equal = route(&[-1.; N]).unwrap();
    assert_eq!(equal, std::array::from_fn(|id| (id, 0.125)));
    let mut logits = [f32::MIN; N];
    logits[255] = f32::MAX;
    let extreme = route(&logits).unwrap();
    assert_eq!(extreme[0], (255, 1.));
    assert_eq!(extreme[7], (6, 0.));
    assert!(route(&logits[1..]).is_err());
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        logits[0] = bad;
        assert!(route(&logits).is_err());
    }
}

fn scores() -> [f32; N] {
    let mut logits = [0.; N];
    for (id, v) in IDS
        .into_iter()
        .zip([2.3, 4.1, 3.2, 5.4, 2.7, 2.1, 4.1, 3.3])
    {
        logits[id] = v;
    }
    logits
}

#[test]
fn qwen4_mixed_width_experts_match_dense_f64() -> Result<()> {
    check_layer(layer(HALF)?)?;
    check_layer(layer(INTEGER)?)
}

#[test]
fn qwen4_per_projection_experts_match_dense_f64() -> Result<()> {
    check_layer(layer(&[[5., 5., 6.]])?)?;
    check_layer(layer(&[[5., 5., 5.]])?)
}

#[path = "ffn/dense.rs"]
mod dense;

fn check_layer(mut layer: Layer) -> Result<()> {
    let hidden: Vec<_> = (0..H).map(activation).collect();
    let shared: Vec<_> = (0..H).map(|j| activation(j + 2) / 3.).collect();
    let logits = scores();
    let input = Inputs {
        hidden: &hidden,
        logits: &logits,
        shared: &shared,
        shared_gate: -0.7,
    };
    let route_ids = route(&logits)?.map(|(id, _)| id);
    assert_eq!(route_ids, [7, 0, 5, 40, 113, 128, 255, 14]);
    let total: f64 = IDS.iter().map(|&id| f64::from(logits[id]).exp()).sum();
    let mut reference: Vec<_> = shared
        .iter()
        .map(|&v| f64::from(v) / (1. + (-f64::from(input.shared_gate)).exp()))
        .collect();
    let mut one = vec![0.; H];
    for id in IDS {
        let y = dense_expert(&layer.manifest, id, &hidden);
        if id == 255 {
            layer.one(id, &hidden, &mut one)?;
            compare("single", &one, &y);
        }
        let w = f64::from(logits[id]).exp() / total;
        for (r, a) in reference.iter_mut().zip(y) {
            *r += w * a;
        }
    }
    let result = layer.mix(input)?;
    compare("top8+shared", &result, &reference);
    Ok(())
}

#[test]
fn errors_never_publish_a_partial_expert() -> Result<()> {
    let mut layer = layer(HALF)?;
    let hidden: Vec<_> = (0..H).map(activation).collect();
    let logits = scores();
    let input = Inputs {
        hidden: &hidden,
        logits: &logits,
        shared: &hidden,
        shared_gate: 0.,
    };
    for invalid in [
        Inputs {
            hidden: &hidden[1..],
            ..input
        },
        Inputs {
            shared: &hidden[1..],
            ..input
        },
        Inputs {
            shared_gate: f32::NAN,
            ..input
        },
        Inputs {
            logits: &logits[1..],
            ..input
        },
    ] {
        assert!(layer.mix(invalid).is_err());
    }
    let mut y = vec![123.; H];
    let bad = layer.one(BAD, &hidden, &mut y).unwrap_err();
    assert!(bad.to_string().contains("checksum"), "{bad}");
    assert!(y.iter().all(|v| *v == 123.));
    layer.codes.remove(
        &layer
            .manifest
            .matrix(5, Expert::Routed(255), Down)?
            .encoding(),
    );
    let missing = layer.one(255, &hidden, &mut y).unwrap_err();
    assert!(missing.to_string().contains("k4p5"), "{missing}");
    assert!(y.iter().all(|v| *v == 123.));
    Ok(())
}

#[test]
#[ignore = "synthetic single-threaded CPU timing with warm sparse files"]
fn measure_ffn() -> Result<()> {
    let mut layer = layer(HALF)?;
    let x: Vec<_> = (0..H).map(activation).collect();
    let logits = scores();
    let input = Inputs {
        hidden: &x,
        logits: &logits,
        shared: &x,
        shared_gate: -0.7,
    };
    let mut y = vec![0.; H];
    let mut one = Vec::new();
    let mut all = Vec::new();
    for i in 0..10 {
        let start = std::time::Instant::now();
        layer.one(255, &x, &mut y)?;
        std::hint::black_box(&y);
        let single = start.elapsed().as_secs_f64() * 1000.;
        let start = std::time::Instant::now();
        std::hint::black_box(layer.mix(input)?);
        if i > 0 {
            one.push(single);
            all.push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    for (label, mut ms) in [("single", one), ("top8+shared", all)] {
        ms.sort_by(f64::total_cmp);
        println!(
            "{label} warm n=9 min/median/max {:.3}/{:.3}/{:.3} ms",
            ms[0], ms[4], ms[8]
        );
    }
    Ok(())
}
