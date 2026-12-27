//! All headers, tensors, activations and checksums here are synthetic.
use serde_json::{json, Value};
use std::io::{Cursor, Result};
use tarnik_exlr8::{Encoding, Expert, Manifest, Matrix, Projection, Shard};
use xxhash_rust::xxh64::xxh64;

#[cfg(feature = "native-projection")]
#[path = "../examples/greedy/native.rs"]
mod native;

const ALIGN: usize = 65536;
const SET: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

struct File {
    header: Value,
    data: Vec<u8>,
}

impl File {
    fn new() -> Self {
        Self {
            header: json!({"__metadata__": {
                "format":"exlr8-v4", "scheme":"exlr8-trellis-v4","layer":"5","set_id":SET
            }}),
            data: Vec::new(),
        }
    }

    fn add(&mut self, key: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let len = self.data.len();
        let start = len.div_ceil(ALIGN) * ALIGN;
        if len != start {
            self.header[format!("__pad.{len}")] = json!({
                "dtype":"U8","shape":[start-len],"data_offsets":[len,start]
            });
            self.data.resize(start, 0);
        }
        self.data.extend_from_slice(bytes);
        self.header[key] =
            json!({"dtype":dtype,"shape":shape,"data_offsets":[start,self.data.len()]});
    }

    fn bytes(mut self) -> Vec<u8> {
        let mut buf = ((ALIGN - 8) as u64).to_le_bytes().to_vec();
        serde_json::to_writer(&mut buf, &self.header).unwrap();
        assert!(buf.len() < ALIGN);
        buf.resize(ALIGN, b' ');
        buf.append(&mut self.data);
        buf
    }
}

struct Fixture {
    manifest: Manifest,
    index: File,
    codes: File,
    input: Vec<f32>,
    projection: Projection,
    expert: Expert,
}

fn pattern(j: usize) -> u8 {
    (37 * j + 11 + j / 57 * 53 + j / 4 * 17) as u8
}

fn activation(j: usize) -> f32 {
    ((j % 13) as f32 - 6.) / 8.
}

fn fixture(projection: Projection, shared: bool, padded: bool, h: usize, i: usize) -> Fixture {
    let gate = projection == Projection::Gate;
    let down = projection == Projection::Down;
    let p = if gate {
        "gate"
    } else if down {
        "down"
    } else {
        "up"
    };
    let mut doc = json!({
        "format":"exlr8-v4-manifest","set_id":SET, "hidden_size":h,
        "moe_intermediate_size":i,"nh":i/128,"num_experts":2,
        "requires":{"trellis":["k1p5 pmul1x-f16","k2 pmul1x-f16"],"mixing":"per_expert","stores":[]},
        "layers":{"5":{"up":[2,1.5],"down":2}}
    });
    let (prefix, n, selected, expert) = if shared {
        doc["hidden_size"] = json!(128);
        doc["shared_hidden_size"] = json!(h);
        doc["shared_expert"] = json!(true);
        doc["requires"]["trellis"]
            .as_array_mut()
            .unwrap()
            .push(json!("k6 mul1-f16"));
        doc["layers"]["5"]["shared"] = json!({"up":6, "down":6});
        ("shared.", 1, 0, Expert::Shared)
    } else {
        if gate {
            doc["layers"]["5"]["gate"] = json!([2, 4]);
            doc["requires"]["trellis"]
                .as_array_mut()
                .unwrap()
                .push(json!("k4 pmul1x-f16"));
        }
        ("", 2, 1, Expert::Routed(1))
    };
    let manifest = Manifest::parse(&serde_json::to_vec(&doc).unwrap()).unwrap();
    let (width, tag, book, factors, size) = if shared {
        ("6", "k6", "mul1-f16", "0x83DCD12D", h * 96)
    } else if gate {
        ("4", "k4", "pmul1x-f16", "0x13755EC1 0xF8D9B559", h * 64)
    } else if down {
        ("2", "k2", "pmul1x-f16", "0x13755EC1 0xF8D9B559", h * 32)
    } else {
        ("1.5", "k1p5", "pmul1x-f16", "0x13755EC1 0xF8D9B559", h * 24)
    };
    let mut codes = File::new();
    let meta = &mut codes.header["__metadata__"];
    meta["k"] = json!(width);
    meta["codebook"] = json!(format!("{book} {factors}"));
    meta["gate_up_order"] = json!("grouped");
    meta["down_order"] = json!("item128");
    meta["pad_halves"] = json!(padded.to_string());

    let units = i / 128;
    let stride = if padded {
        size.div_ceil(ALIGN) * ALIGN
    } else {
        size
    };
    let count = if gate { 3 } else { 2 };
    let slot = selected * count + usize::from(down);
    let mut trellis = vec![0; n * units * stride];
    let mut entries = vec![0; n * count * units * 16];
    let mut sums = vec![0; n * count * units * 8];
    let channels: Vec<_> = (0..n * i)
        .flat_map(|j| [0x3800u16, 0xbc00, 0x3400][j % 3].to_le_bytes())
        .collect();
    let blocks: Vec<_> = (0..n * h / 128)
        .flat_map(|b| [0x4000u16, 0x3800, 0x3c00][b % 3].to_le_bytes())
        .collect();
    let signs: Vec<_> = (0..h).map(|j| if j % 5 < 2 { 255 } else { 1 }).collect();
    for u in 0..units {
        let off = (selected * units + u) * stride;
        let raw = &mut trellis[off..off + size];
        for (j, v) in raw.iter_mut().enumerate() {
            *v = pattern(u * size + j);
        }
        let row = slot * units + u;
        entries[16 * row..16 * row + 8].copy_from_slice(&((ALIGN + off) as i64).to_le_bytes());
        entries[16 * row + 8..16 * row + 16].copy_from_slice(&(size as i64).to_le_bytes());
        let a = (selected * units + u) * 256;
        let b = selected * h / 64;
        let hash = xxh64(
            &[&raw[..], &channels[a..a + 256], &blocks[b..b + h / 64]].concat(),
            0,
        );
        sums[8 * row..8 * row + 8].copy_from_slice(&hash.to_le_bytes());
    }
    codes.add(
        &format!("{prefix}trellis.{p}.{book}"),
        "U8",
        &[trellis.len()],
        &trellis,
    );
    let mut index = File::new();
    let key = format!("{prefix}{tag}");
    index.add(
        &format!("{key}.index"),
        "I64",
        &[n, count, units, 2],
        &entries,
    );
    index.add(&format!("{key}.checksum"), "U64", &[n, count, units], &sums);
    let (chan, blk, sgn) = if down {
        ("suh", "sv_block", "out")
    } else {
        ("svh", "su_block", "in")
    };
    index.add(&format!("{key}.{p}.{chan}"), "F16", &[n, i], &channels);
    index.add(&format!("{key}.{p}.{blk}"), "F16", &[n, h / 128], &blocks);
    index.add(&format!("{prefix}signs.{sgn}"), "I8", &[h], &signs);
    let input = (0..if down { i } else { h }).map(activation).collect();
    Fixture {
        manifest,
        index,
        codes,
        input,
        projection,
        expert,
    }
}

impl Fixture {
    fn run(self, output: &mut [f32]) -> Result<()> {
        let matrix = self.manifest.matrix(5, self.expert, self.projection)?;
        let mut idx = Shard::open(Cursor::new(self.index.bytes()))?;
        let mut codes = Shard::open(Cursor::new(self.codes.bytes()))?;
        matrix.matvec(&mut idx, &mut codes, &self.input, output)
    }
}

// Direct f64 matrix products. Sylvester entries are computed by parity, without butterflies.
fn sylvester(values: &[f64]) -> Vec<f64> {
    values
        .as_chunks::<128>()
        .0
        .iter()
        .flat_map(|block| {
            (0..128).map(move |i| {
                block
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| if (i & j).count_ones() % 2 == 0 { v } else { -v })
                    .sum::<f64>()
                    / 128f64.sqrt()
            })
        })
        .collect()
}

fn diagonals(matrix: Matrix<'_>, down: bool, shared: bool) -> (Vec<f64>, Vec<f64>) {
    let (rows, cols) = matrix.shape();
    let (h, i) = if down { (cols, rows) } else { (rows, cols) };
    let n = usize::from(!shared);
    let outer =
        |j: usize| [2., 0.5, 1.][(n * h / 128 + j / 128) % 3] * if j % 5 < 2 { -1. } else { 1. };
    let inner = |j: usize| [0.5, -1., 0.25][(n * i + j) % 3];
    let hidden = (0..h).map(outer).collect();
    let intermediate = (0..i).map(inner).collect();
    if down {
        (intermediate, hidden)
    } else {
        (hidden, intermediate)
    }
}

fn dense(matrix: Matrix<'_>, down: bool, shared: bool) -> Vec<f64> {
    let input: Vec<_> = (0..matrix.shape().0)
        .map(|j| f64::from(activation(j)))
        .collect();
    dense_with(matrix, down, &input, diagonals(matrix, down, shared), 0)
}

fn dense_with(
    matrix: Matrix<'_>,
    down: bool,
    input: &[f64],
    (suh, svh): (Vec<f64>, Vec<f64>),
    offset: usize,
) -> Vec<f64> {
    let (rows, cols) = matrix.shape();
    let e: Encoding = matrix.encoding();
    let tile_bytes = e.tile_bytes();
    let tiles: Vec<_> = (0..rows * cols / 256)
        .map(|tile| {
            let data: Vec<_> = (0..tile_bytes)
                .map(|j| pattern(offset + tile * tile_bytes + j))
                .collect();
            e.decode_tile(&data).unwrap()
        })
        .collect();
    let x = sylvester(&(0..rows).map(|j| input[j] * suh[j]).collect::<Vec<_>>());
    let y: Vec<_> = (0..cols)
        .map(|col| {
            x.iter()
                .enumerate()
                .map(|(row, &v)| {
                    let t = if down {
                        row / 128 * (cols / 2) + col / 128 * 64 + (row / 16 % 8) * 8 + col / 16 % 8
                    } else {
                        col / 128 * (rows / 2) + row / 16 * 8 + col / 16 % 8
                    };
                    v * f64::from(tiles[t][row % 16 * 16 + col % 16])
                })
                .sum()
        })
        .collect();
    sylvester(&y)
        .iter()
        .enumerate()
        .map(|(j, v)| v * svh[j])
        .collect()
}

#[test]
#[ignore = "requires tests/check_exlr8_tiles.sh to build the C++ probe"]
fn projection_parity() -> Result<()> {
    use std::{
        env,
        io::Write,
        process::{Command, Stdio},
    };
    use tarnik_exlr8::Codebook;
    use Projection::*;
    let gpu = env::var("TARNIK_EXLR8_TEST_GPU").as_deref() == Ok("1");
    for (p, shared, padded, h, i) in [
        (Up, false, false, 128, 128),
        (Gate, false, false, 384, 256),
        (Up, false, true, 384, 256),
        (Down, false, false, 384, 256),
        (Up, true, false, 384, 256),
        (Down, true, true, 384, 256),
        (Gate, false, true, 2048, 512),
        (Down, false, false, 768, 4096),
        (Down, true, true, 3072, 4096),
    ] {
        let f = fixture(p, shared, padded, h, i);
        let m = f.manifest.matrix(5, f.expert, p)?;
        let (rows, cols) = m.shape();
        let mut index = Shard::open(Cursor::new(f.index.bytes()))?;
        let mut codes = Shard::open(Cursor::new(f.codes.bytes()))?;
        let packed = m.pack(&mut index, &mut codes)?;
        let book = match packed.encoding.codebook() {
            Codebook::Mul1F16 => 0,
            Codebook::Pmul1xF16 => 1,
        };
        let mut probe = Command::new(env::var_os("TARNIK_EXLR8_PROBE").unwrap());
        if gpu {
            probe.arg("--gpu");
        }
        let mut child = probe
            .arg("--projection")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().unwrap();
        for n in [
            rows,
            cols,
            packed.unit_stride,
            book,
            usize::from(packed.encoding.twice_k()),
            usize::from(packed.projection == Down),
        ] {
            stdin.write_all(&(n as u32).to_le_bytes())?;
        }
        stdin.write_all(&packed.codes)?;
        for value in f
            .input
            .iter()
            .chain(&packed.input_scale)
            .chain(&packed.output_scale)
        {
            stdin.write_all(&value.to_le_bytes())?;
        }
        drop(stdin);
        let result = child.wait_with_output()?;
        assert!(result.status.success());
        assert_eq!(result.stdout.len(), cols * 4);
        let mut reference = vec![0.; cols];
        m.matvec(&mut index, &mut codes, &f.input, &mut reference)?;
        #[cfg(feature = "native-projection")]
        {
            assert_eq!(gpu, env!("TARNIK_EXLR8_OPERATOR").starts_with("cuda-"));
            let manifest = f.manifest.with_projector(native::project);
            let m = manifest.matrix(5, f.expert, p)?;
            let mut out = vec![0.; cols];
            m.matvec(&mut index, &mut codes, &f.input, &mut out)?;
            assert!(out
                .iter()
                .zip(&reference)
                .all(|(a, b)| (a - b).abs() <= 0.0001));
        }
        let mut max = 0.0f32;
        for (j, (value, expected)) in result
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference)
            .enumerate()
        {
            let error = (f32::from_le_bytes(*value) - expected).abs();
            assert!(
                error <= 0.0001,
                "{p:?} H={h} I={i} column {j} error {error}"
            );
            max = max.max(error);
        }
        println!(
            "projection={p:?} H={h} I={i} shared={shared} padded={padded} gpu={gpu} max_abs={max}"
        );
    }
    Ok(())
}

#[test]
fn streamed_matches_dense_with_distinct_signs_scales_and_multiple_units() {
    use Projection::*;
    for (p, shared, padded) in [
        (Gate, false, false),
        (Up, false, true),
        (Down, false, false),
        (Up, true, false),
        (Down, true, true),
    ] {
        // A 1536 x 2048 K6 projection crosses the parallel buffer boundary
        // with two final units after the first fourteen.
        let (h, i) = if shared && cfg!(feature = "parallel") {
            (1536, 2048)
        } else {
            (384, 256)
        };
        let fixture = fixture(p, shared, padded, h, i);
        let matrix = fixture.manifest.matrix(5, fixture.expert, p).unwrap();
        let reference = dense(matrix, p == Down, shared);
        let mut output = vec![0.; reference.len()];
        fixture.run(&mut output).unwrap();
        let max = output
            .iter()
            .zip(reference)
            .map(|(&a, b)| (f64::from(a) - b).abs())
            .fold(0., f64::max);
        println!("projection={p:?} shared={shared} padded={padded} max_abs_error={max:.8}");
        assert!(max < 0.0001);
    }
}

#[test]
fn corrupt_headers_ranges_and_data_leave_output_untouched() {
    fn rejects(edit: impl FnOnce(&mut Fixture), reason: &str) {
        let mut f = fixture(Projection::Up, false, false, 384, 256);
        edit(&mut f);
        let mut output = [7.; 256];
        let err = f.run(&mut output).unwrap_err();
        assert!(
            err.to_string().contains(reason),
            "expected {reason}, got {err}"
        );
        assert_eq!(output, [7.; 256]);
    }
    rejects(
        |f| f.codes.header["__metadata__"]["set_id"] = json!("other"),
        "manifest",
    );
    rejects(
        |f| f.index.header["__metadata__"]["layer"] = json!("6"),
        "manifest",
    );
    rejects(
        |f| f.codes.header["__metadata__"]["scheme"] = json!("unknown"),
        "scheme",
    );
    rejects(
        |f| f.codes.header["__metadata__"]["k"] = json!("2"),
        "width",
    );
    rejects(
        |f| f.codes.header["__metadata__"]["codebook"] = json!("pmul1x-f16 0x13755ec1"),
        "codebook",
    );
    rejects(
        |f| {
            let obj = f.codes.header.as_object_mut().unwrap();
            let entry = obj.remove("trellis.up.pmul1x-f16").unwrap();
            obj.insert("trellis.up.mix".to_owned(), entry);
        },
        "suffix",
    );
    rejects(
        |f| f.index.header["k1p5.index"]["shape"] = json!([u64::MAX, 2]),
        "span",
    );
    rejects(
        |f| f.index.header["k1p5.index"]["shape"] = json!([1, 4, 2, 2]),
        "shape",
    );
    rejects(
        |f| f.index.header["k1p5.index"]["data_offsets"] = json!([128, 0]),
        "span",
    );
    rejects(
        |f| f.index.header["k1p5.checksum"]["data_offsets"] = json!([0, 64]),
        "overlapping",
    );
    rejects(
        |f| {
            f.codes.data.pop();
        },
        "file length",
    );
    // Second unit of expert 1, up is projection 0 of 2.
    rejects(
        |f| f.index.data[80..88].copy_from_slice(&(-1i64).to_le_bytes()),
        "index range",
    );
    rejects(
        |f| f.index.data[80..88].copy_from_slice(&(ALIGN as i64).to_le_bytes()),
        "index range",
    );
    rejects(
        |f| f.index.data[88..96].copy_from_slice(&i64::MAX.to_le_bytes()),
        "index range",
    );
    rejects(|f| *f.codes.data.last_mut().unwrap() ^= 1, "checksum");
    rejects(|f| f.index.data[2 * ALIGN + 512] ^= 1, "checksum");
    rejects(|f| f.index.data[3 * ALIGN + 6] ^= 1, "checksum");
    rejects(|f| *f.index.data.last_mut().unwrap() = 0, "signs");
    rejects(|f| f.input[0] = f32::INFINITY, "nonfinite");
    rejects(
        |f| {
            f.input.pop();
        },
        "shape mismatch",
    );
}

#[test]
fn compact_index_reads_relative_to_its_own_header() -> Result<()> {
    let f = fixture(Projection::Gate, false, false, 384, 256);
    let matrix = f.manifest.matrix(5, f.expert, f.projection)?;
    let mut codes = Shard::open(Cursor::new(f.codes.bytes()))?;
    let mut header = f.index.header;
    header["__metadata__"]["contents"] = json!("index");
    let mut data = Vec::new();
    let fields = header.as_object_mut().unwrap();
    fields.retain(|name, _| !name.starts_with("__pad."));
    for (name, tensor) in fields {
        if name == "__metadata__" {
            continue;
        }
        let [a, b]: [usize; 2] = serde_json::from_value(tensor["data_offsets"].clone())?;
        let start = data.len();
        data.extend_from_slice(&f.index.data[a..b]);
        tensor["data_offsets"] = json!([start, data.len()]);
    }
    let size = 5896_u64;
    let mut bytes = size.to_le_bytes().to_vec();
    serde_json::to_writer(&mut bytes, &header)?;
    bytes.resize(8 + size as usize, b' ');
    bytes.extend_from_slice(&data);
    let mut index = Shard::open(Cursor::new(&bytes))?;
    let packed = matrix.pack(&mut index, &mut codes)?;
    assert!(packed
        .codes
        .iter()
        .enumerate()
        .all(|(j, &b)| b == pattern(j)));
    bytes.pop();
    assert!(Shard::open(Cursor::new(bytes)).is_err());
    Ok(())
}

#[test]
fn nano_scheme_requires_matching_release_and_f16_codebook() -> Result<()> {
    let set = "967cb28e8232d1a98b910fce99e8600f0ef1f1ca0fd117570abf43c45738868d";
    let weights = "c72be3f5c5f7b41c0ed8fff15e244dd24895ea5dc9e9e2259085eb599b2de7c5";
    let mut f = fixture(Projection::Down, true, false, 3072, 4096);
    let manifest = Manifest::parse(&serde_json::to_vec(&json!({
        "format":"exlr8-v4-manifest","set_id":set, "hidden_size":768,
        "shared_expert":true,"shared_hidden_size":3072,"moe_intermediate_size":4096,
        "nh":32,"num_experts":512,
        "requires":{"trellis":["k2 pmul1x-f16","k6 mul1-f16"],"mixing":"uniform","stores":[]},
        "layers":{"5":{"up":2,"down":2,"shared":{"up":6,"down":6}}}
    }))?)?;
    for (file, role, book) in [
        (&mut f.index, "index", "routed=pmul1x-f16,shared=mul1-f16"),
        (&mut f.codes, "trellis", "mul1-f16"),
    ] {
        let meta = &mut file.header["__metadata__"];
        meta.as_object_mut().unwrap().remove("set_id");
        meta["scheme"] = json!("exlr8-e4m3-v2");
        meta["weights_id"] = json!(weights);
        meta["contents"] = json!(role);
        meta["codebook"] = json!(book);
        meta["pad_halves"] = json!("false");
    }
    let mut index = Shard::open(Cursor::new(f.index.bytes()))?;
    let mut bytes = f.codes.bytes();
    let mut codes = Shard::open(Cursor::new(&bytes))?;
    let m = manifest.matrix(5, f.expert, f.projection)?;
    assert_eq!(m.pack(&mut index, &mut codes)?.codes.len(), 9437184);
    let wrong = f.manifest.matrix(5, f.expert, f.projection)?;
    assert!(wrong.pack(&mut index, &mut codes).is_err());
    let at = bytes
        .windows(weights.len())
        .position(|s| s == weights.as_bytes())
        .unwrap();
    bytes[at] = b'0';
    assert!(Shard::open(Cursor::new(bytes)).is_err());
    Ok(())
}

#[test]
fn pack_checks_all_units_and_excludes_unverified_padding() -> Result<()> {
    let mut f = fixture(Projection::Up, false, true, 384, 256);
    let m = f.manifest.matrix(5, f.expert, f.projection)?;
    let mut index = Shard::open(Cursor::new(f.index.bytes()))?;
    let size = m.unit_bytes();
    let selected = 2 * ALIGN;
    f.codes.data[selected + size] = 0x7c;
    let mut source = f.codes.bytes();
    let mut codes = Shard::open(Cursor::new(&source))?;
    let packed = m.pack(&mut index, &mut codes)?;
    assert_eq!(packed.unit_stride, ALIGN);
    assert_eq!(packed.codes.len(), 2 * ALIGN);
    for (u, unit) in packed.codes.as_chunks::<ALIGN>().0.iter().enumerate() {
        assert!(unit[..size]
            .iter()
            .enumerate()
            .all(|(j, &b)| b == pattern(u * size + j)));
        assert!(unit[size..].iter().all(|&b| b == 0));
    }
    let (suh, svh) = diagonals(m, false, false);
    assert!(packed.input_scale.into_iter().map(f64::from).eq(suh));
    assert!(packed.output_scale.into_iter().map(f64::from).eq(svh));
    source[ALIGN + selected + ALIGN + size - 1] ^= 1;
    let mut corrupt = Shard::open(Cursor::new(source))?;
    let err = m.pack(&mut index, &mut corrupt).unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"));
    let manifest = f
        .manifest
        .with_projector(|_, _, _| panic!("unchecked data"));
    let m = manifest.matrix(5, f.expert, f.projection)?;
    let mut out = vec![7.; m.shape().1];
    let err = m
        .matvec(&mut index, &mut corrupt, &f.input, &mut out)
        .unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"));
    assert!(out.iter().all(|&x| x == 7.));
    Ok(())
}

#[test]
fn packed_projector_must_finish_before_publishing() -> Result<()> {
    let f = fixture(Projection::Down, false, false, 384, 256);
    let mut index = Shard::open(Cursor::new(f.index.bytes()))?;
    let mut codes = Shard::open(Cursor::new(f.codes.bytes()))?;
    let mut out = vec![7.; 384];
    let mut manifest = f.manifest.with_projector(|p, x, y| {
        assert_eq!(p.input_scale.len(), x.len());
        assert_eq!(p.output_scale.len(), y.len());
        y[0] = x[0];
        Ok(())
    });
    for expected in ["nonfinite", "copy failed"] {
        let m = manifest.matrix(5, f.expert, f.projection)?;
        let err = m
            .matvec(&mut index, &mut codes, &f.input, &mut out)
            .unwrap_err();
        assert!(err.to_string().contains(expected));
        assert!(out.iter().all(|&x| x == 7.));
        manifest = manifest.with_projector(|_, _, y| {
            y.fill(9.);
            Err(std::io::Error::other("copy failed"))
        });
    }
    Ok(())
}

#[test]
fn reads_only_selected_units_and_rejects_early_eof() {
    use std::io::{Read, Seek, SeekFrom};
    struct Budget {
        data: Cursor<Vec<u8>>,
        left: usize,
    }
    impl Read for Budget {
        fn read(&mut self, dest: &mut [u8]) -> Result<usize> {
            let len = dest.len().min(self.left);
            let n = self.data.read(&mut dest[..len])?;
            self.left -= n;
            Ok(n)
        }
    }
    impl Seek for Budget {
        fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
            self.data.seek(pos)
        }
    }
    for short in [0, 1] {
        let f = fixture(Projection::Up, false, true, 384, 256);
        let m = f.manifest.matrix(5, f.expert, f.projection).unwrap();
        let mut reader = Budget {
            data: Cursor::new(f.codes.bytes()),
            left: ALIGN + 2 * 384 * 24 - short,
        };
        let mut index = Shard::open(Cursor::new(f.index.bytes())).unwrap();
        let mut codes = Shard::open(&mut reader).unwrap();
        let mut out = [7.; 256];
        let result = m.matvec(&mut index, &mut codes, &f.input, &mut out);
        if short == 0 {
            result.unwrap();
            assert_ne!(out, [7.; 256]);
        } else {
            assert_eq!(
                result.unwrap_err().kind(),
                std::io::ErrorKind::UnexpectedEof
            );
            assert_eq!(out, [7.; 256]);
        }
        assert_eq!(reader.left, 0);
    }
}

#[test]
#[ignore = "synthetic CPU timing only, use release mode and --nocapture"]
fn measure_projection() {
    use std::{hint::black_box, time::Instant};
    for (projection, shared, h, i) in [
        (Projection::Gate, false, 2048, 512),
        (Projection::Up, false, 768, 4096),
        (Projection::Down, false, 768, 4096),
        (Projection::Down, true, 3072, 4096),
    ] {
        let f = fixture(projection, shared, false, h, i);
        let m = f.manifest.matrix(5, f.expert, f.projection).unwrap();
        let mut index = Shard::open(Cursor::new(f.index.bytes())).unwrap();
        let mut codes = Shard::open(Cursor::new(f.codes.bytes())).unwrap();
        let mut out = vec![0.; m.shape().1];
        let mut run = || {
            let start = Instant::now();
            m.matvec(&mut index, &mut codes, black_box(&f.input), &mut out)
                .unwrap();
            black_box(&out);
            start.elapsed().as_secs_f64()
        };
        run();
        let mut times: Vec<_> = (0..9).map(|_| run()).collect();
        times.sort_by(f64::total_cmp);
        let median = times[4];
        println!("projection={projection:?} H={h} I={i} {} single-thread in-memory 9 runs min/median/max {:.3}/{:.3}/{:.3} ms, {:.2} Mweights/s",
            m.encoding().tag(), times[0]*1e3, median*1e3,times[8]*1e3,(h*i) as f64/median/1e6);
    }
}

#[path = "projection/ffn.rs"]
mod ffn;
