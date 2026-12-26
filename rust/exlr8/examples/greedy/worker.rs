//! Greedy subset of the persistent stdin protocol used by both text examples.
use super::{greedy, Decode};
use crate::{DEFAULT_STOPS, VOCAB};
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Debug)]
struct Request {
    prompt: Vec<u32>,
    stops: Vec<u32>,
    limit: usize,
}

fn ids(csv: &str) -> Result<Vec<u32>, &'static str> {
    csv.split(',')
        .filter(|v| !v.is_empty())
        .map(|v| {
            v.parse::<u32>()
                .ok()
                .filter(|&n| n < VOCAB as u32 && !v.starts_with('+'))
                .ok_or("invalid_token_id")
        })
        .collect()
}

fn parse(line: &str, max_seq: usize) -> Result<Request, &'static str> {
    let fields: Vec<_> = line.split_ascii_whitespace().collect();
    let ["GEN", mode, limit, stops, prompt] = fields.as_slice() else {
        return Err("bad_request");
    };
    if limit.starts_with('+') {
        return Err("bad_request");
    }
    let limit = limit.parse::<i32>().map_err(|_| "bad_request")?;
    match *mode {
        "nospec" => {}
        "dflash2" | "hybrid" => return Err("missing_dflash"),
        _ => return Err("invalid_mode"),
    }
    let stops = if *stops == "-" {
        DEFAULT_STOPS.to_vec()
    } else {
        ids(stops)?
    };
    let prompt = ids(prompt)?;
    if prompt.is_empty() {
        return Err("empty_prompt");
    }
    if prompt.len() + 16 >= max_seq {
        return Err("prompt_too_long");
    }
    let limit = (limit.max(1) as usize).min(max_seq - 16 - prompt.len());
    Ok(Request {
        prompt,
        stops,
        limit,
    })
}

impl Decode {
    pub fn serve<M>(
        &self,
        name: &str,
        mut model: M,
        append: fn(&mut M, &[u32]) -> io::Result<Vec<f32>>,
        reset: fn(&mut M),
    ) -> io::Result<()> {
        let mut out = io::stdout().lock();
        let operator = self.operator();
        let backend = if operator == "rust-cpu" {
            "CPU"
        } else {
            operator
        };
        writeln!(
            out,
            "version: tarnik-exlr8 {} {name} {backend}",
            env!("CARGO_PKG_VERSION")
        )?;
        writeln!(out, "READY")?;
        out.flush()?;
        self.requests(&mut model, append, reset, io::stdin().lock(), out)
    }

    fn requests<M>(
        &self,
        model: &mut M,
        append: fn(&mut M, &[u32]) -> io::Result<Vec<f32>>,
        reset: fn(&mut M),
        input: impl BufRead,
        mut out: impl Write,
    ) -> io::Result<()> {
        // The live model has consumed exactly these IDs. Its last prediction
        // was emitted but has not yet been fed back into the model.
        let mut prefix = Vec::new();
        let mut token = 0;
        for line in input.lines() {
            let line = line?;
            match line.as_str() {
                "QUIT" => break,
                "" => continue,
                _ => {}
            }
            let mut request = match parse(&line, self.max_seq as usize) {
                Ok(r) => r,
                Err(e) => {
                    writeln!(out, "ERR {e}")?;
                    out.flush()?;
                    continue;
                }
            };

            if !request.prompt.starts_with(&prefix) {
                reset(model);
                prefix.clear();
            }
            let reused = prefix.len();
            let n = request.prompt.len() - reused;
            let mut prefill = 0.;
            if n != 0 {
                let start = Instant::now();
                let logits = append(model, &request.prompt[reused..])?;
                prefill = start.elapsed().as_secs_f64();
                token = greedy(&logits) as u32;
            }
            let mut decode = 0.;
            let mut count = 0;
            loop {
                writeln!(out, "T {token}")?;
                out.flush()?;
                count += 1;
                if count == request.limit || request.stops.contains(&token) {
                    break;
                }
                if self.reuse_prefix {
                    request.prompt.push(token);
                }
                let start = Instant::now();
                let logits = append(model, &[token])?;
                decode += start.elapsed().as_secs_f64();
                token = greedy(&logits) as u32;
            }
            if self.reuse_prefix {
                prefix = request.prompt;
            } else {
                reset(model);
            }
            let pf_rate = n as f64 / prefill.max(1e-9);
            let dec_rate = (count - 1) as f64 / decode.max(1e-9);
            writeln!(out, "DONE {count} {pf_rate:.6} {dec_rate:.6} 1 reused={reused} prefilled={n} prefill_ms={:.3} decode_ms={:.3}",
                 prefill * 1000., decode * 1000.)?;
            out.flush()?;
        }
        Ok(())
    }
}

#[test]
fn only_reuse_consumed_ids_in_order() {
    use clap::Parser;
    #[derive(Parser)]
    struct Args {
        #[command(flatten)]
        decode: Decode,
    }
    let mut args = Args::parse_from(["worker", "--serve-stdin", "--reuse-prefix"]);
    let input = b"GEN nospec 1 99 1,2\nGEN nospec 2 99 1,2\nGEN nospec 1 99 ,,\n\
                  GEN nospec 2 6 1,2,3\nGEN nospec 1 99 1,2,3,4\n\
                  GEN nospec 1 99 1,2,3,5\nGEN nospec 1 99 1\nQUIT\n";
    for reuse in [false, true] {
        args.decode.reuse_prefix = reuse;
        let mut output = Vec::new();
        args.decode
            .requests(
                &mut 0u32,
                |state, ids| {
                    assert!(!ids.is_empty());
                    *state += ids.iter().sum::<u32>();
                    let mut scores = vec![0.; 32];
                    scores[*state as usize] = 1.;
                    Ok(scores)
                },
                |state| *state = 0,
                &input[..],
                &mut output,
            )
            .unwrap();
        let text = String::from_utf8(output).unwrap();
        let (stats, records): (Vec<_>, Vec<_>) = text.lines().partition(|s| s.starts_with("DONE "));
        assert_eq!(
            records,
            [
                "T 3",
                "T 3",
                "T 6",
                "ERR empty_prompt",
                "T 6",
                "T 10",
                "T 11",
                "T 1"
            ]
        );
        assert_eq!(stats.len(), 6);
        for ((s, n), hit) in stats.iter().zip([2, 2, 3, 4, 4, 1]).zip([0, 2, 3, 3, 0, 0]) {
            let reused = if reuse { hit } else { 0 };
            assert!(
                s.contains(&format!(" reused={reused} prefilled={} ", n - reused)),
                "{s}"
            );
        }
    }
}

#[test]
fn greedy_protocol_handles_stops_limits_and_invalid_input() {
    let r = parse("GEN nospec 8 - 17,29", 19).unwrap();
    assert_eq!(r.prompt, [17, 29]);
    assert_eq!(r.stops, DEFAULT_STOPS);
    assert_eq!(r.limit, 1);
    let r = parse("GEN nospec 2 7,,11 17", 64).unwrap();
    assert_eq!(r.stops, [7, 11]);
    assert_eq!(r.limit, 2);
    for (line, e) in [
        (
            format!("GEN nospec 1 - {VOCAB}").as_str(),
            "invalid_token_id",
        ),
        ("GEN nospec 1 - 0,1", "prompt_too_long"),
        ("GEN nospec 1 - ,,", "empty_prompt"),
        ("GEN hybrid 1 - 17", "missing_dflash"),
        ("GEN other 1 - 17", "invalid_mode"),
        ("GEN nospec 1 - 17 18", "bad_request"),
    ] {
        assert_eq!(parse(line, 18).unwrap_err(), e);
    }
}
