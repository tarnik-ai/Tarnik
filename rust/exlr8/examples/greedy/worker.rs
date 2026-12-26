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
        for line in io::stdin().lock().lines() {
            let line = line?;
            match line.as_str() {
                "QUIT" => break,
                "" => continue,
                _ => {}
            }
            let request = match parse(&line, self.max_seq as usize) {
                Ok(r) => r,
                Err(e) => {
                    writeln!(out, "ERR {e}")?;
                    out.flush()?;
                    continue;
                }
            };

            let start = Instant::now();
            let mut logits = append(&mut model, &request.prompt)?;
            let prefill = start.elapsed().as_secs_f64();
            let mut decode = 0.;
            let mut count = 0;
            loop {
                let token = greedy(&logits) as u32;
                writeln!(out, "T {token}")?;
                out.flush()?;
                count += 1;
                if count == request.limit || request.stops.contains(&token) {
                    break;
                }
                let start = Instant::now();
                logits = append(&mut model, &[token])?;
                decode += start.elapsed().as_secs_f64();
            }
            reset(&mut model);
            let n = request.prompt.len();
            let pf_rate = n as f64 / prefill.max(1e-9);
            let dec_rate = (count - 1) as f64 / decode.max(1e-9);
            writeln!(out, "DONE {count} {pf_rate:.6} {dec_rate:.6} 1 reused=0 prefilled={n} prefill_ms={:.3} decode_ms={:.3}",
                 prefill * 1000., decode * 1000.)?;
            out.flush()?;
        }
        Ok(())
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
