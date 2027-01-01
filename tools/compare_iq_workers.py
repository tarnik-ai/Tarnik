#!/usr/bin/env python3
"""Compare native greedy workers on identical token IDs. No HTTP service or downloads."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import time


def prompts(args):
    if args.quality:
        return [
            ('retrieval', 'The label on the amber box is ZX-742. ' + 'A blue box is empty. ' * args.repeat +
             'What is the label on the amber box? Reply with the label only.', 'ZX-742'),
            ('math', 'How much is 13 times 17? Reply only with the integer.', '221'),
            ('code', 'In Python, what does sum(range(5)) print? Reply with only the integer.', '10'),
            ('json', 'Reply with only a JSON object with key city and the capital of France as value.',
             {'city': 'Paris'}),
        ]
    question = 'Write Python code to count words in a file and print the ten most frequent.'
    a = 'A violet car has 4 wheels. ' * args.repeat + question
    b = 'Blue whales swim. ' * args.repeat + question
    return [('A', a, None), ('B', b, None), ('A2', a, None), ('hot', a, None)]


def run(binary, args, extra, kv):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer / 'tokenizer.json'))
    if hasattr(tok, 'compile'):
        tok = tok.compile()
    command = [binary, '--serve-stdin', '--model', args.model, '--ple-gguf', args.ple,
               '--ple-io', 'direct', '--ple-prefetch', '--dflash', args.draft,
               '--expert-profile', 'profiles/expert_profile_q4ep.bin', '--max-seq', '16384',
               '--kv', kv, '--pf-chunk', str(args.chunk), '--prefix-cache-slots', '4',
               '--vram-reserve-mb', '384', '--kv-resident', str(args.resident), *extra]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    rows = []
    try:
        def line():
            text = proc.stdout.readline()
            if not text or text.startswith(('ERR', 'CANCELLED')):
                raise RuntimeError(text.strip() or f'worker EOF (exit {proc.poll()})')
            return text.strip()

        drafter = False
        for record in iter(line, 'READY'):
            if record.startswith('Loaded DFlash2 drafter'):
                drafter = True
        if not drafter and any(mode != 'nospec' for mode in args.modes):
            raise RuntimeError('DFlash2 drafter did not load')
        for mode in args.modes:
            for rep in range(args.rounds + 1):
                for key, text, expected in prompts(args):
                    prompt = f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n'
                    ids = tok.encode(prompt, add_special_tokens=False).ids
                    if len(ids) + args.tokens + 16 > 16384:
                        raise ValueError('prompt too long')
                    start = time.monotonic()
                    proc.stdin.write(f'GEN {mode} {args.tokens} 248046,248044 {",".join(map(str, ids))}\n')
                    proc.stdin.flush()
                    output, ttft = [], None
                    while True:
                        msg = line()
                        if msg.startswith('T '):
                            if ttft is None:
                                ttft = (time.monotonic() - start) * 1000
                            output.extend(map(int, msg[2:].split(',')))
                        if msg.startswith('DONE '):
                            break
                    _, count, _, rate, accept, *fields = msg.split()
                    data = dict(s.split('=', 1) for s in fields if '=' in s)
                    reused = int(data['reused'])
                    if (int(count) != len(output) or not 0 < len(output) <= args.tokens or
                            not math.isfinite(float(rate)) or (len(output) > 1 and float(rate) <= 0) or
                            not math.isfinite(float(accept)) or
                            not 0 <= reused < len(ids) or reused + int(data['prefilled']) != len(ids)):
                        raise RuntimeError(f'invalid terminal record {msg}')
                    if rep:
                        if args.quality:
                            answer = tok.decode(output, skip_special_tokens=True).strip()
                            if isinstance(expected, dict):
                                try:
                                    answer = json.loads(answer)
                                except ValueError:
                                    pass
                            print(json.dumps(dict(kv=kv, mode=mode, case=key, prompt=len(ids),
                                                  answer=answer, passed=answer == expected)), flush=True)
                        rows.append((mode, key, output, float(rate), ttft, reused, float(accept)))
        proc.stdin.write('QUIT\n')
        proc.stdin.flush()
        if proc.wait(timeout=60):
            raise RuntimeError(f'worker exit {proc.returncode}')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'tokenizer', 'model', 'ple', 'draft'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--kv', default='int8')
    parser.add_argument('--candidate-kv')
    parser.add_argument('--resident', type=int, default=0, help='INT8 --kv-resident for both workers')
    parser.add_argument('--quality', action='store_true', help='Report four strict answer checks per mode')
    parser.add_argument('--chunk', type=int, default=4096)
    parser.add_argument('--repeat', type=int, default=48)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--rounds', type=int, default=2)
    modes = ['nospec', 'dflash2', 'hybrid']
    parser.add_argument('--modes', nargs='+', choices=modes, default=modes)
    parser.add_argument('--expect-resume', type=int, help='Require this many reused tokens on candidate A after B')
    parser.add_argument('--candidate-args', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if min(args.tokens, args.rounds, args.repeat) < 1:
        parser.error('tokens, rounds and repeat must be positive')
    if args.expect_resume is not None and (args.quality or args.expect_resume < 0):
        parser.error('--expect-resume needs a nonnegative count and the A/B prompts')
    base = run(args.baseline.resolve(), args, [], args.kv)
    candidate = run(args.candidate.resolve(), args, args.candidate_args, args.candidate_kv or args.kv)
    if len(base) != len(candidate) or not base:
        raise RuntimeError('incomplete run')
    failures = 0
    for mode in args.modes:
        pairs = [(a, b) for a, b in zip(base, candidate) if a[0] == mode]
        differences = [i for i, (a, b) in enumerate(pairs) if a[:3] != b[:3]]
        failures += len(differences)
        result = dict(mode=mode, pairs=len(pairs), different=differences)
        for name, rows in [('baseline', base), ('candidate', candidate)]:
            group = [r for r in rows if r[0] == mode]
            resumed = [r for r in group if r[1] == 'A2']
            result[name] = dict(median_tps=statistics.median(r[3] for r in group),
                                median_accept=statistics.median(r[6] for r in group))
            if resumed:
                result[name].update(resume_ms=statistics.median(r[4] for r in resumed),
                                    resume_tokens=[r[5] for r in resumed])
        print(json.dumps(result), flush=True)
        if args.expect_resume is not None:
            if any(result['baseline']['resume_tokens']) or result['candidate']['resume_tokens'] != [args.expect_resume] * args.rounds:
                raise SystemExit(f'{mode}: expected A after B to reuse 0 / {args.expect_resume} tokens')
    if failures:
        raise SystemExit(f'{failures} different token sequences')


if __name__ == '__main__':
    main()
