"""Linux CUDA IQ one-slot swap regression. Pass BINARY and native model arguments."""
import sys
from pathlib import Path

from check_prefix_cache import make_prompt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.serve import EngineWorker


def check(argv):
    prompts = {key: make_prompt(4491, tail_seed=ord(key)) for key in 'ABC'}
    cold = {}
    worker = EngineWorker([*argv, '--serve-stdin', '--kv', 'int8', '--kv-resident', '0',
                           '--prefix-cache-slots', '4', '--pf-chunk', '4096', '--kv-swap-slots', '1',
                           '--kv-swap-mb', '512', '--stop-ids', ''])
    proc = worker.proc
    try:
        assert worker.cancel_id_supported, 'requires Linux request ID cancellation'
        # Cancelling B must drop the saved A. Alternating C/B hits until A evicts C.
        for i, key in enumerate('ABACBCBAC', 1):
            stream = worker.stream_tokens(prompts[key], 64, [], mode='hybrid')
            if i == 2:
                assert next(stream)[0] == 'tokens'
                assert worker.request_cancel()
            ids = []
            for event, data in stream:
                if event == 'tokens':
                    ids.extend(data)
                elif i == 2:
                    assert event == 'cancelled', event
                    break
                else:
                    assert event == 'done' and data['completion_tokens'] == len(ids) == 64
                    assert data['reused'] == (4096 if i in (6, 7) else 0), (i, data)
                    assert data['prefilled'] + data['reused'] == len(prompts[key])
                    assert ids == cold.setdefault(key, ids), (i, key)
                    break
            else:
                raise AssertionError(f'missing terminal record for request {i}')
            stream.close()
            assert worker.proc is proc and proc.poll() is None
    finally:
        worker.stop()
    print('PASS: cancel, cold recovery, swap hits, eviction and token parity in one worker')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    check(sys.argv[1:])
