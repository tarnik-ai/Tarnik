# Tarnik Tekken CPU tokenizer

This library reads a complete local Tekken v15 JSON vocabulary. It uses the
Unicode pattern in the file to split text, then applies ranked byte merges
through the existing `tokenizers` BPE model. It performs no network requests
and supplies no model data or chat template.

## Interface

* `Tekken::from_json(bytes)` checks the declared vocabulary sizes, special
  names and ranks, the 256 single-byte entries and the remaining merges.
  This implementation requires complete, contiguous tables in rank order.
* `encode(text)` always produces ordinary IDs. It adds no BOS or EOS.
  Text such as `[INST]` stays literal even when the vocabulary assigns
  that name to a reserved ID.
* `special(marker)` looks up an explicit message marker and its
  `is_control` attribute. Only a trusted message formatter should select
  markers. Never convert arbitrary user text through this lookup.
* `decode_bytes(ids)` returns ordinary token bytes, including partial UTF-8.
  `decode(ids, SpecialPolicy::Keep)` includes reserved markers,
  `Ignore` omits them and `Reject` reports an error. Every reserved ID
  ends an ordinary UTF-8 run, including non-control specials.

The [Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
uses the tokenizer name n4-v6. Its evaluated `tekken.json` has
`config.version` equal to `v15`. The [quantized release checksums](https://huggingface.co/kindlingai/mistral-5-nano-95b-exlr8/blob/413fc8f7e2d50b6a7f0bf452a5687b2116e28690/SHA256SUMS)
identify the same file. The parser checks structure only. Verify the file
against your chosen release separately.

## CPU checks

Run `cargo test -p tarnik-tekken` for synthetic tests. To compare one
input against the [official tokenizer](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/tokens/tokenizers/tekken.py),
set `TEKKEN` to your authorized local JSON path. These commands use
`mistral-common==1.13.1` and `tiktoken==0.14.0` for the optional Python
reference. The input has no trailing newline.

```sh
printf '%s' '[INST] Hello, 世界🙂' | cargo run --locked --offline --release \
  -p tarnik-tekken --example tekken_ids -- "$TEKKEN"
python3 - "$TEKKEN" <<'PY'
import json, sys
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
tokenizer = Tekkenizer.from_file(sys.argv[1])
print(json.dumps(tokenizer.encode("[INST] Hello, 世界🙂", bos=False, eos=False)))
PY
```

The API covers token IDs and bytes. It omits message serialization,
reasoning settings, multimodal expansion, model execution and server
integration. This is original Apache-2.0 code. The [Mistral model
license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
applies separately. No vocabulary is distributed with this crate.
