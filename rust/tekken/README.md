# Tarnik Tekken CPU tokenizer

This library reads a complete local Tekken v15 JSON vocabulary. It uses the
Unicode pattern in the file to split text, then applies ranked byte merges
through the existing `tokenizers` BPE model. It performs no network requests
and supplies no model data.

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

Run these commands from the `rust/` workspace. Use
`cargo test --locked -p tarnik-tekken` for synthetic tests. To compare one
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

## Mistral 5 Nano text prompts

`Tekken::encode_chat(&Chat)` accepts string content for `system`, `user` and
`assistant` roles, with a final user turn. It requires the Nano v15 settings
profile. The optional `reasoning_effort` field accepts `low`, `high` (default)
or `max`. The formatter inserts BOS once, settings before the first user,
instruction markers around user turns and EOS after past assistant replies.
Message text is encoded as ordinary IDs, including literal marker names.

Each system message stays separate. Consecutive user or assistant messages
follow the [v15 text normalization rules](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/protocol/instruct/normalize.py#L30-L90).
Assistant history drops [trailing ASCII spaces](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/tokens/tokenizers/instruct.py#L638-L641).
The [settings syntax](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/tokens/tokenizers/instruct.py#L1513-L1558)
preserves the space after the JSON colon.

With the same local tokenizer and optional reference package, compare the
complete ID lists for a conversation.

```sh
request='{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi! "},{"role":"user","content":"Explain [INST]."}],"reasoning_effort":"low"}'
printf '%s' "$request" | cargo run --locked --offline --release \
  -p tarnik-tekken --example tekken_chat -- "$TEKKEN"
python3 - "$TEKKEN" "$request" <<'PY'
import json, sys
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
tokenizer = MistralTokenizer.from_file(sys.argv[1], mode=ValidationMode.serving)
request = ChatCompletionRequest(model="NemoChonk-Nano-95B-A7B-Preview", **json.loads(sys.argv[2]))
print(json.dumps(tokenizer.encode_chat_completion(request).tokens))
PY
```

This text subset excludes structured content, tool calls, assistant
prefixes, JSON schemas and truncation. The library does not execute a
model or modify the server's default template.

This is original Apache-2.0 code. The [Mistral model
license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
applies separately. No vocabulary is distributed with this crate.
