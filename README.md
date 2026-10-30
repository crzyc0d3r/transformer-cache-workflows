# Transformer cache workflows

Run actual Hugging Face `DynamicCache` and `StaticCache` operations on a tiny locally constructed Llama model. Inspect cache growth during generation, reuse a conversation only when its consumed token prefix is identical, reset after edits, and branch several continuations from independently copied prefix caches. A separate module builds explicit Anthropic prompt-cache breakpoints and extracts returned usage counters.

The offline example creates 5,712 random parameters and a 32-token vocabulary directly from configuration. It downloads no weights or tokenizer and measures no language quality or performance. The point is to exercise real attention tensors and verify cached results against fresh computation.

## Run

Use Python 3.12 or newer and an activated virtual environment (the pinned NumPy version requires 3.12+):

```text
python -m pip install -r requirements.txt
python -B demo.py
python -B -m unittest discover -s tests -v
```

Dependencies are pinned to the locally exercised stack: PyTorch 2.9.1, Transformers 4.57.3, and NumPy 2.5.2. The tested PyTorch distribution reports `2.9.1+cu128`; the example explicitly uses CPU float32 and does not require CUDA. Transformers cache APIs change across releases. This project deliberately uses its pinned 4.57.3 API, including `DynamicCache()` and `StaticCache(config=..., max_cache_len=...)`; it is not a promise of compatibility with a different major release.

`demo.py` prints JSON with real cache lengths, exact generated token comparisons, a mutation reset, branch isolation, and configuration-only examples for quantized and hosted caches. All generation uses fixed-count greedy decoding and deliberately does not implement EOS stopping or a user-facing chatbot.

## Safe token reuse

`TokenSession.logits(full_tokens)` compares the entire previously consumed token sequence with the new input. If it remains an exact prefix, only the uncached suffix is passed to the model, with a full-length attention mask and explicit cache positions. If a consumed token changes or the sequence shrinks, the session discards the cache before computing again. An exact repeat returns a copy of the previously computed final logits.

The last sampled token is not processed until the next model call. After generating `k` tokens, the cache therefore contains `prompt_length + k - 1` positions in this non-sliding example. A later turn includes that final token among the uncached suffix. Tests compare both logits and greedy output against fresh full-prefill computation.

`SharedPrefix` pre-fills a native static cache once. Each `branch(full_tokens)` deep-copies that cache, so one continuation cannot mutate another. Every branch verifies the exact tokenized prefix. Concatenating the same text is insufficient proof: token boundaries, chat templates, normalization, reasoning markers, and tool formatting can change token IDs. Tokenize the fully rendered conversation and let exact token comparison decide reuse. A branch with a different prefix is rejected rather than silently using incompatible tensors.

These helpers support one unpadded sequence on an unchanged eval-mode causal model with ordinary full-context attention. They are not batch, sliding-window, multimodal, sharded-device, concurrent, or production cache managers. Injected caches must be fresh and empty; prefilled caches cannot be reused without their exact consumed-token metadata. Static capacity must not exceed the model's context limit. Do not mutate the exposed cache or change model weights/configuration between calls. The smoke model is the supported reference configuration; adapt and verify other model families separately.

## Optional quantized cache

`quantized_generation_options()` returns documented 4-bit Quanto generation settings without constructing a backend. To deliberately run a quantized cache on a suitable separately loaded model:

```python
from cache_workflows import quantized_generation_options

# model and inputs are your explicitly loaded compatible model and token tensors.
output = model.generate(**inputs, max_new_tokens=20, do_sample=False,
                        **quantized_generation_options(nbits=4))
```

The optional backend is declared in `requirements-optional.txt`. Its actual allocation, quantization error, memory reduction, model compatibility and runtime throughput have not been tested. The tiny model's head dimensions are intentionally small and are not a meaningful Quanto benchmark.

## Optional hosted prompt-cache request

`prompt_cache.cache_payload` puts `cache_control={"type":"ephemeral"}` on stable system content and leaves the changing question below the breakpoint. It does not contact a provider or read credentials. `prompt_cache.ask` accepts an injected client; deliberately passing a real SDK client sends a billable model request. The shipped demo never creates such a client.

For an explicit external experiment, install the optional SDK and choose a currently supported model ID:

```python
import os
import anthropic
from prompt_cache import ask

# Set ANTHROPIC_API_KEY and ANTHROPIC_MODEL in your own environment first.
with anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]) as client:
    response, usage = ask(client, os.environ["ANTHROPIC_MODEL"],
                          "Stable technical instructions. " * 400,
                          "Explain the main idea.")
    print(usage)
```

Usage reports `cache_creation_input_tokens`, `cache_read_input_tokens`, ordinary `input_tokens`, and `output_tokens`. Missing counters remain `None`; no hit is inferred. Cache eligibility, minimum length, TTL, eviction, supported model and current pricing are provider-controlled. This project does not encode pricing claims or guarantee that a breakpoint produces a hit. Tests exercise Anthropic 0.115.0 with an in-memory HTTP mock transport while socket connections are blocked. They prove request/response wiring, not live caching behavior.

For a separate actual SentenceTransformer response-cache experiment and its false-positive cases, see [semantic-cache-pitfalls](https://github.com/crzyc0d3r/semantic-cache-pitfalls). Semantic answer reuse has a different correctness contract from exact KV-prefix reuse and is outside this lab.

```mermaid
flowchart LR
    T[Full token IDs] --> V{Exact consumed prefix?}
    V -->|yes| U[Forward uncached suffix]
    V -->|no| R[Reset native cache]
    R --> U
    U --> D[Native logits and greedy token]
    P[Static prefix prefill] --> C[Independent cache copies]
    C --> U
    S[Stable instructions plus changing question] --> B[Explicit provider breakpoint payload]
    B --> M[Injected client and usage counters]
```

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `cache_workflows.py` | Tiny local model construction, validated token IDs, exact-prefix session reuse/reset, native generation inspection, independent static branches and optional quantized generation settings. |
| `prompt_cache.py` | Provider request payload, explicit injected-client call and usage counter extraction; imports no SDK and creates no network client. |
| `demo.py` | Offline entry point connecting native cache experiments and payload-only configuration examples into JSON evidence. |
| `tests/test_workflows.py` | Actual tiny-model cached/fresh parity, cache lengths, branch tensor independence, input guards, and fake/provider SDK mock-transport contracts. |
| `requirements.txt` | Pinned native CPU smoke dependency versions. |
| `requirements-optional.txt` | Optional provider SDK and Quanto backend; neither is needed by the demo. |
| `.gitignore` | Excludes caches, environment files, model/data downloads and generated artifacts. |

## References and verification limits

- [Transformers upstream](https://github.com/huggingface/transformers) and [version 4.57.3 cache guide](https://huggingface.co/docs/transformers/v4.57.3/en/kv_cache)
- [Transformers 4.57.3 native cache source](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) and [prompt caching documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [Sentence Transformers upstream](https://github.com/huggingface/sentence-transformers), used in the separate linked response-cache project

Verified: local random-model dynamic/static cache tensors, prefix edits, multi-turn append parity, isolated branches, and mocked SDK serialization. Not verified: pretrained language quality, large-model inference, GPU speed or memory gains, quantized backend execution, hosted provider responses or cache hit rates. No model download or cloud request is part of the included smoke command.
