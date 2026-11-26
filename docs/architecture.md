# Architecture

## Components

| Path under `src/nanoserve/` | Responsibility |
| --- | --- |
| `engine/service.py` | `SubmitRequest`, `TokenEvent` and the `EngineService` protocol |
| `engine/sequence.py` | Per-request state: prompt, output, KV cache, padding, timestamps |
| `engine/scheduler.py` | Waiting, running and finished queues plus the admission policy. No tensors |
| `engine/engine.py` | Model loading, the driver thread, prefill and decode |
| `engine/prefix_cache.py` | LRU cache of KV snapshots keyed by token prefix |
| `engine/quant.py`, `engine/quant_int4.py` | Weight-only replacements for `nn.Linear` |
| `server/` | FastAPI app, response schemas, Prometheus registry |
| `baselines/` | One `Backend` adapter per runtime, used by the benchmark runner |
| `bench/` | Prompt arrival generation, per-request timing, CSV and JSON output |

The scheduler holds no model state, so it is tested without PyTorch weights (`tests/test_scheduler.py`).

## Request lifecycle

1. `submit` tokenizes the prompt with the chat template, creates a `Sequence` and an `asyncio.Queue`, and
   adds the sequence to the scheduler under a lock. `submit_many` adds several under one lock, so the
   driver sees them together.
2. The driver thread calls `admit_ready`, then prefills the admitted sequences.
3. It asks for every sequence in the decoding state and runs one step for all of them.
4. Each new token is decoded against the accumulated output ids, preserving tokenizer-dependent whitespace,
   and the text delta is handed to the event loop with `call_soon_threadsafe`.
5. After prefill and each decode step, sequences that reached their token limit or end-of-sequence token are
   marked finished.
   The consumer calls `retire` to drop them.

The engine must be started and consumed on the same event loop, because the driver keeps a reference to
it. A test fixture that started the engine on one loop and consumed on another hung for this reason.

## Admission and batching

`serial` batching mode runs one sequence at a time. `continuous` mode allows up to `max_batch_size`
running sequences, under one of two admission policies:

- `fcfs` admits a waiting sequence as soon as a slot is free.
- `synchronized` admits nothing while any sequence is running.

A decode step is batched only if at least two sequences are decoding and all their caches have the same
length. Otherwise each sequence gets its own forward pass. This is the central limitation of the design:

- A sequence admitted mid-flight has a shorter cache than the others, so under `fcfs` the whole step falls
  back to per-sequence decoding. The recorded `fcfs` runs show a batched-step share of 0.00.
- `synchronized` keeps lengths aligned by admitting a whole batch at once. That is static batching:
  arrivals wait for the slowest sequence in the current batch.

Removing the restriction would require padding or concatenating caches of different lengths when they are
stacked.

## Left padding

When two or more sequences are admitted together in continuous mode, `_prefill_batch` left-pads the
prompts to the longest one and passes an attention mask. Each sequence records its `pad_len`, and later
decode steps rebuild the mask from it, for both batched and single forward passes. A sequence that
finishes simply leaves the batch; the others keep equal lengths.

Caches are stacked along the batch dimension before a batched step and split again afterwards. Both
operations copy tensors on every step.

## Prefix cache

After prefill without a cache hit, the engine stores a deep copy of the KV cache under a hash of the prompt
tokens. This applies to both serial and batched prefill. A lookup scans all entries for the longest common prefix, ignores matches
shorter than 8 tokens, and always leaves at least one prompt token to prefill. A partial match slices the
cached tensors to the matched length.

Costs and gaps:

- Lookup is linear in the number of entries, and a hit copies the cached tensors.
- If any newly admitted sequence would hit the cache, the engine prefills that group one by one. The
  resulting cache lengths differ, so decoding is usually per sequence too.
- This is not paged KV. Sharing pages between sequences would need custom attention kernels.

## Quantization

| Mode | Weights | Compute |
| --- | --- | --- |
| `int8` | Per-row symmetric INT8, fp16 scales | Dequantize, then fp16 matmul |
| `int4` | Per-row symmetric INT4, two values per byte | Unpack, dequantize, then fp16 matmul |
| `torchao_int8` | torchao `int8_weight_only` | Handled by torchao |
| MLX `int4`, `int8` | `mlx.nn.quantize`, groups of 64 | MLX quantized matmul (benchmark backend only) |

The hand-written modes replace every `nn.Linear`, including the output head.

## Serving layer

The FastAPI app owns one engine for its lifetime and is configured through `NANOSERVE_*` environment
variables. Metrics live in a dedicated registry:

| Metric | Type |
| --- | --- |
| `nanoserve_requests_total{status}` | counter |
| `nanoserve_input_tokens_total` | counter, never incremented yet |
| `nanoserve_output_tokens_total` | counter |
| `nanoserve_ttft_seconds`, `nanoserve_tpot_seconds`, `nanoserve_e2e_seconds` | histogram |
| `nanoserve_active_seqs`, `nanoserve_batched_forward_frac`, `nanoserve_prefix_cache_size` | gauge, read at scrape time |
| `nanoserve_prefix_cache_hits_total`, `nanoserve_prefix_cache_misses_total` | counter, updated at scrape time |

Open defects are listed in the [README](../README.md#known-issues).
