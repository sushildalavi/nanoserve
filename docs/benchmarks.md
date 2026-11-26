# Benchmarks

Everything on this page is historical. The rows in `results/` were recorded in April 2026 on an Apple
Silicon MacBook Air and have not been reproduced since. Each row is one run. The code changed between
runs; the `commit` column records the revision where it was captured.

## Method

The runner (`src/nanoserve/bench/runner.py`) draws prompts from `prompts/bench_prompts.jsonl` with a fixed
seed and sends them either closed-loop (a fixed number in flight) or with Poisson arrivals. TTFT is the
time from dispatching a request to receiving its first text chunk, including any queueing inside the
backend. All backends decode greedily.

The CSV does not record `max_new_tokens`, the admission policy or the number of requests in flight inside
the engine. Where this page gives them, they come from the sweep scripts (some since removed from the
tree; see commit `66ef206`) or are inferred from the batched-step share.

## What can and cannot be compared

| Column | Problem |
| --- | --- |
| `decode_tok_s`, TPOT (engine rows) | Tokens are counted by re-tokenizing the returned text, which has lost its spaces (see the README). The count is too high. For example, one serial fp16 row reports 37.6 tok/s although its median decode forward pass is 33.7 ms, which allows about 30. |
| `decode_tok_s`, TPOT (llama.cpp rows) | Tokens are estimated as characters divided by four. |
| `decode_tok_s` (all rows) | A per-request decode rate, not total system throughput. |
| MLX speed columns | The backend sends the raw prompt without a chat template. Median TPOT is 0.0 and median end-to-end time is within about a millisecond of median TTFT, so the typical request returned at most one text chunk, probably because the model stopped early. These rows measure a different workload. |
| `mem_peak_mb` | Process RSS, sampled once after loading in closed-loop runs. It varies from 87 MB to 2097 MB across fp16 runs and does not reliably include MPS allocations. |
| `prefix_cache`, `paging` | Always `off`. Use `prefix_cache_hit_rate`; there is no paging. |
| `rps` across tables | Depends on output length and `max_new_tokens`, so compare only within a table. |

Wall-clock TTFT, requests per second within one setup, forward-pass time and the batched-step share do not
depend on token counting.

The PyTorch engine and the Hugging Face baseline also tokenize slightly differently: the baseline adds a
BOS token on top of the chat template and the engine does not.

## Baselines

Poisson arrivals at 2 req/s with 100 requests, except the last row (closed-loop, concurrency 1, 20
requests).

| Backend | Weights | Requests/s | p50 TTFT | p95 TTFT |
| --- | --- | --- | --- | --- |
| Hugging Face `generate` (MPS) | fp16 | 0.17 | 247 s | 489 s |
| llama.cpp | Q8_0 | 1.43 | 5.0 s | 9.9 s |
| llama.cpp | Q4_K_M | 1.16 | 12.3 s | 22.9 s |
| Hugging Face `generate` (MPS), closed-loop | fp16 | 0.18 | 135 ms | 253 ms |

The Hugging Face baseline serves one request at a time, so under Poisson load its TTFT is mostly queueing.
Output lengths were not recorded per row, and llama.cpp applies its own chat template.

## Engine: serial and continuous mode

The first two rows are closed-loop (10 and 20 requests). The rest use Poisson arrivals with 40 requests.
These were recorded before the admission policy option existed.

| Mode | Load | Requests/s | p50 TTFT | Mean sequences per step |
| --- | --- | --- | --- | --- |
| serial | concurrency 1 | 0.37 | 102 ms | 1.00 |
| continuous | concurrency 4 | 0.46 | 259 ms | 3.75 |
| serial | 2 req/s | 0.34 | 40.8 s | 1.00 |
| continuous | 1 req/s | 0.35 | 17.5 s | 3.76 |
| continuous | 2 req/s | 0.33 | 35.5 s | 3.89 |
| continuous | 4 req/s | 0.35 | 41.2 s | 3.88 |

"Mean sequences per step" counts scheduled sequences. It does not show whether they shared a forward pass,
which is why the batched-step share was added.

## Admission policy

Continuous mode, batch size 4, Poisson 2 req/s, 20 requests, `max_new_tokens=32`.

| Weights | Policy | Requests/s | p50 TTFT | Batched-step share | p50 forward |
| --- | --- | --- | --- | --- | --- |
| fp16 | `fcfs` | 0.74 | 7.1 s | 0.00 | 36 ms |
| fp16 | `synchronized` | 0.82 | 6.7 s | 0.83 | 111 ms |
| INT8 | `fcfs` | 0.24 | 29.7 s | 0.00 | 124 ms |
| INT8 | `synchronized` | 0.48 | 15.1 s | 0.83 | 205 ms |

Under `fcfs` no step was batched. `synchronized` batched most steps. The batched forward pass takes about
three times as long as a single one for fp16, so the gain there is modest.

## Prefix cache

`--shared-prefix-tokens` counts words, not tokens, and is capped by the 67-word template in
`bench/workload.py`. With the TinyLlama tokenizer, 30 words is about 44 tokens, and the value 200 in the
CSV means the whole template, about 93 tokens.

| Setup | Cache | Requests/s | p50 TTFT | Hit rate |
| --- | --- | --- | --- | --- |
| serial, concurrency 4, full template, 12 requests | off | 1.37 | 2.20 s | |
| | on | 1.51 | 1.96 s | 0.92 |
| serial, concurrency 4, 30 words, 20 requests | off | 0.83 | 3.71 s | |
| | on | 0.81 | 3.60 s | 0.95 |
| `synchronized`, Poisson 2 req/s, 30 words, 20 requests | off | 0.86 | 5.76 s | |
| | on | 0.90 | 5.47 s | 0.95 |

Two earlier rows (commit `b91a2e7`), recorded before longest-prefix lookup existed, have a 0.00 hit rate
and are not shown.

In the last pair the batched-step share fell from 0.83 to 0.00 when the cache was on. With samples this
small, differences of a few percent are within what a repeat run could change.

## Quantization speed

Serial engine on MPS.

| Weights | Requests | Requests/s | p50 TTFT | p50 forward |
| --- | --- | --- | --- | --- |
| fp16 | 10 | 0.87 | 63 ms | 33.7 ms |
| INT8, hand-written | 10 | 0.12 | 302 ms | 258.4 ms |
| INT8, torchao | 10 | 0.13 | 280 ms | 240.1 ms |
| INT4, hand-written | 30 | 0.02 | 661 ms | 635.5 ms |

Every quantized path was several times slower per forward pass. The hand-written layers rebuild fp16
weights on each call, and the torchao path showed a similar cost on this device.

Two earlier closed-loop INT8 runs, 10 requests each, showed no gain from continuous mode: 0.13 requests/s
serial at concurrency 1 and 0.13 continuous at concurrency 4 (p50 TTFT 271 ms and 897 ms).

INT4 under Poisson 2 req/s, batch size 4, 30 requests:

| Policy | Requests/s | p50 TTFT | Batched-step share |
| --- | --- | --- | --- |
| `fcfs` | 0.027 | 481 s | 0.04 |
| `synchronized` | 0.073 | 174 s | 0.78 |

## MLX

Serial, 30 requests, `max_new_tokens=64`. See the caveat above before using these numbers: they are not
evidence of a speed-up over the PyTorch rows.

| Weights | Requests/s | p50 TTFT | p50 end to end | p95 end to end |
| --- | --- | --- | --- | --- |
| fp16 | 4.62 | 100 ms | 100 ms | 1227 ms |
| INT4 | 8.41 | 58 ms | 59 ms | 469 ms |

## Quality

`results/eval.csv`, torch 2.8.0. Perplexity uses a 512-token sliding window over a WikiText-2 validation
slice (21,550 tokens). Accuracy is on the first 100 HellaSwag validation items, scored by the lowest mean
negative log-likelihood of each ending. The PyTorch rows load the Hugging Face model directly with the
quantized layers; they do not go through the serving engine.

| Runtime and weights | Perplexity | Change from same-runtime fp16 | HellaSwag accuracy |
| --- | --- | --- | --- |
| PyTorch fp16 | 6.8695 | | 0.58 |
| PyTorch INT8 | 6.8702 | +0.01% | 0.58 |
| PyTorch INT4 | 9.2494 | +34.6% | 0.52 |
| MLX fp16 | 6.8690 | | 0.58 |
| MLX INT4 | 7.2545 | +5.6% | 0.58 |

The two INT4 paths use different quantization granularity (one scale per row in PyTorch, one per 64
weights in MLX), so the gap between them is not a runtime effect. One hundred items is too few to resolve
accuracy differences of a few points.

## Running new benchmarks

```bash
.venv/bin/nanoserve baseline nanoserve --batching-mode continuous --max-batch-size 4 \
    --admission-policy fcfs --workload poisson --rate 2.0 --num-requests 20 --max-new-tokens 32
bash scripts/runInt4Sweep.sh                 # N and MAX_NEW override the run size
bash scripts/runMlxSweep.sh                  # needs the mlx extra
.venv/bin/nanoserve eval all --quant fp16,int8,int4,fp16-mlx,int4-mlx
.venv/bin/python scripts/benchmark_matrix.py # print the CSV rows as a Markdown table
```

Each run appends a row to `results/ablations.csv` or `results/eval.csv` and writes per-request records to
`results/runs/` (not tracked). `eval all --offline` uses small built-in fixtures; its numbers are not
comparable with the table above. Fix the token counting and MLX prompt template before publishing new
throughput figures.
