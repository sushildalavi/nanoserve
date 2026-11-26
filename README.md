# nanoserve

A small LLM serving engine for Apple Silicon, written in Python on PyTorch (MPS). It runs its own decode
loop and scheduler around a Hugging Face Llama model, serves a subset of the OpenAI chat completions API,
and includes a benchmark and evaluation harness comparing it with Hugging Face `generate`, llama.cpp and
MLX baselines.

It is an experiment in serving mechanics on one model, TinyLlama-1.1B-Chat, not a general-purpose or
production server. Read [Known issues](#known-issues) before relying on its output.

## How it works

```mermaid
flowchart LR
    C[Client] --> A[FastAPI server]
    A -->|submit| S[Scheduler<br/>waiting, running, finished]
    S --> D[Driver thread]
    D --> P[Prefill<br/>optional prefix cache]
    D --> F[Decode<br/>batched or per sequence]
    P --> Q[Per-request queue]
    F --> Q
    Q -->|SSE or JSON| A
```

- One background thread drives the model. The asyncio side submits sequences and reads tokens from a
  queue per request.
- The decode loop calls `model.forward` directly with a `DynamicCache` per sequence. Decoding is greedy.
- Admission is either `fcfs` (fill free slots as soon as they open) or `synchronized` (wait for the
  running batch to finish, then admit the next one).
- Sequences share a batched forward pass only while their caches have the same length. Prompts admitted
  together are left-padded to that length. In practice batched decoding happens with `synchronized`
  admission, which is batch-at-a-time rather than continuous batching. With `fcfs`, requests join
  mid-flight but the engine then mostly decodes one sequence at a time.
- The prefix cache is a bounded LRU of KV snapshots. A request reuses the longest common token prefix
  (at least 8 tokens) and runs prefill on the remainder. This is not paged KV: hits copy tensors.
- Weight-only quantization: hand-written INT8 and packed INT4 linear layers, plus a torchao INT8 path.
  All of them dequantize and multiply in fp16, so they save memory but are slower than fp16 here.
- The MLX backend is a separate serial path used by the benchmarks. The API server does not use it.

More detail is in [docs/architecture.md](docs/architecture.md).

## Setup

Requires Python 3.11 or later and, for anything that runs well, an Apple Silicon Mac.

```bash
make dev-install                          # creates .venv with runtime and dev dependencies
.venv/bin/pip install -e ".[eval,mlx]"    # optional: evaluation datasets and the MLX backend
```

The TinyLlama weights (about 2 GB) are downloaded from Hugging Face the first time something loads the
model. `make models` is only needed for the llama.cpp baseline: it downloads two GGUF files and builds
`llama-server` from the current llama.cpp sources (needs `git` and `cmake`).

## Running the server

```bash
make serve    # http://127.0.0.1:8000
```

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"tinyllama-1.1b-chat","messages":[{"role":"user","content":"Name three colors."}],"max_tokens":32}'
```

Add `"stream": true` for server-sent events. `.venv/bin/python examples/openai_client.py` sends the same
kind of request from Python.

| Endpoint | Behaviour |
| --- | --- |
| `POST /v1/chat/completions` | `messages`, `max_tokens` (default 256), `stream`. `model` is echoed back. Other fields, including `temperature`, are ignored. |
| `GET /health` | 200 with the engine configuration once the model has loaded. |
| `GET /metrics` | Prometheus text format. |

The server has no authentication. All messages are joined into one user turn before the chat template is
applied, so roles and multi-turn structure are lost.

Options of `nanoserve serve`:

| Flag | Environment variable | Default |
| --- | --- | --- |
| `--batching-mode` (`serial`, `continuous`) | `NANOSERVE_BATCHING_MODE` | `continuous` |
| `--max-batch-size` | `NANOSERVE_MAX_BATCH_SIZE` | `4` |
| `--admission-policy` (`fcfs`, `synchronized`) | `NANOSERVE_ADMISSION_POLICY` | `synchronized` |
| `--quant-mode` (`none`, `int8`, `int4`, `torchao_int8`) | `NANOSERVE_QUANT_MODE` | `none` |
| `--prefix-cache-capacity` (`0` disables) | `NANOSERVE_PREFIX_CACHE_CAPACITY` | `16` |
| `--host`, `--port` | none | `127.0.0.1`, `8000` |

`nanoserve serve` overwrites those variables with its flag values. To configure the server through the
environment, start `uvicorn nanoserve.server.api:app` instead, as the container image does.

## Benchmarks and evaluation

```bash
.venv/bin/nanoserve baseline nanoserve --batching-mode continuous --max-batch-size 4 \
    --admission-policy synchronized --workload poisson --num-requests 20 --max-new-tokens 32
.venv/bin/nanoserve baseline hf          # also: baseline llamacpp, baseline mlx
bash scripts/runInt4Sweep.sh             # also: scripts/runMlxSweep.sh
make eval                                # perplexity and HellaSwag subset
```

Runs append to `results/ablations.csv` and `results/eval.csv`. The committed rows were recorded in April
2026 on an Apple Silicon MacBook Air. They are single runs with 10 to 100 requests, produced by earlier
revisions of the code, and have not been reproduced since.

Selected rows from `results/ablations.csv` (PyTorch engine on MPS, fp16 unless stated):

| Comparison | Before | After |
| --- | --- | --- |
| `fcfs` to `synchronized`, Poisson 2 req/s: share of batched forward steps | 0.00 | 0.83 |
| Same two runs: requests/s | 0.74 | 0.82 |
| fp16 to hand-written INT8, serial: median forward pass | 33.7 ms | 258.4 ms |
| fp16 to hand-written INT4, serial: median forward pass | 33.7 ms | 635.5 ms |

The INT4 serial run used 30 requests and the other two serial runs 10.

Quality from `results/eval.csv` (WikiText-2 validation slice of 21,550 tokens, first 100 HellaSwag
validation items):

| Runtime and weights | Perplexity | HellaSwag accuracy |
| --- | --- | --- |
| PyTorch fp16 | 6.87 | 0.58 |
| PyTorch INT8 | 6.87 | 0.58 |
| PyTorch INT4 (per-row scales) | 9.25 | 0.52 |
| MLX fp16 | 6.87 | 0.58 |
| MLX INT4 (groups of 64) | 7.25 | 0.58 |

The token-per-second columns are not comparable across backends, and the MLX speed rows measured a
different workload. [docs/benchmarks.md](docs/benchmarks.md) covers the recorded runs and explains why.

## Monitoring

```bash
brew install prometheus grafana
make serve        # one terminal
make observe      # another: Prometheus on :9090, Grafana on :3000 (admin / admin)
```

The provisioned dashboard covers request rate, errors, active sequences, batched-forward share, latency
histograms, output token rate and prefix-cache activity. See [ops/README.md](ops/README.md).

## Containers

A CPU-only Dockerfile, a Compose file with Prometheus and Grafana, and Kubernetes manifests are included.
The container starts and serves `/health` and `/metrics`, but completion requests currently never return on
CPU. See [deploy/README.md](deploy/README.md).

## Tests

```bash
make test-unit    # no model and no GPU needed
make parity       # greedy-output parity tests; needs MPS and downloads TinyLlama
make test         # everything
make lint
```

The parity tests compare the engine's greedy tokens with a reference for single, interleaved, batched,
variable-length, early-finishing and prefix-cached sequences, and check that INT8 and INT4 stay close to
fp16 on the first few tokens. Tests marked `model` are skipped on machines without MPS. There is no CI.

## Layout

```text
src/nanoserve/
  engine/       decode loop, scheduler, prefix cache, quantization
  server/       FastAPI app, response schemas, Prometheus metrics
  bench/        workload generation, request metrics, result files
  baselines/    Hugging Face, llama.cpp and engine adapters for the benchmark
  mlx_engine/   MLX benchmark backend
  eval/         perplexity and HellaSwag scoring
scripts/        model download, sweeps, result table rendering
ops/            Prometheus and Grafana configuration
deploy/         Kubernetes manifests
results/        recorded benchmark and evaluation rows
```

## Known issues

- Text returned by the engine loses the spaces between words. Each token is decoded on its own, and the
  Llama tokenizer drops the leading space when it does that. This affects API responses,
  `usage.completion_tokens` and the engine's benchmark token counts.
- On anything other than MPS, completion requests hang: the decode loop calls `torch.mps.synchronize()`
  unconditionally, the driver thread raises, and `/health` still reports 200.
- Any other exception in the driver thread has the same effect. Waiting requests receive no error.
- `max_tokens=1` generates two tokens, and an end-of-sequence token produced by prefill does not stop the
  sequence.
- If a streaming client disconnects, generation continues and the finished sequence, including its KV cache,
  is never released.
- Prompts prefilled as a batch are not stored in the prefix cache, and a cache hit makes the sequences
  around it decode one at a time.
- `nanoserve_input_tokens_total` is never incremented, so that dashboard series stays at zero.
  `usage.prompt_tokens` counts the text before the chat template.
- `nanoserve bench sweep` (and `make bench`) only prints that it is not implemented.
- Out of scope: paged KV cache, sampling, `/v1/completions`, authentication, multiple models.

## License

[MIT](LICENSE)
