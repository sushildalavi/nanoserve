import typer

from nanoserve.bench.runner import run_baseline
from nanoserve.config import ModelSpec

app = typer.Typer(help="nanoserve cli", no_args_is_help=True)
baseline_app = typer.Typer(help="run a baseline backend end-to-end")
bench_app = typer.Typer(help="run benchmark workloads")
eval_app = typer.Typer(help="run the quality eval harness")
app.add_typer(baseline_app, name="baseline")
app.add_typer(bench_app, name="bench")
app.add_typer(eval_app, name="eval")


@app.command("serve")
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    batching_mode: str | None = typer.Option(None, help="serial | continuous"),
    max_batch_size: int | None = typer.Option(None),
    quant_mode: str | None = typer.Option(None, help="none | int8 | int4 | torchao_int8"),
    admission_policy: str | None = typer.Option(None, help="fcfs | synchronized"),
    prefix_cache_capacity: int | None = typer.Option(None, help="0 disables"),
    max_queue_depth: int | None = typer.Option(None, help="max waiting requests; 0=unlimited"),
    request_timeout_s: float | None = typer.Option(None, help="per-request token timeout (s); 0=disabled"),
    max_prompt_tokens: int | None = typer.Option(None, help="max prompt length in tokens; 0=unlimited"),
):
    """start the openai-compatible api server. flags are passed to the
    engine via env vars so the same defaults work whether you set them
    here or via NANOSERVE_* in the deployment environment.
    """
    import os

    import uvicorn

    settings = {
        "NANOSERVE_BATCHING_MODE": batching_mode,
        "NANOSERVE_MAX_BATCH_SIZE": max_batch_size,
        "NANOSERVE_QUANT_MODE": quant_mode,
        "NANOSERVE_ADMISSION_POLICY": admission_policy,
        "NANOSERVE_PREFIX_CACHE_CAPACITY": prefix_cache_capacity,
        "NANOSERVE_MAX_QUEUE_DEPTH": max_queue_depth,
        "NANOSERVE_REQUEST_TIMEOUT_S": request_timeout_s,
        "NANOSERVE_MAX_PROMPT_TOKENS": max_prompt_tokens,
    }
    for key, value in settings.items():
        if value is not None:
            os.environ[key] = str(value)

    resolved = {
        key: os.environ.get(key, str(default))
        for key, default in {
            "NANOSERVE_BATCHING_MODE": "continuous",
            "NANOSERVE_MAX_BATCH_SIZE": 4,
            "NANOSERVE_QUANT_MODE": "none",
            "NANOSERVE_ADMISSION_POLICY": "synchronized",
            "NANOSERVE_PREFIX_CACHE_CAPACITY": 16,
        }.items()
    }

    typer.echo(
        f"starting nanoserve api on {host}:{port} "
        f"(batching={resolved['NANOSERVE_BATCHING_MODE']}, "
        f"max_batch={resolved['NANOSERVE_MAX_BATCH_SIZE']}, "
        f"quant={resolved['NANOSERVE_QUANT_MODE']}, "
        f"admit={resolved['NANOSERVE_ADMISSION_POLICY']}, "
        f"prefix_cache={resolved['NANOSERVE_PREFIX_CACHE_CAPACITY']})"
    )
    uvicorn.run("nanoserve.server.api:app", host=host, port=port, log_level="info")


@baseline_app.command("hf")
def baseline_hf(
    workload: str = "poisson",
    num_requests: int = 100,
    concurrency: int = 4,
    rate: float = 2.0,
    max_new_tokens: int = 128,
):
    from nanoserve.bench.runner import run_baseline
    from nanoserve.config import TINYLLAMA_HF, WorkloadSpec

    run_baseline(
        TINYLLAMA_HF,
        WorkloadSpec(
            kind=workload,
            num_requests=num_requests,
            concurrency=concurrency,
            rate=rate,
            max_new_tokens=max_new_tokens,
        ),
    )


@baseline_app.command("llamacpp")
def baseline_llamacpp(
    quant: str = "Q8_0",
    workload: str = "poisson",
    num_requests: int = 100,
    concurrency: int = 4,
    rate: float = 2.0,
    max_new_tokens: int = 128,
):
    from nanoserve.bench.runner import run_baseline
    from nanoserve.config import TINYLLAMA_GGUF_Q4, TINYLLAMA_GGUF_Q8, WorkloadSpec

    model = TINYLLAMA_GGUF_Q8 if quant == "Q8_0" else TINYLLAMA_GGUF_Q4
    run_baseline(
        model,
        WorkloadSpec(
            kind=workload,
            num_requests=num_requests,
            concurrency=concurrency,
            rate=rate,
            max_new_tokens=max_new_tokens,
        ),
    )


@baseline_app.command("mlx")
def baseline_mlx(
    quant_mode: str = "fp16",
    workload: str = "closed-loop",
    num_requests: int = 20,
    concurrency: int = 1,
    rate: float = 2.0,
    max_new_tokens: int = 64,
):
    """run the MLX backend — apple's native ML framework with native
    Metal int4/int8 matmul. serial generation only. the int4 row is the
    one worth comparing vs the pytorch-MPS int4 row in ablations.csv.
    """
    from nanoserve.bench.runner import run_baseline
    from nanoserve.config import WorkloadSpec, tinyllama_mlx

    run_baseline(
        tinyllama_mlx(quant_mode=quant_mode),
        WorkloadSpec(
            kind=workload,
            num_requests=num_requests,
            concurrency=concurrency,
            rate=rate,
            max_new_tokens=max_new_tokens,
        ),
    )


@baseline_app.command("nanoserve")
def baseline_nanoserve(
    batching_mode: str = "serial",
    max_batch_size: int = 1,
    quant_mode: str = "none",
    admission_policy: str = "fcfs",
    prefix_cache_capacity: int = 0,
    workload: str = "closed-loop",
    num_requests: int = 20,
    concurrency: int = 1,
    rate: float = 2.0,
    max_new_tokens: int = 128,
    shared_prefix_tokens: int = 0,
):
    """run the nanoserve engine as a backend. flag-flipped ablation: pass
    batching_mode=serial|continuous, quant_mode=none|int8|int4|torchao_int8,
    admission_policy=fcfs|synchronized, etc.
    """
    from nanoserve.config import WorkloadSpec, tinyllama_nanoserve

    run_baseline(
        tinyllama_nanoserve(
            batching_mode=batching_mode,
            max_batch_size=max_batch_size,
            quant_mode=quant_mode,
            admission_policy=admission_policy,
            prefix_cache_capacity=prefix_cache_capacity,
        ),
        WorkloadSpec(
            kind=workload,
            num_requests=num_requests,
            concurrency=concurrency,
            rate=rate,
            max_new_tokens=max_new_tokens,
            shared_prefix_tokens=shared_prefix_tokens,
        ),
    )


@bench_app.command("sweep")
def bench_sweep(
    preset: str = typer.Option("standard", help="smoke | standard | full"),
    max_new_tokens: int = typer.Option(32, help="tokens to generate per request"),
):
    """run a predefined ablation sweep and append rows to ablations.csv.

    smoke   — 1 config, 10 requests. quick sanity check that the stack works.
    standard — serial + continuous, closed-loop + poisson, 30 requests each.
    full    — all quant modes, batching policies, and workload types; 50
              requests each. runs for several minutes per config.
    """
    from nanoserve.config import WorkloadSpec, tinyllama_nanoserve

    def _ns(
        batching: str = "serial",
        batch_size: int = 1,
        quant: str = "none",
        admit: str = "fcfs",
        cache: int = 0,
    ) -> "ModelSpec":
        return tinyllama_nanoserve(
            batching_mode=batching,
            max_batch_size=batch_size,
            quant_mode=quant,
            admission_policy=admit,
            prefix_cache_capacity=cache,
        )

    def _wl(
        kind: str = "closed-loop",
        n: int = 30,
        conc: int = 1,
        rate: float = 2.0,
    ) -> WorkloadSpec:
        return WorkloadSpec(
            kind=kind,
            num_requests=n,
            concurrency=conc,
            rate=rate,
            max_new_tokens=max_new_tokens,
        )

    if preset == "smoke":
        configs = [
            (_ns(), _wl(n=10)),
        ]
    elif preset == "standard":
        configs = [
            (_ns(),                                                      _wl(n=30)),
            (_ns(batching="continuous", batch_size=4, admit="synchronized"), _wl(n=30, conc=4)),
            (_ns(),                                                      _wl(kind="poisson", n=30, rate=2.0)),
            (_ns(batching="continuous", batch_size=4, admit="synchronized"), _wl(kind="poisson", n=30, conc=4, rate=2.0)),
        ]
    elif preset == "full":
        configs = [
            (_ns(),                                                      _wl(n=50)),
            (_ns(batching="continuous", batch_size=4, admit="fcfs"),     _wl(n=50, conc=4)),
            (_ns(batching="continuous", batch_size=4, admit="synchronized"), _wl(n=50, conc=4)),
            (_ns(quant="int8"),                                          _wl(n=50)),
            (_ns(quant="int4"),                                          _wl(n=50)),
            (_ns(cache=16),                                              _wl(n=50)),
            (_ns(cache=16, batching="continuous", batch_size=4, admit="synchronized"), _wl(n=50, conc=4)),
            (_ns(),                                                      _wl(kind="poisson", n=50, rate=2.0)),
            (_ns(batching="continuous", batch_size=4, admit="synchronized"), _wl(kind="poisson", n=50, conc=4, rate=2.0)),
        ]
    else:
        typer.echo(f"unknown preset '{preset}'. choose: smoke, standard, full", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"[sweep] preset={preset} configs={len(configs)} "
        f"max_new_tokens={max_new_tokens}"
    )
    for i, (model_spec, workload_spec) in enumerate(configs):
        typer.echo(
            f"\n[sweep] {i + 1}/{len(configs)}: "
            f"batching={model_spec.batching_mode} "
            f"quant={model_spec.quant_mode} "
            f"cache={model_spec.prefix_cache_capacity} "
            f"workload={workload_spec.kind}"
        )
        run_baseline(model_spec, workload_spec)

    typer.echo(f"\n[sweep] done — {len(configs)} runs written to ablations.csv")


@eval_app.command("all")
def eval_all(
    quant: str = typer.Option(
        "fp16,int8,int4",
        help=(
            "comma-separated quant modes. supported: fp16, int8, int4, "
            "torchao_int8 (pytorch-MPS); fp16-mlx, int4-mlx, int8-mlx (MLX)."
        ),
    ),
    hs_items: int = 100,
    offline: bool = typer.Option(
        False,
        help="skip huggingface datasets loads; use the committed fallback fixtures",
    ),
):
    """run perplexity + hellaswag on the given quant modes and append
    one row per mode to results/eval.csv. quant modes are run in the
    listed order, model is unloaded between each to keep peak memory
    bounded.
    """
    from nanoserve.eval.runner import run_eval

    modes = [m.strip() for m in quant.split(",") if m.strip()]
    run_eval(
        quant_modes=modes,
        max_hs_items=hs_items,
        prefer_wikitext=not offline,
        prefer_hellaswag=not offline,
    )


@eval_app.command("ppl")
def eval_ppl(quant: str = "fp16", offline: bool = False):
    """just perplexity, one quant mode, no csv write."""
    import torch

    from nanoserve.config import TINYLLAMA_HF
    from nanoserve.eval.perplexity import compute_perplexity, load_corpus, load_model

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    corpus, source = load_corpus(prefer_wikitext=not offline)
    model, tok = load_model(quant, TINYLLAMA_HF.path, device)
    r = compute_perplexity(model, tok, corpus, device)
    typer.echo(
        f"ppl={r['ppl']:.4f} nll={r['nll']:.4f} tokens={r['tokens']} "
        f"corpus={source}"
    )


if __name__ == "__main__":
    app()
