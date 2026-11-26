# syntax=docker/dockerfile:1.7

# nanoserve container image: multi-stage, CPU-only torch. MPS is macOS-only,
# so this image does not use a GPU. it is for packaging checks, not for
# performance. see deploy/README.md for what currently works on CPU.

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# install build tooling only in the builder stage
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential git && \
    rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv

# install torch (cpu wheels) first so the heavy download is cached
# independently of project source changes. it goes into the same venv as the
# rest, so the later install sees it and does not pull another torch from PyPI.
RUN /opt/venv/bin/pip install \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch>=2.6,<2.9"

# runtime deps from pyproject.toml, minus torch (above) and torchao (only
# needed for the torchao_int8 quant mode)
RUN /opt/venv/bin/pip install \
      "transformers>=4.56" \
      "sentencepiece>=0.2" \
      "numpy>=1.26" \
      "pydantic>=2.8" \
      "typer>=0.12" \
      "rich>=13.7" \
      "psutil>=6.0" \
      "httpx>=0.27" \
      "fastapi>=0.115" \
      "uvicorn>=0.32" \
      "prometheus-client>=0.21"


FROM python:3.11-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    NANOSERVE_BATCHING_MODE=serial \
    NANOSERVE_MAX_BATCH_SIZE=1 \
    NANOSERVE_QUANT_MODE=none

WORKDIR /app

# copy the pre-built venv from the builder stage (no compilers in runtime)
COPY --from=builder /opt/venv /opt/venv

# copy application source last so code-only changes don't bust the dep cache
COPY src/ ./src/
COPY pyproject.toml README.md LICENSE ./
RUN pip install --no-deps --no-cache-dir -e .

# run as an unprivileged user. the huggingface cache directory has to exist and
# be owned by that user, otherwise a volume mounted there is created as root and
# the model download fails.
RUN useradd --system --uid 10001 --create-home --home-dir /home/serve nanoserve && \
    mkdir -p /app/.cache/huggingface && \
    chown -R nanoserve:nanoserve /app /home/serve
USER nanoserve

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request as u, sys; \
                 sys.exit(0 if u.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"

# start uvicorn directly so the NANOSERVE_* variables above (and from compose or
# the ConfigMap) take effect. `nanoserve serve` overwrites them with its flags.
CMD ["uvicorn", "nanoserve.server.api:app", "--host", "0.0.0.0", "--port", "8000"]
