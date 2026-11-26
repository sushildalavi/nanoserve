"""Backend adapter that plugs NanoServeEngine into the existing runner.
lets the phase-1 bench harness drive the phase-2 engine without any
runner-side changes. the flag-flipped ablation rows all run through here.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

from nanoserve.baselines.base import Backend
from nanoserve.config import ModelSpec
from nanoserve.engine.engine import NanoServeEngine
from nanoserve.engine.service import SubmitRequest


class NanoServeBackend(Backend):
    name = "nanoserve"

    def __init__(
        self,
        model: ModelSpec,
        batching_mode: str = "serial",
        max_batch_size: int = 1,
        quant_mode: str = "none",
        admission_policy: str = "fcfs",
        prefix_cache_capacity: int = 0,
    ):
        self.model_spec = model
        self.batching_mode = batching_mode
        self.max_batch_size = max_batch_size
        self.quant_mode = quant_mode
        self.admission_policy = admission_policy
        self.prefix_cache_capacity = prefix_cache_capacity
        self._engine: NanoServeEngine | None = None
        self._final_stats: dict = {}

    async def start(self) -> None:
        self._engine = NanoServeEngine(
            self.model_spec,
            max_batch_size=self.max_batch_size,
            batching_mode=self.batching_mode,
            quant_mode=self.quant_mode,
            admission_policy=self.admission_policy,
            prefix_cache_capacity=self.prefix_cache_capacity,
        )
        await self._engine.start()

    async def stop(self) -> None:
        if self._engine is not None:
            # capture scheduler stats before the engine is torn down
            self._final_stats = self._snapshot_stats()
            await self._engine.stop()
            self._engine = None

    def _snapshot_stats(self) -> dict:
        from nanoserve.bench.metrics import percentile

        stats = self._engine._scheduler.stats
        total_forwards = (
            self._engine.batched_forward_steps + self._engine.single_forward_steps
        )
        batched_frac = (
            self._engine.batched_forward_steps / total_forwards
            if total_forwards
            else 0.0
        )
        fwd = self._engine.forward_ms
        ovh = self._engine.step_overhead_ms
        out = {
            "avg_batch_size": round(stats.avg_batch_size, 3),
            "max_batch_size": stats.max_active,
            "batched_forward_frac": round(batched_frac, 3),
            "forward_p50_ms": round(percentile(fwd, 50), 2) if fwd else 0.0,
            "forward_p95_ms": round(percentile(fwd, 95), 2) if fwd else 0.0,
            "step_overhead_p50_ms": round(percentile(ovh, 50), 2) if ovh else 0.0,
            "step_overhead_p95_ms": round(percentile(ovh, 95), 2) if ovh else 0.0,
            "model_load_ms": round(self._engine.model_load_ms, 1),
            "warmup_ms": round(self._engine.warmup_ms, 1),
        }
        if self._engine.prefix_cache is not None:
            pc = self._engine.prefix_cache
            out["prefix_cache_hit_rate"] = round(pc.hit_rate, 3)
            out["prefix_cache_size"] = len(pc)
        return out

    def count_tokens(self, text: str) -> int:
        if self._engine is None:
            return 0
        return self._engine.count_tokens(text)

    async def generate_stream(
        self, prompt: str, max_new_tokens: int
    ) -> AsyncIterator[str]:
        if self._engine is None:
            raise RuntimeError("backend not started")
        seq_id = await self._engine.submit(
            SubmitRequest(prompt=prompt, max_new_tokens=max_new_tokens)
        )
        async for ev in self._engine.stream(seq_id):
            if ev.done:
                break
            if ev.token_text:
                yield ev.token_text
        self._engine.retire(seq_id)

    def get_stats(self) -> dict:
        if self._engine is not None:
            return self._snapshot_stats()
        return self._final_stats
