"""verify that tokenisation runs off the asyncio event loop so that slow
template processing does not block concurrent SSE streaming or other
event-loop work.

the key invariant: an asyncio coroutine running concurrently with a
submit() call must make progress during the tokenisation step.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from nanoserve.config import tinyllama_nanoserve
from nanoserve.engine.engine import EngineState, NanoServeEngine
from nanoserve.engine.service import SubmitRequest


def _make_engine_with_slow_tokenizer(delay_s: float = 0.2) -> NanoServeEngine:
    """return an engine whose tokenizer sleeps for `delay_s` to simulate
    slow chat-template expansion. the engine is wired up for submit() but
    has no driver thread or real model.
    """
    spec = tinyllama_nanoserve("serial", max_batch_size=1)
    engine = NanoServeEngine(spec, batching_mode="serial", max_batch_size=1)

    class _SlowTokenizer:
        pad_token_id = 2
        eos_token_id = 2

        def apply_chat_template(self, *args, **kwargs):
            time.sleep(delay_s)
            return "dummy prompt"

        def encode(self, text, **kwargs):
            return [1, 2, 3, 4]

    engine._tokenizer = _SlowTokenizer()
    engine._state = EngineState.READY
    return engine


@pytest.mark.asyncio
async def test_slow_tokenisation_does_not_block_event_loop():
    """a concurrent coroutine must advance while tokenisation runs in a thread.

    with asyncio.to_thread(), the slow tokenizer runs in a worker thread
    and the event loop stays free. the concurrent counter should increment
    many times during the 200ms tokenizer delay.
    """
    engine = _make_engine_with_slow_tokenizer(delay_s=0.2)
    engine._loop = asyncio.get_running_loop()

    counter = 0
    stop_counting = False

    async def _count_loop():
        nonlocal counter, stop_counting
        while not stop_counting:
            await asyncio.sleep(0.01)
            counter += 1

    count_task = asyncio.create_task(_count_loop())

    # submit raises because the scheduler has no driver, but what we care
    # about is that it awaited the tokenizer in a thread, not in the loop
    try:
        await engine.submit(SubmitRequest(prompt="hello world", max_new_tokens=8))
    except Exception:
        pass  # expected — no driver thread running

    stop_counting = True
    await count_task

    # with to_thread: counter ≥ 10 (200ms / 20ms slack = 10 iterations min)
    # without to_thread: counter ≈ 0 (event loop would be blocked)
    assert counter >= 5, (
        f"event loop was blocked during tokenisation: counter={counter} "
        "(expected >= 5 with asyncio.to_thread)"
    )


@pytest.mark.asyncio
async def test_concurrent_submits_tokenise_in_parallel():
    """submit_many uses asyncio.gather() over to_thread calls, so N requests
    should tokenise in roughly the time of 1 rather than N × delay.
    """
    engine = _make_engine_with_slow_tokenizer(delay_s=0.1)
    engine._loop = asyncio.get_running_loop()

    reqs = [SubmitRequest(prompt=f"prompt {i}", max_new_tokens=4) for i in range(4)]

    t0 = time.perf_counter()
    try:
        await engine.submit_many(reqs)
    except Exception:
        pass  # expected — no driver thread
    elapsed = time.perf_counter() - t0

    # parallel: should finish in ~100ms (1× delay), not 400ms (4× delay)
    # use 300ms as a generous upper bound for parallel execution
    assert elapsed < 0.35, (
        f"tokenisation took {elapsed:.3f}s for 4 requests with 0.1s delay each; "
        "expected ~0.1s (parallel). tokenisation may not be running concurrently."
    )
