"""tests for overload controls: max queue depth, request timeout,
and prompt-length validation.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from nanoserve.config import tinyllama_nanoserve
from nanoserve.engine.engine import EngineState, NanoServeEngine
from nanoserve.engine.service import SubmitRequest


def _engine_ready(max_queue_depth: int = 0, request_timeout_s: float = 0.0, max_prompt_tokens: int = 0) -> NanoServeEngine:
    spec = tinyllama_nanoserve("serial", max_batch_size=1)
    engine = NanoServeEngine(
        spec,
        max_queue_depth=max_queue_depth,
        request_timeout_s=request_timeout_s,
        max_prompt_tokens=max_prompt_tokens,
    )
    engine._state = EngineState.READY
    engine._loop = asyncio.get_event_loop()

    tok = MagicMock()
    tok.pad_token_id = 2
    tok.eos_token_id = 2
    tok.apply_chat_template = MagicMock(return_value="x")
    tok.encode = MagicMock(return_value=list(range(10)))
    engine._tokenizer = tok
    return engine


# --- prompt-length validation ---

@pytest.mark.asyncio
async def test_prompt_too_long_raises_value_error():
    engine = _engine_ready(max_prompt_tokens=5)
    engine._tokenizer.encode = MagicMock(return_value=list(range(10)))  # 10 tokens

    with pytest.raises(ValueError, match="prompt too long"):
        await engine.submit(SubmitRequest(prompt="long prompt", max_new_tokens=4))


@pytest.mark.asyncio
async def test_prompt_at_limit_is_accepted():
    """a prompt exactly at the limit must NOT raise."""
    engine = _engine_ready(max_prompt_tokens=10)
    engine._tokenizer.encode = MagicMock(return_value=list(range(10)))  # exactly 10

    # should not raise ValueError; other errors (no driver) are OK
    try:
        await engine.submit(SubmitRequest(prompt="ok prompt", max_new_tokens=4))
    except ValueError as e:
        pytest.fail(f"should not raise ValueError for prompt at limit: {e}")


@pytest.mark.asyncio
async def test_prompt_length_zero_limit_allows_any():
    """max_prompt_tokens=0 means unlimited."""
    engine = _engine_ready(max_prompt_tokens=0)
    engine._tokenizer.encode = MagicMock(return_value=list(range(9999)))

    try:
        await engine.submit(SubmitRequest(prompt="x", max_new_tokens=1))
    except ValueError as e:
        pytest.fail(f"should not raise ValueError with limit=0: {e}")


# --- queue depth ---

@pytest.mark.asyncio
async def test_queue_full_raises_runtime_error():
    engine = _engine_ready(max_queue_depth=2)
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])

    # fill the waiting queue manually so we don't need the driver
    from nanoserve.engine.sequence import Sequence, next_seq_id
    for _ in range(2):
        s = Sequence(id=next_seq_id(), prompt_ids=[1, 2, 3], max_new_tokens=4)
        engine._scheduler.waiting.append(s)

    with pytest.raises(RuntimeError, match="queue full"):
        await engine.submit(SubmitRequest(prompt="overflow", max_new_tokens=4))


@pytest.mark.asyncio
async def test_queue_under_limit_is_accepted():
    engine = _engine_ready(max_queue_depth=5)
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])

    from nanoserve.engine.sequence import Sequence, next_seq_id
    for _ in range(4):  # 4 < 5
        s = Sequence(id=next_seq_id(), prompt_ids=[1, 2, 3], max_new_tokens=4)
        engine._scheduler.waiting.append(s)

    try:
        await engine.submit(SubmitRequest(prompt="ok", max_new_tokens=4))
    except RuntimeError as e:
        if "queue full" in str(e):
            pytest.fail(f"should not raise queue-full with depth < limit: {e}")


@pytest.mark.asyncio
async def test_unlimited_queue_never_raises_queue_full():
    """max_queue_depth=0 means no limit."""
    engine = _engine_ready(max_queue_depth=0)
    engine._tokenizer.encode = MagicMock(return_value=[1, 2, 3])

    from nanoserve.engine.sequence import Sequence, next_seq_id
    for _ in range(100):
        s = Sequence(id=next_seq_id(), prompt_ids=[1, 2, 3], max_new_tokens=4)
        engine._scheduler.waiting.append(s)

    try:
        await engine.submit(SubmitRequest(prompt="x", max_new_tokens=1))
    except RuntimeError as e:
        if "queue full" in str(e):
            pytest.fail(f"unlimited queue should never raise queue-full: {e}")


# --- request timeout ---

@pytest.mark.asyncio
async def test_stream_timeout_raises_timeout_error():
    """if no token arrives within the timeout window, stream() must raise
    TimeoutError rather than hanging forever.
    """
    engine = _engine_ready(request_timeout_s=0.05)
    engine._loop = asyncio.get_event_loop()

    # inject a queue that never produces a token
    seq_id = 99999
    engine._streams[seq_id] = asyncio.Queue()

    with pytest.raises(TimeoutError):
        async for _ in engine.stream(seq_id):
            pass


@pytest.mark.asyncio
async def test_stream_no_timeout_when_disabled():
    """with request_timeout_s=0, the stream should not time out but instead
    consume the sentinel None and return normally.
    """
    engine = _engine_ready(request_timeout_s=0.0)
    engine._loop = asyncio.get_event_loop()

    from nanoserve.engine.service import TokenEvent
    seq_id = 88888
    q: asyncio.Queue = asyncio.Queue()
    engine._streams[seq_id] = q

    # put one token then the sentinel
    tok = TokenEvent(seq_id=seq_id, token_text="hi", done=False)
    done = TokenEvent(seq_id=seq_id, token_text="", done=True, stop_reason="eos")
    q.put_nowait(tok)
    q.put_nowait(done)
    q.put_nowait(None)

    events = []
    async for ev in engine.stream(seq_id):
        events.append(ev)

    assert len(events) == 2
    assert events[0].token_text == "hi"
    assert events[1].done is True


# --- MPS guard sanity check (no real GPU needed) ---

def test_engine_device_defaults_to_cpu_without_mps():
    """on hosts without MPS (Linux CI), _device must be 'cpu' after
    _device detection logic runs.
    """
    engine = NanoServeEngine(_spec())
    # before start(), device is 'cpu' (the safe default)
    assert engine._device == "cpu"


def _spec():
    return tinyllama_nanoserve("serial", max_batch_size=1)
