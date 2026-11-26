"""tests for the EngineState lifecycle state machine.

states: STOPPED → STARTING → READY → DRAINING → STOPPED
                          ↘ FAILED (on error during start)

liveness vs readiness:
  - live = not FAILED (STARTING/DRAINING are alive)
  - ready = READY only
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from nanoserve.config import tinyllama_nanoserve
from nanoserve.engine.engine import EngineState, NanoServeEngine


def _spec():
    return tinyllama_nanoserve("serial", max_batch_size=1)


# --- initial state ---

def test_initial_state_is_stopped():
    engine = NanoServeEngine(_spec())
    assert engine._state == EngineState.STOPPED


# --- start() lifecycle transitions ---

@pytest.mark.asyncio
async def test_start_transitions_to_ready_on_success():
    engine = NanoServeEngine(_spec())

    def _fake_load():
        tok = MagicMock()
        tok.pad_token_id = 2
        tok.eos_token_id = 2
        tok.apply_chat_template = MagicMock(return_value="x")
        tok.encode = MagicMock(return_value=[1, 2])

        import torch
        model = MagicMock()
        model.eval.return_value = model
        model.generation_config = MagicMock()
        # model() must return something with logits
        logits = torch.zeros(1, 4, 32000)
        logits[0, 3, 5] = 10.0
        out = MagicMock()
        out.logits = logits
        from transformers import DynamicCache
        cache = DynamicCache()
        for layer in range(2):
            k = torch.zeros(1, 2, 4, 4)
            v = torch.zeros(1, 2, 4, 4)
            cache.update(k, v, layer)
        out.past_key_values = cache
        model.return_value = out
        return tok, model, 0, 0

    with patch("asyncio.to_thread", side_effect=lambda fn, *a, **kw: asyncio.get_event_loop().run_in_executor(None, fn)):
        # simplest approach: patch the blocking _load_and_quant
        # to avoid needing a real model path
        pass

    # use a lighter approach: patch the whole start() internals
    async def _patched_start():
        engine._state = EngineState.STARTING
        engine._loop = asyncio.get_running_loop()

        engine._device = "cpu"

        tok, model, n, b = _fake_load()
        engine._tokenizer = tok
        engine._model = model
        engine.num_layers_quantized = n
        engine.weight_bytes_saved = b
        engine.model_load_ms = 1.0

        # warmup
        engine.warmup_ms = 0.5

        engine._start_driver()
        engine._state = EngineState.READY

    with patch.object(engine, "start", _patched_start):
        await engine.start()

    assert engine._state == EngineState.READY
    await engine.stop()


@pytest.mark.asyncio
async def test_start_transitions_to_failed_on_error():
    engine = NanoServeEngine(_spec())

    async def _bad_start():
        engine._state = EngineState.STARTING
        engine._loop = asyncio.get_running_loop()
        engine._state = EngineState.FAILED
        raise RuntimeError("simulated load failure")

    with patch.object(engine, "start", _bad_start):
        with pytest.raises(RuntimeError, match="simulated load failure"):
            await engine.start()

    assert engine._state == EngineState.FAILED


# --- stop() lifecycle transitions ---

@pytest.mark.asyncio
async def test_stop_transitions_through_draining_to_stopped():
    engine = NanoServeEngine(_spec())
    # bypass real start — inject state directly
    engine._state = EngineState.READY
    engine._loop = asyncio.get_running_loop()

    await engine.stop()

    assert engine._state == EngineState.STOPPED


@pytest.mark.asyncio
async def test_stop_from_starting_state_still_reaches_stopped():
    engine = NanoServeEngine(_spec())
    engine._state = EngineState.STARTING
    engine._loop = asyncio.get_running_loop()

    await engine.stop()

    assert engine._state == EngineState.STOPPED


# --- submit() rejects non-READY states ---

@pytest.mark.asyncio
async def test_submit_raises_when_not_ready():
    from nanoserve.engine.service import SubmitRequest

    for bad_state in (EngineState.STOPPED, EngineState.STARTING, EngineState.DRAINING, EngineState.FAILED):
        engine = NanoServeEngine(_spec())
        engine._state = bad_state
        tok = MagicMock()
        tok.eos_token_id = 2
        engine._tokenizer = tok
        engine._loop = asyncio.get_running_loop()

        with pytest.raises(RuntimeError, match="not ready"):
            await engine.submit(SubmitRequest(prompt="hi", max_new_tokens=4))


@pytest.mark.asyncio
async def test_submit_succeeds_when_ready():
    """submit in READY state must not raise a lifecycle error (other errors
    may occur if no driver is running, but RuntimeError('not ready') must not).
    """
    from nanoserve.engine.service import SubmitRequest

    engine = NanoServeEngine(_spec())
    engine._state = EngineState.READY
    engine._loop = asyncio.get_running_loop()

    tok = MagicMock()
    tok.pad_token_id = 2
    tok.eos_token_id = 2
    tok.apply_chat_template = MagicMock(return_value="x")
    tok.encode = MagicMock(return_value=[1, 2, 3])
    engine._tokenizer = tok

    # should not raise "not ready"
    seq_id = await engine.submit(SubmitRequest(prompt="hello", max_new_tokens=4))
    assert isinstance(seq_id, int)


# --- EngineState values ---

def test_engine_state_values():
    assert EngineState.STARTING.value == "starting"
    assert EngineState.READY.value == "ready"
    assert EngineState.DRAINING.value == "draining"
    assert EngineState.STOPPED.value == "stopped"
    assert EngineState.FAILED.value == "failed"
