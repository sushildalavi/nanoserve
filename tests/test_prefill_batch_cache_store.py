"""verify that batched prefill populates the prefix cache.

previously _prefill_batch() never called prefix_cache.store(), so
sequences prefilled in batch mode never benefited from the cache on
subsequent identical requests.

these tests use a lightweight mock model — no GPU required.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

from nanoserve.config import tinyllama_nanoserve
from nanoserve.engine.engine import NanoServeEngine
from nanoserve.engine.sequence import SeqStatus, Sequence, next_seq_id


def _make_engine(cache_capacity: int = 16) -> NanoServeEngine:
    spec = tinyllama_nanoserve("continuous", max_batch_size=4, prefix_cache_capacity=cache_capacity)
    engine = NanoServeEngine(
        spec,
        batching_mode="continuous",
        max_batch_size=4,
        prefix_cache_capacity=cache_capacity,
    )
    return engine


def _make_seqs(prompt_ids_list: list[list[int]], max_new_tokens: int = 8) -> list[Sequence]:
    seqs = []
    for pids in prompt_ids_list:
        s = Sequence(
            id=next_seq_id(),
            prompt_ids=list(pids),
            max_new_tokens=max_new_tokens,
        )
        s.status = SeqStatus.PREFILLING
        seqs.append(s)
    return seqs


def _mock_model_output(batch_size: int, vocab_size: int = 32000):
    """return a fake model output with random-ish next-token logits and a
    DynamicCache stub that satisfies the split/stack interface.
    """
    import torch
    from transformers import DynamicCache

    logits = torch.zeros(batch_size, 1, vocab_size)
    # make token 7 highest for determinism
    logits[:, :, 7] = 10.0

    # build a real DynamicCache with 2 layers so split/stack work
    cache = DynamicCache()
    max_len = 8
    for layer in range(2):
        k = torch.zeros(batch_size, 2, max_len, 4)
        v = torch.zeros(batch_size, 2, max_len, 4)
        cache.update(k, v, layer)

    class _Out:
        def __init__(self):
            self.logits = logits
            self.past_key_values = cache

    return _Out()


def test_batched_prefill_populates_cache():
    """after _prefill_batch(), each sequence's prompt_ids must appear in
    the prefix cache.
    """
    import torch

    engine = _make_engine(cache_capacity=16)
    assert engine.prefix_cache is not None

    prompts = [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15, 16, 17]]
    seqs = _make_seqs(prompts)

    # stub out _streams so _emit_token doesn't crash
    for s in seqs:
        engine._streams[s.id] = asyncio.Queue()
    engine._loop = asyncio.new_event_loop()

    mock_out = _mock_model_output(batch_size=len(seqs))
    engine._tokenizer = MagicMock()
    engine._tokenizer.pad_token_id = 0
    engine._tokenizer.decode.return_value = "x"

    with patch.object(engine, "_model", return_value=mock_out):
        engine._model = MagicMock(return_value=mock_out)
        # _prefill_batch expects torch to be the torch module
        engine._prefill_batch(seqs, torch)

    # both sequences' prompts should now be in the prefix cache
    assert len(engine.prefix_cache) == len(seqs), (
        f"expected {len(seqs)} cache entries, got {len(engine.prefix_cache)}"
    )

    for s in seqs:
        result = engine.prefix_cache.lookup(s.prompt_ids)
        assert result is not None, (
            f"prompt_ids {s.prompt_ids} not found in prefix cache after batched prefill"
        )
    engine._loop.close()


def test_batched_prefill_cache_hit_on_subsequent_identical_prompt():
    """a sequence whose prompt was cached by batched prefill should get a
    cache hit when submitted again with the same prompt_ids.
    """
    import torch

    engine = _make_engine(cache_capacity=16)
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
    seqs = _make_seqs(prompts)

    for s in seqs:
        engine._streams[s.id] = asyncio.Queue()
    engine._loop = asyncio.new_event_loop()
    engine._tokenizer = MagicMock()
    engine._tokenizer.pad_token_id = 0
    engine._tokenizer.decode.return_value = "y"

    mock_out = _mock_model_output(batch_size=1)
    engine._model = MagicMock(return_value=mock_out)

    engine._prefill_batch(seqs, torch)

    # cache should now contain the prefilled prompt
    hit = engine.prefix_cache.lookup(prompts[0])
    assert hit is not None, "prefix cache should have an entry after batched prefill"
    entry, lcp = hit
    # lcp should cover most or all of the prompt
    assert lcp >= engine.prefix_cache.MIN_LCP_FOR_HIT
    engine._loop.close()


def test_serial_prefill_still_populates_cache():
    """the serial _prefill() path was already correct — verify it still works
    after the batch-prefill fix so we don't regress it.
    """
    import torch
    from transformers import DynamicCache

    engine = _make_engine(cache_capacity=16)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    s = _make_seqs([prompt])[0]

    engine._streams[s.id] = asyncio.Queue()
    engine._loop = asyncio.new_event_loop()
    engine._tokenizer = MagicMock()
    engine._tokenizer.pad_token_id = 0
    engine._tokenizer.decode.return_value = "z"

    cache = DynamicCache()
    for layer in range(2):
        k = torch.zeros(1, 2, len(prompt), 4)
        v = torch.zeros(1, 2, len(prompt), 4)
        cache.update(k, v, layer)

    import torch as _torch
    logits = _torch.zeros(1, 1, 32000)
    logits[0, 0, 5] = 10.0

    class _Out:
        def __init__(self):
            self.past_key_values = cache
            self.logits = logits

    engine._model = MagicMock(return_value=_Out())

    engine._prefill(s, torch)

    hit = engine.prefix_cache.lookup(prompt)
    assert hit is not None, "serial _prefill should still populate the prefix cache"
    engine._loop.close()


def test_cache_capacity_zero_disables_store():
    """with prefix_cache_capacity=0, no cache is created and batched
    prefill must not fail trying to call store().
    """
    import torch

    spec = tinyllama_nanoserve("continuous", max_batch_size=4, prefix_cache_capacity=0)
    engine = NanoServeEngine(
        spec,
        batching_mode="continuous",
        max_batch_size=4,
        prefix_cache_capacity=0,
    )
    assert engine.prefix_cache is None

    prompts = [[1, 2, 3, 4, 5, 6, 7, 8]]
    seqs = _make_seqs(prompts)
    for s in seqs:
        engine._streams[s.id] = asyncio.Queue()
    engine._loop = asyncio.new_event_loop()
    engine._tokenizer = MagicMock()
    engine._tokenizer.pad_token_id = 0
    engine._tokenizer.decode.return_value = "w"

    mock_out = _mock_model_output(batch_size=1)
    engine._model = MagicMock(return_value=mock_out)

    # must not raise
    engine._prefill_batch(seqs, torch)
    engine._loop.close()
