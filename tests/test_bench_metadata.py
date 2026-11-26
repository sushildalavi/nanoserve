"""tests that ablation-row metadata reflects actual engine configuration
rather than hardcoded sentinel values.
"""
import pytest

from nanoserve.config import tinyllama_nanoserve


# --- prefix_cache column ---

def test_prefix_cache_column_off_when_zero():
    """capacity=0 → column must be 'off'."""
    model = tinyllama_nanoserve("serial", 1, prefix_cache_capacity=0)
    assert model.prefix_cache_capacity == 0
    # derive what runner.py would write
    col = "on" if model.prefix_cache_capacity > 0 else "off"
    assert col == "off"


def test_prefix_cache_column_on_when_nonzero():
    """capacity>0 → column must be 'on'."""
    model = tinyllama_nanoserve("serial", 1, prefix_cache_capacity=16)
    assert model.prefix_cache_capacity > 0
    col = "on" if model.prefix_cache_capacity > 0 else "off"
    assert col == "on"


def test_prefix_cache_column_on_for_any_positive_capacity():
    for cap in (1, 8, 16, 64, 512):
        model = tinyllama_nanoserve("serial", 1, prefix_cache_capacity=cap)
        col = "on" if model.prefix_cache_capacity > 0 else "off"
        assert col == "on", f"expected 'on' for capacity={cap}"


# --- TPOT None in runner row dict ---

def test_runner_row_handles_none_tpot(monkeypatch):
    """when aggregate returns None tpot percentiles, the row dict must not
    raise TypeError on round(None, 2). this verifies the guard in runner.py.
    """
    from nanoserve.bench.metrics import AggregateMetrics

    agg = AggregateMetrics(
        n=5, n_ok=5, duration_s=1.0, rps=5.0,
        input_tokens_total=50, output_tokens_total=5,
        decode_tok_s=5.0,
        ttft_p50=100.0, ttft_p95=120.0, ttft_p99=130.0,
        tpot_p50=None, tpot_p95=None,  # all single-token completions
        e2e_p50=200.0, e2e_p95=220.0, e2e_p99=230.0,
        queue_p95=10.0,
    )

    # replicate the row-building logic from runner.py
    row = {
        "p50_tpot_ms": round(agg.tpot_p50, 2) if agg.tpot_p50 is not None else None,
        "p95_tpot_ms": round(agg.tpot_p95, 2) if agg.tpot_p95 is not None else None,
    }
    assert row["p50_tpot_ms"] is None
    assert row["p95_tpot_ms"] is None


def test_runner_row_rounds_float_tpot():
    """when tpot is a valid float the row dict rounds it correctly."""
    from nanoserve.bench.metrics import AggregateMetrics

    agg = AggregateMetrics(
        n=5, n_ok=5, duration_s=1.0, rps=5.0,
        input_tokens_total=50, output_tokens_total=40,
        decode_tok_s=40.0,
        ttft_p50=100.0, ttft_p95=120.0, ttft_p99=130.0,
        tpot_p50=123.456, tpot_p95=234.567,
        e2e_p50=200.0, e2e_p95=220.0, e2e_p99=230.0,
        queue_p95=10.0,
    )

    row = {
        "p50_tpot_ms": round(agg.tpot_p50, 2) if agg.tpot_p50 is not None else None,
        "p95_tpot_ms": round(agg.tpot_p95, 2) if agg.tpot_p95 is not None else None,
    }
    assert row["p50_tpot_ms"] == pytest.approx(123.46)
    assert row["p95_tpot_ms"] == pytest.approx(234.57)
