"""tests for the corrected TPOT methodology.

the first generated token is the prefill output — it belongs to TTFT.
TPOT (time-per-output-token) measures the decode-step interval between
subsequent tokens. a one-token completion has no decode interval, so
tpot_ms must be None rather than a finite (incorrect) value.
"""
import pytest

from nanoserve.bench.metrics import AggregateMetrics, RequestRecord, aggregate


def _rec(idx: int, arrival: float, start: float, ft: float, end: float, out_t: int, ok: bool = True):
    return RequestRecord(
        idx=idx,
        arrival_ts=arrival,
        start_ts=start,
        first_token_ts=ft,
        end_ts=end,
        input_tokens=10,
        output_tokens=out_t,
        ok=ok,
    )


# --- tpot_ms property ---

def test_tpot_ms_one_token_is_none():
    """a one-token completion has no decode interval."""
    r = _rec(0, 0.0, 0.0, 0.1, 0.1, out_t=1)
    assert r.tpot_ms is None


def test_tpot_ms_zero_tokens_is_none():
    """zero output tokens (e.g. failed request) also has no interval."""
    r = _rec(0, 0.0, 0.0, 0.0, 0.0, out_t=0, ok=False)
    assert r.tpot_ms is None


def test_tpot_ms_two_tokens():
    """two tokens → one decode interval = decode_ms / 1."""
    # first_token_ts=0.1, end_ts=0.3 → decode_ms = 200ms, n_intervals = 1
    r = _rec(0, 0.0, 0.0, 0.1, 0.3, out_t=2)
    assert r.tpot_ms == pytest.approx(200.0)


def test_tpot_ms_multi_token():
    """multi-token: decode_ms / (output_tokens - 1)."""
    # first_token_ts=0.1, end_ts=0.9 → decode_ms = 800ms, output_tokens=5,
    # n_intervals = 4 → tpot = 200ms
    r = _rec(0, 0.0, 0.0, 0.1, 0.9, out_t=5)
    assert r.tpot_ms == pytest.approx(200.0)


def test_tpot_ms_nine_tokens_matches_original_formula():
    """regression: the old formula (max(n-1,1)) agreed for n>1. verify
    the new formula produces the same result for n=9.
    """
    # decode_ms = 800ms, n_intervals = 8 → 100ms  (same as old formula)
    r = _rec(0, 0.0, 0.1, 0.3, 1.1, out_t=9)
    assert r.tpot_ms == pytest.approx(100.0)


# --- aggregate filtering ---

def test_aggregate_excludes_single_token_from_tpot():
    """tpot percentiles should ignore 1-token completions."""
    multi = [_rec(i, 0.0, 0.0, 0.1, 0.5, out_t=5) for i in range(5)]
    single = [_rec(i + 5, 0.0, 0.0, 0.1, 0.1, out_t=1) for i in range(3)]
    agg = aggregate(multi + single, wall_s=1.0)

    # tpot should be non-None because multi-token completions exist
    assert agg.tpot_p50 is not None
    assert agg.tpot_p95 is not None
    # verify the value uses the multi-token completions only
    # decode_ms=400ms, output_tokens=5 → tpot=100ms for each multi record
    assert agg.tpot_p50 == pytest.approx(100.0)


def test_aggregate_all_single_token_tpot_is_none():
    """when every successful completion is 1 token, TPOT is not applicable."""
    recs = [_rec(i, 0.0, 0.0, 0.1, 0.1, out_t=1) for i in range(5)]
    agg = aggregate(recs, wall_s=1.0)
    assert agg.tpot_p50 is None
    assert agg.tpot_p95 is None


def test_aggregate_mixed_filters_failed_from_tpot():
    """failed records (ok=False) are excluded from tpot, same as all percentiles."""
    good = [_rec(i, 0.0, 0.0, 0.1, 0.5, out_t=5) for i in range(5)]
    bad = _rec(99, 0.0, 0.0, 0.0, 0.0, out_t=0, ok=False)
    agg = aggregate(good + [bad], wall_s=1.0)
    # bad record excluded; good records have tpot = 100ms each
    assert agg.tpot_p50 == pytest.approx(100.0)
    assert agg.n == 6
    assert agg.n_ok == 5


def test_aggregate_tpot_p50_type():
    """tpot_p50/p95 are float when data exists, None otherwise."""
    recs = [_rec(i, 0.0, 0.0, 0.1, 0.5, out_t=5) for i in range(3)]
    agg = aggregate(recs, wall_s=1.0)
    assert isinstance(agg.tpot_p50, float)
    assert isinstance(agg.tpot_p95, float)
