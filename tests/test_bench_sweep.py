"""tests for the `nanoserve bench sweep` CLI command."""
from typer.testing import CliRunner

from nanoserve.cli import app

runner = CliRunner()


def test_sweep_help_shows_presets():
    result = runner.invoke(app, ["bench", "sweep", "--help"])
    assert result.exit_code == 0
    assert "smoke" in result.output
    assert "standard" in result.output
    assert "full" in result.output


def test_sweep_unknown_preset_exits_nonzero():
    """an unrecognised preset must exit with a non-zero code and not crash."""
    # we patch run_baseline so no model is loaded
    from unittest.mock import patch
    with patch("nanoserve.bench.runner.run_baseline"):
        result = runner.invoke(app, ["bench", "sweep", "--preset", "nonexistent"])
    assert result.exit_code != 0


def test_sweep_smoke_calls_run_baseline_once():
    """smoke preset must invoke run_baseline exactly once."""
    from unittest.mock import MagicMock, patch

    mock_run = MagicMock(return_value={})
    with patch("nanoserve.cli.run_baseline", mock_run):
        result = runner.invoke(app, ["bench", "sweep", "--preset", "smoke"])

    assert result.exit_code == 0, result.output
    assert mock_run.call_count == 1


def test_sweep_standard_calls_run_baseline_multiple_times():
    """standard preset must invoke run_baseline more than once."""
    from unittest.mock import MagicMock, patch

    mock_run = MagicMock(return_value={})
    with patch("nanoserve.cli.run_baseline", mock_run):
        result = runner.invoke(app, ["bench", "sweep", "--preset", "standard"])

    assert result.exit_code == 0, result.output
    assert mock_run.call_count > 1


def test_sweep_full_calls_run_baseline_many_times():
    """full preset must invoke run_baseline more times than standard."""
    from unittest.mock import MagicMock, patch

    standard_count = 0
    full_count = 0

    mock_run = MagicMock(return_value={})
    with patch("nanoserve.cli.run_baseline", mock_run):
        runner.invoke(app, ["bench", "sweep", "--preset", "standard"])
        standard_count = mock_run.call_count

    mock_run.reset_mock()
    with patch("nanoserve.cli.run_baseline", mock_run):
        runner.invoke(app, ["bench", "sweep", "--preset", "full"])
        full_count = mock_run.call_count

    assert full_count > standard_count


def test_sweep_smoke_model_spec_is_serial():
    """smoke preset must use serial batching (fastest for a quick check)."""
    from unittest.mock import MagicMock, patch

    captured_calls = []

    def _capture(model_spec, workload_spec):
        captured_calls.append((model_spec, workload_spec))
        return {}

    with patch("nanoserve.cli.run_baseline", _capture):
        result = runner.invoke(app, ["bench", "sweep", "--preset", "smoke"])

    assert result.exit_code == 0
    assert len(captured_calls) == 1
    model_spec, workload_spec = captured_calls[0]
    assert model_spec.batching_mode == "serial"
    assert workload_spec.num_requests == 10


def test_sweep_respects_max_new_tokens_flag():
    """--max-new-tokens is forwarded to every WorkloadSpec in the sweep."""
    from unittest.mock import MagicMock, patch

    captured = []

    def _capture(model_spec, workload_spec):
        captured.append(workload_spec)
        return {}

    with patch("nanoserve.cli.run_baseline", _capture):
        runner.invoke(app, ["bench", "sweep", "--preset", "smoke", "--max-new-tokens", "16"])

    assert all(ws.max_new_tokens == 16 for ws in captured)
