"""Checks on the released aggregates and the standard-library entry point."""
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_results.py"
RESULTS = runpy.run_path(str(SCRIPT))


def test_released_comparisons(tmp_path):
    # Run outside the repository and without site packages.
    report = subprocess.check_output([sys.executable, "-I", "-S", str(SCRIPT)], cwd=tmp_path, text=True)
    registered, subsequent = report.split("Subsequent analyses")
    assert "N2  Type weights vs local model (158 authorities)" in registered
    assert "N3  Shared vs local model, 1,000-3,999 homes (181 authorities)" in registered
    assert "51.6% vs 47.2%  difference +321" in registered
    assert "S1  Without own records vs local model (307 authorities)" in subsequent
    assert "52.6% vs 48.3%  difference +729 [+621, +824]" in subsequent
    assert "Listed E-G homes: 8,899 vs 8,170 of 16,920  difference +729 [+622, +824]" in subsequent
    assert "39,831 local vs 34,043 shared" in subsequent
    assert "52.6% vs 52.6%  difference +0 [-54, +45]" in subsequent
    assert "46.7% vs 48.3%  difference -264 [-374, -154]" in subsequent
    assert report.count("criterion met") == 6
    assert "96,398 donor-target pairs" in subsequent
    assert "Coverage was higher in 218, equal in 36 and lower in 53" in subsequent
    assert "MAE 82%, coverage 75%" in subsequent
    assert "MAE: 4,827 homes" in subsequent
    assert "listed later E-G homes: 7,043 homes" in subsequent
    assert "11.7% (17% more places)" in subsequent
    assert "review places reassigned: 30.3%" in subsequent


def test_matched_rows_require_one_record_per_authority():
    records = [{"authority": "A"}, {"authority": "A"}]
    with pytest.raises(ValueError, match="Incomplete or duplicated"):
        RESULTS["matched_rows"](records, {"A", "B"}, "example")


def test_error_uses_home_weights():
    records = [{"test_homes": "1", "mae": "2"}, {"test_homes": "3", "mae": "6"}]
    assert RESULTS["weighted_mae"](records, "mae") == 5


def test_break_even_uses_log_size_without_extrapolation():
    curve = [{"pool_homes": "100", "difference": "-1"}, {"pool_homes": "400", "difference": "1"}]
    assert RESULTS["break_even"](curve, "difference") == pytest.approx(200)
    curve[0]["difference"] = "0.5"
    with pytest.raises(ValueError, match="No crossing"):
        RESULTS["break_even"](curve, "difference")
