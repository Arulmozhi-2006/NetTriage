"""Tests for src/build_windows.py (Day 8, Project 04: Network Operations Alert Triage)."""
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

from src import d8_build_windows as bw

EVENTS = ROOT / "Output" / "d7_events.csv"

needs_events = pytest.mark.skipif(
    not EVENTS.is_file(),
    reason="Output/d7_events.csv not found"
)


def row(run, window, start, requests, failures, line):
    return {
        "run_id": run,
        "window_id": window,
        "output_window_id": window,
        "timestamp": start,
        "requests": requests,
        "failures": failures,
        "duration_s": 300,
        "source_line": line,
    }


def test_known_fixture():
    f = bw.window_features(500, 100, 300)
    assert math.isclose(f["request_rate"], 1.67, abs_tol=0.01)
    assert math.isclose(f["failure_fraction"], 0.20, abs_tol=1e-9)


def test_zero_denominators_are_undefined_not_zero():
    assert bw.window_features(10, 2, 0)["request_rate"] is None          # no elapsed time
    assert bw.window_features(0, 0, 300)["failure_fraction"] is None     # no requests
    assert bw.window_features(0, 0, 300)["request_rate"] == 0.0


def test_prior_change_never_crosses_runs():
    rows = [row("R1", "W001", "2026-12-01T10:00:00", 300, 3, 2),
            row("R1", "W002", "2026-12-01T10:05:00", 600, 3, 3),
            row("R2", "W001", "2026-12-02T10:00:00", 900, 9, 4)]
    win = bw.build_windows(rows).set_index("evidence_id")
    assert math.isclose(win.loc["R1:W002", "request_rate_change"], 1.0)
    assert pd.isna(win.loc["R1:W001", "request_rate_change"])
    assert pd.isna(win.loc["R2:W001", "request_rate_change"])            # first window of its own run


@needs_events
def test_every_window_traces_back_to_its_raw_line():
    win = bw.build_windows(bw.read_events(EVENTS))
    for eid, line in zip(win["evidence_id"], win["source_line"]):
        status, _, diag, _ = bw.check_trace(eid, int(line), win, EVENTS)
        assert status == "PASS", diag


@needs_events
def test_shifted_pointer_is_caught_with_a_clear_message():
    win = bw.build_windows(bw.read_events(EVENTS))
    line = int(win.set_index("evidence_id").loc["RUN011:W002", "source_line"])
    status, caught_by, diag, _ = bw.check_trace("RUN011:W002", line + 1, win, EVENTS)
    assert status == "FAIL" and caught_by == "locator_check"
    assert "expected RUN011:W002" in diag


@needs_events
def test_rebuild_is_identical():
    assert bw.rerun_check(EVENTS)["all_identical"]
