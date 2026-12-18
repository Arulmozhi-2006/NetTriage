
"""Day 8 builder - Network Operations Alert Triage.

Reads the Day 7 events.csv and generates reproducible Day 8 outputs.

Run:
python build_windows.py <events.csv> <output_dir> <private_dir>
"""

import csv
import hashlib
import json
import math
import re
import sys
import tempfile

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


TRANSFORM_VERSION = "d8-v2"
TS_FORMAT = "%Y-%m-%dT%H:%M:%S"
TOL = 1e-6

REQUIRED_COLUMNS = {
    "run_id", "window_id", "timestamp", "requests",
    "failures", "duration_s", "queue_label", "seed"
}


# ---------------------------------------------------------------- features

def safe_div(num, den):
    """Return None when denominator is zero."""
    return None if den == 0 else num / den


def window_features(requests, failures, elapsed_s):
    return {
        "request_rate": safe_div(requests, elapsed_s),
        "failure_fraction": safe_div(failures, requests),
    }


def fixture_tests():
    """Test known calculations and zero-denominator cases."""

    f = window_features(500, 100, 300)

    assert math.isclose(f["request_rate"], 500 / 300, abs_tol=TOL)
    assert math.isclose(f["failure_fraction"], 0.20, abs_tol=TOL)

    assert window_features(0, 0, 300) == {
        "request_rate": 0.0,
        "failure_fraction": None
    }

    assert window_features(10, 2, 0) == {
        "request_rate": None,
        "failure_fraction": 0.2
    }

    return True


# ---------------------------------------------------------------- helpers

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_window_id(run_id, source_window_id):
    """
    Convert RUN001_W01 into W001.
    The run ID and source window suffix are validated.
    """

    prefix = f"{run_id}_W"

    if not source_window_id.startswith(prefix):
        raise ValueError(
            f"Unexpected window ID {source_window_id} for {run_id}"
        )

    suffix = source_window_id[len(prefix):]

    if not suffix.isdigit():
        raise ValueError(f"Invalid window suffix: {source_window_id}")

    return f"W{int(suffix):03d}"


def read_events(path):
    """Read Day 7 events.csv and retain physical source line numbers."""

    rows = []

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError("events.csv has no header")

        missing = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing:
            raise ValueError(f"Missing source columns: {sorted(missing)}")

        for row in reader:
            row["source_line"] = reader.line_num

            for key in ("requests", "failures", "duration_s", "seed"):
                row[key] = int(row[key])

            if row["requests"] < 0 or row["failures"] < 0:
                raise ValueError(
                    f"Negative counts at source line {row['source_line']}"
                )

            if row["failures"] > row["requests"]:
                raise ValueError(
                    f"Failures exceed requests at line {row['source_line']}"
                )

            if row["duration_s"] < 0:
                raise ValueError(
                    f"Negative duration at line {row['source_line']}"
                )

            datetime.strptime(row["timestamp"], TS_FORMAT)

            row["output_window_id"] = normalize_window_id(
                row["run_id"], row["window_id"]
            )

            rows.append(row)

    if not rows:
        raise ValueError("No event records found")

    # Day 7 dataset integrity checks.
    if len(rows) != 120:
        raise ValueError(f"Expected 120 records, found {len(rows)}")

    run_ids = {r["run_id"] for r in rows}

    if len(run_ids) != 30:
        raise ValueError(f"Expected 30 runs, found {len(run_ids)}")

    counts = pd.Series([r["run_id"] for r in rows]).value_counts()

    if not (counts == 4).all():
        raise ValueError("Every run must contain exactly four windows")

    ids = [(r["run_id"], r["window_id"]) for r in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate run/window IDs found")

    return rows


def raw_line(path, line_no):
    """Retrieve a source CSV record using its physical line number."""

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)

        for current_line, values in enumerate(reader, start=1):
            if current_line == line_no:
                if current_line == 1:
                    raise ValueError("Line 1 is the CSV header")

                if current_line == 2:
                    # Header was read separately below.
                    pass

                break
        else:
            raise ValueError(f"Source line {line_no} not found")

    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for current_line, row in enumerate(reader, start=2):
            if current_line == line_no:
                return row

    raise ValueError(f"Source record not found at line {line_no}")


# ---------------------------------------------------------------- transform

def build_windows(rows):

    out = []

    for r in rows:

        feats = window_features(
            r["requests"],
            r["failures"],
            r["duration_s"]
        )

        start = datetime.strptime(r["timestamp"], TS_FORMAT)
        end = start + timedelta(seconds=r["duration_s"])

        output_window_id = r["output_window_id"]

        out.append({
            "evidence_id": f'{r["run_id"]}:{output_window_id}',
            "run_id": r["run_id"],
            "window_id": output_window_id,
            "window_start": start.strftime(TS_FORMAT),
            "window_end": end.strftime(TS_FORMAT),
            "requests": r["requests"],
            "failures": r["failures"],
            "duration_s": r["duration_s"],
            "request_rate": feats["request_rate"],
            "failure_fraction": feats["failure_fraction"],
            "source_line": r["source_line"],
        })

    df = pd.DataFrame(out)

    df = df.sort_values(
        ["run_id", "window_start"]
    ).reset_index(drop=True)

    for col in ("request_rate", "failure_fraction"):
        df[col] = pd.to_numeric(df[col])

    # Changes are calculated only within the same run.
    by_run = df.groupby("run_id", sort=False)

    df["request_rate_change"] = by_run["request_rate"].diff()
    df["failure_fraction_change"] = by_run["failure_fraction"].diff()

    return df


WINDOW_COLS = [
    "evidence_id",
    "run_id",
    "window_id",
    "window_start",
    "window_end",
    "requests",
    "failures",
    "duration_s",
    "request_rate",
    "failure_fraction",
    "request_rate_change",
    "failure_fraction_change",
]


def write_csv(df, path, cols):
    df[cols].to_csv(
        path,
        index=False,
        float_format="%.6f",
        lineterminator="\n"
    )


# ---------------------------------------------------------------- dictionary

EXCLUDED = (
    "queue_label; seed; "
    "any value computed over later windows of the run"
)

FEATURE_DICTIONARY = [

    (
        "request_rate", "float", "requests per second", "yes",
        "requests / duration_s for one window",
        "Blank when duration_s = 0. Zero requests with positive duration gives 0.",
        EXCLUDED
    ),

    (
        "failure_fraction", "float", "fraction (0-1)", "yes",
        "failures / requests for one window",
        "Blank when requests = 0.",
        EXCLUDED
    ),

    (
        "request_rate_change", "float", "requests per second", "yes",
        "Current request rate minus previous window rate in the same run.",
        "Blank for first window or when either rate is undefined.",
        EXCLUDED
    ),

    (
        "failure_fraction_change", "float", "fraction (0-1)", "yes",
        "Current failure fraction minus previous window fraction in the same run.",
        "Blank for first window or when either fraction is undefined.",
        EXCLUDED
    ),
]


RUNBOOK = [

    ("RB01", "routine", "Normal queue baseline",
 "request_rate;failure_fraction",
 "Incoming workload and request traffic remain within their normal baseline range. Requests are succeeding, the failure fraction stays near zero, and there are no unusual errors or abnormal traffic changes. No incident action is required; continue monitoring."),

    ("RB02", "routine", "Small natural fluctuation",
     "request_rate_change",
     "Minor request-rate changes of a few tenths of a request per second between consecutive windows are normal. This is not a sudden traffic surge; do not page anyone."),

    ("RB03", "routine", "Isolated low-level failures",
     "failure_fraction",
     "A small number of failures in a single window, with a failure fraction below about 2% and no increase in the following window, is considered isolated. Record it and continue monitoring without escalation."),

    ("RB04", "routine", "Quiet-period dip",
     "request_rate_change",
     "A slightly lower rate than the previous window with unchanged failures is usually time-of-day variation."),

    ("RB05", "routine", "Scheduled housekeeping",
     "failure_fraction",
     "A brief minor failure uptick during a maintenance slot is expected. Confirm against the maintenance schedule."),

    ("RB06", "routine", "Baseline review",
     "request_rate",
     "Compare each queue's request rate with its baseline during the weekly review. No incident needed."),

    ("RB07", "routine", "Counter sanity check",
     "requests;failures",
     "Before routing, confirm counts are non-negative and failures never exceed requests."),

    ("RB08", "routine", "Routine closure note",
     "requests;failures",
     "Record the route as routine traffic together with the window counts that support it."),

    ("RB09", "demand_spike", "Sudden increase in request rate",
     "request_rate",
     "A request rate approximately 1.5 times or more above its normal baseline, with a low failure fraction, indicates a demand spike rather than a service fault."),


    ("RB10", "demand_spike", "Check capacity headroom during a spike",
     "request_rate",
     "When incoming requests or messages increase above the normal baseline, inspect worker-pool utilization, available processing capacity, and queue backlog. Check whether workers can keep up with incoming work before deciding to scale out."),


    ("RB11", "demand_spike", "Scale out after sustained demand",
 "request_rate",
 "If incoming requests or messages continue to exceed processing capacity and the queue backlog keeps growing across two consecutive monitoring windows, add consumers to the affected queue to handle sustained demand."),


    ("RB12", "demand_spike", "Identify the traffic source",
     "request_rate",
     "Look for a scheduled promotion or bulk job that explains the extra traffic."),

    ("RB13", "demand_spike", "Throttle low-priority clients",
     "request_rate",
     "If latency starts to grow, temporarily rate-limit low-priority callers."),


    ("RB14", "demand_spike", "High demand with low failure rate",
     "request_rate;failure_fraction",
     "High request traffic combined with a low failure fraction indicates increased demand rather than a service failure. Investigate capacity requirements instead of rolling back releases."),



    ("RB15", "demand_spike", "Record sudden spike onset",
     "request_rate_change",
     "A large positive change in request rate compared with the previous window indicates the onset of a traffic spike. Record the monitoring-window time when the increase first appears."),


    ("RB16", "demand_spike", "Spike close-out",
     "request_rate",
     "When the rate returns near baseline for two windows, scale back and record the peak rate."),


    ("RB17", "repeated_failure", "Single-window elevated failure fraction",
     "failure_fraction",
     "A failure fraction above about 10% in a single monitoring window requires investigation, even before failures persist across multiple windows."),



    ("RB18", "repeated_failure", "Persistent failures across consecutive windows",
     "failure_fraction",
     "When the failure fraction remains high across two or more consecutive monitoring windows, treat it as a persistent service failure requiring investigation. Confirm that the elevated failure fraction is sustained rather than an isolated spike."),


    ("RB19", "repeated_failure", "Check recent changes",
     "failure_fraction_change",
     "Compare the onset window with the latest release or configuration change."),

    ("RB20", "repeated_failure", "Inspect dependencies",
     "failure_fraction",
     "Verify connectivity and health of the downstream services and database the queue depends on."),

    ("RB21", "repeated_failure", "Group error samples",
     "failures",
     "Group the failed requests by error code to find a shared cause."),

    ("RB22", "repeated_failure", "Restart or roll back",
     "failure_fraction",
     "If one faulty component is isolated, restart it or roll back its last change."),

    ("RB23", "repeated_failure", "Escalate after three windows",
     "failure_fraction",
     "Failures lasting past three windows go to the on-call owner of the queue."),

    ("RB24", "repeated_failure", "Repeated-failure close-out",
     "failure_fraction",
     "Once the failure fraction is near zero for two windows, close the incident and write a summary."),
]


def write_feature_dictionary(path):

    cols = [
        "feature", "type", "unit", "available_at_decision",
        "definition", "missing_rule", "excluded_fields"
    ]

    pd.DataFrame(
        FEATURE_DICTIONARY,
        columns=cols
    ).to_csv(path, index=False, lineterminator="\n")


def write_runbook(path):

    cols = [
        "runbook_id", "route", "title",
        "signal_features", "guidance"
    ]

    df = pd.DataFrame(RUNBOOK, columns=cols)

    assert len(df) == 24
    assert df["runbook_id"].is_unique

    df.to_csv(path, index=False, lineterminator="\n")


# ---------------------------------------------------------------- evidence map

def write_evidence_map(df, events_path, path):

    name = Path(events_path).name

    version = (
        f"{TRANSFORM_VERSION}+{name}@"
        f"{sha256_file(events_path)[:12]}"
    )

    ev = pd.DataFrame({

        "evidence_id": df["evidence_id"],

        "source_id": name,

        "raw_locator": [
            f"{name}:line={n}"
            for n in df["source_line"]
        ],

        "span_region_or_window":
            df["window_start"] + "/" + df["window_end"],

        "snapshot_version": version,
    })

    ev.to_csv(path, index=False, lineterminator="\n")


# ---------------------------------------------------------------- tracing

TRACE_PICKS = [
    "RUN001:W001",
    "RUN011:W002",
    "RUN021:W003",
    "RUN015:W004",
    "RUN030:W004",
]

BROKEN_PICK = "RUN011:W002"


def values_match(expected, actual):

    expected_missing = expected is None or pd.isna(expected)
    actual_missing = actual is None or pd.isna(actual)

    if expected_missing or actual_missing:
        return expected_missing and actual_missing

    return math.isclose(
        float(expected),
        float(actual),
        abs_tol=TOL
    )


def check_trace(evidence_id, line_no, win, events_path):
    """
    Follow the source pointer and verify:
    - evidence ID
    - current-window features
    - window end
    - both previous-window changes
    """

    raw = raw_line(events_path, line_no)

    normalized_id = normalize_window_id(
        raw["run_id"],
        raw["window_id"]
    )

    found = f'{raw["run_id"]}:{normalized_id}'

    if found != evidence_id:
        return (
            "FAIL",
            "locator_check",
            f"line {line_no} holds {found}, expected {evidence_id}",
            found
        )

    w = win.loc[
        win["evidence_id"] == evidence_id
    ].iloc[0]

    req = int(raw["requests"])
    fail = int(raw["failures"])
    dur = int(raw["duration_s"])

    features = window_features(req, fail, dur)

    for name in ("request_rate", "failure_fraction"):

        if not values_match(features[name], w[name]):

            return (
                "FAIL",
                "feature_recompute",
                f"{name} does not match the source calculation",
                found
            )

    start = datetime.strptime(raw["timestamp"], TS_FORMAT)
    end = datetime.strptime(w["window_end"], TS_FORMAT)

    if end - start != timedelta(seconds=dur):

        return (
            "FAIL",
            "cutoff_check",
            "window_end is not window_start + duration_s",
            found
        )

    current_window_number = int(normalized_id[1:])

    if current_window_number == 1:

        if (
            not pd.isna(w["request_rate_change"])
            or not pd.isna(w["failure_fraction_change"])
        ):

            return (
                "FAIL",
                "prior_window_check",
                "First window must have blank change features",
                found
            )

    else:

        prev = raw_line(events_path, line_no - 1)

        if prev["run_id"] != raw["run_id"]:

            return (
                "FAIL",
                "prior_window_check",
                "Previous source line belongs to another run",
                found
            )

        prev_number = int(
            normalize_window_id(
                prev["run_id"], prev["window_id"]
            )[1:]
        )

        if prev_number != current_window_number - 1:

            return (
                "FAIL",
                "prior_window_check",
                "Previous source window is not consecutive",
                found
            )

        prev_features = window_features(
            int(prev["requests"]),
            int(prev["failures"]),
            int(prev["duration_s"])
        )

        expected_rate_change = (
            features["request_rate"] - prev_features["request_rate"]
            if features["request_rate"] is not None
            and prev_features["request_rate"] is not None
            else None
        )

        expected_failure_change = (
            features["failure_fraction"] - prev_features["failure_fraction"]
            if features["failure_fraction"] is not None
            and prev_features["failure_fraction"] is not None
            else None
        )

        if not values_match(
            expected_rate_change,
            w["request_rate_change"]
        ):

            return (
                "FAIL",
                "prior_window_check",
                "request_rate_change does not match previous window",
                found
            )

        if not values_match(
            expected_failure_change,
            w["failure_fraction_change"]
        ):

            return (
                "FAIL",
                "prior_window_check",
                "failure_fraction_change does not match previous window",
                found
            )

    return (
        "PASS",
        "",
        "Locator, features, window end and both changes verified",
        found
    )


def describe(evidence_id, rate, failure_fraction):

    rate_text = (
        "undefined" if pd.isna(rate) else f"{rate:.6f}"
    )

    fraction_text = (
        "undefined"
        if pd.isna(failure_fraction)
        else f"{failure_fraction:.6f}"
    )

    return (
        f"{evidence_id} | rate={rate_text} "
        f"| failure_fraction={fraction_text}"
    )


def write_trace_checks(win, events_path, path):

    name = Path(events_path).name

    lines = win.set_index("evidence_id")["source_line"]
    stored = win.set_index("evidence_id")

    rows = []

    def add(check_id, eid, line_no, label):

        status, caught, diagnostic, found = check_trace(
            eid, line_no, win, events_path
        )

        raw = raw_line(events_path, line_no)

        features = window_features(
            int(raw["requests"]),
            int(raw["failures"]),
            int(raw["duration_s"])
        )

        expected = describe(
            eid,
            stored.loc[eid, "request_rate"],
            stored.loc[eid, "failure_fraction"]
        )

        observed = describe(
            found,
            features["request_rate"],
            features["failure_fraction"]
        )

        note = (
            f"{label}; pointer {name}:line={line_no}; "
            + (
                f"caught by {caught}: {diagnostic}"
                if status == "FAIL"
                else diagnostic
            )
        )

        rows.append([
            check_id, eid, expected, observed,
            status, note
        ])

        return status

    # Five valid traces.
    for i, eid in enumerate(TRACE_PICKS, start=1):

        status = add(
            f"T{i}",
            eid,
            int(lines[eid]),
            "valid trace"
        )

        assert status == "PASS", eid

    # Deliberately shift the pointer by one line.
    status = add(
        "T6",
        BROKEN_PICK,
        int(lines[BROKEN_PICK]) + 1,
        "deliberate failure: pointer shifted by +1 line"
    )

    assert status == "FAIL"

    cols = [
        "check_id", "evidence_id", "expected",
        "observed", "status", "diagnostic"
    ]

    pd.DataFrame(
        rows,
        columns=cols
    ).to_csv(path, index=False, lineterminator="\n")


# ---------------------------------------------------------------- build

def build_all(events_path, output_dir, private_dir):

    fixture_tests()

    events_path = Path(events_path)
    output_dir = Path(output_dir)
    private_dir = Path(private_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    rows = read_events(events_path)

    win = build_windows(rows)

    # Check generated evidence IDs.
    assert len(win) == 120
    assert win["evidence_id"].is_unique
    assert win.groupby("run_id").size().eq(4).all()

    # First window in every run must have blank changes.
    first_windows = win.groupby("run_id", sort=False).head(1)

    assert first_windows["request_rate_change"].isna().all()
    assert first_windows["failure_fraction_change"].isna().all()

    # Generate public Day 8 outputs.
    write_csv(
        win,
        output_dir / "windows.csv",
        WINDOW_COLS
    )

    write_feature_dictionary(
        output_dir / "feature_dictionary.csv"
    )

    write_runbook(
        output_dir / "runbook_cards.csv"
    )

    write_evidence_map(
        win,
        events_path,
        output_dir / "evidence_map.csv"
    )

    write_trace_checks(
        win,
        events_path,
        output_dir / "trace_checks.csv"
    )

   # Keep window-level labels and seeds separately from model features.
    labels = (
        pd.DataFrame(rows)[
            ["run_id", "window_id", "queue_label", "seed"]
        ]
        .sort_values(["run_id", "window_id"])
        .reset_index(drop=True)
    )

    labels.to_csv(
        private_dir / "run_labels.csv",
        index=False,
        lineterminator="\n"
    )

    names = (
        "windows.csv",
        "evidence_map.csv",
        "feature_dictionary.csv",
        "runbook_cards.csv",
        "trace_checks.csv"
    )

    snapshot = {

        "transform_version": TRANSFORM_VERSION,

        "day7_source": {
            "file": events_path.name,
            "sha256": sha256_file(events_path),
            "records": len(rows)
        },

        "outputs": {
            name: {
                "sha256": sha256_file(output_dir / name),
                "rows": int(
                    len(pd.read_csv(output_dir / name))
                )
            }
            for name in names
        },

        "builder_sha256": sha256_file(__file__),

        "runs": int(win["run_id"].nunique()),

        "audit_ids": TRACE_PICKS
    }

    (
        output_dir / "feature_snapshot.json"
    ).write_text(
        json.dumps(snapshot, indent=2, sort_keys=True),
        encoding="utf-8"
    )

    return {
        "windows": win,
        "snapshot": snapshot
    }


# ---------------------------------------------------------------- rerun

def rerun_check(events_path):

    with tempfile.TemporaryDirectory() as a, \
         tempfile.TemporaryDirectory() as b:

        build_all(
            events_path,
            Path(a) / "output",
            Path(a) / "private"
        )

        build_all(
            events_path,
            Path(b) / "output",
            Path(b) / "private"
        )

        names = [
            "windows.csv",
            "evidence_map.csv",
            "feature_dictionary.csv",
            "runbook_cards.csv",
            "trace_checks.csv",
            "feature_snapshot.json"
        ]

        same = {}

        for name in names:

            same[name] = (
                sha256_file(Path(a) / "output" / name)
                ==
                sha256_file(Path(b) / "output" / name)
            )

        same["private/run_labels.csv"] = (
            sha256_file(Path(a) / "private" / "run_labels.csv")
            ==
            sha256_file(Path(b) / "private" / "run_labels.csv")
        )

    return {
        "all_identical": all(same.values()),
        "per_file": same
    }


# ---------------------------------------------------------------- main

if __name__ == "__main__":

    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: python build_windows.py "
            "<events.csv> <output_dir> <private_dir>"
        )

    events_file, output_dir, private_dir = sys.argv[1:4]

    result = build_all(
        events_file,
        output_dir,
        private_dir
    )

    print("Fixture tests: PASS")
    print("Windows generated:", len(result["windows"]))
    print("Runs:", result["snapshot"]["runs"])

    print("\nQueue distribution:")

    print(
        pd.DataFrame(
            read_events(events_file)
        )["queue_label"].value_counts()
    )

    print("\nReproducibility check:")
    print(rerun_check(events_file))
