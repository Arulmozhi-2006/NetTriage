
import sys
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import d13_inference_pipeline as pipeline


@pytest.fixture(scope="module")
def project_data():
    training = pipeline.load_data()
    parameters, _ = pipeline.load_model()

    windows = pd.read_csv(ROOT / "Output" / "d8_windows.csv")
    splits = pd.read_csv(ROOT / "Output" / "d9_split_ids.csv")

    dev = windows.merge(
        splits[
            ["evidence_id", "run_id", "window_id", "split", "queue_label"]
        ],
        on=["evidence_id", "run_id", "window_id"],
        how="inner",
        validate="one_to_one",
    )

    dev = dev[dev["split"] == "development"].copy()
    dev = dev[dev["request_rate"].notna()].copy()

    assert len(dev) == 24

    return training, parameters, dev


@pytest.fixture(scope="module")
def baseline_pipeline():
    backup_path = (
        ROOT / "src" / "d13_inference_pipeline_day18_backup.py"
    )

    spec = importlib.util.spec_from_file_location(
        "baseline_pipeline", backup_path
    )

    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    return baseline


def test_missing_request_rate_requires_review(
    project_data, baseline_pipeline
):
    _, _, dev = project_data

    for _, row in dev.iterrows():
        record = row.to_dict()
        record["request_rate"] = float("nan")

        baseline_result = baseline_pipeline.validate_input(record)
        current_result = pipeline.validate_input(record)

        # Both versions must reject incomplete input.
        assert baseline_result is not None
        assert current_result is not None

        assert baseline_result["status"] == "missing_required_input"
        assert current_result["status"] == "invalid_required_input"

        assert baseline_result["review_queue"] == "Needs Review"
        assert current_result["review_queue"] == "Needs Review"

        assert "request_rate" in baseline_result["missing_fields"]
        assert "request_rate" in current_result["invalid_fields"]
        assert "request_rate" not in current_result["missing_fields"]
        assert current_result["confidence"] is None


def test_missing_request_rate_has_audit_prediction(project_data):
    _, parameters, dev = project_data

    for _, row in dev.iterrows():
        record = row.to_dict()
        record["request_rate"] = float("nan")

        result = pipeline.diagnostic_prediction(
            record, parameters
        )

        assert result["diagnostic_prediction"] in parameters["classes"]
        assert 0 <= result["diagnostic_confidence"] <= 1


def test_complete_predictions_match_frozen_baseline(
    project_data, baseline_pipeline
):
    training, parameters, dev = project_data

    checked = 0

    for _, row in dev.iterrows():
        record = row.to_dict()

        if pipeline.validate_input(record) is not None:
            continue

        original = baseline_pipeline.infer_record(
            record, training, parameters
        )

        current = pipeline.infer_record(
            record, training, parameters
        )

        assert original["review_queue"] == current["review_queue"]
        assert original["confidence"] == current["confidence"]
        assert record["queue_label"] == row["queue_label"]

        checked += 1

    assert checked == 18
