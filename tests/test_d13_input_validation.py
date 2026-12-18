import json
import src.d13_inference_pipeline as pipeline
import pytest

from src.d13_inference_pipeline import (
    validate_input,
    safe_diagnostic_prediction,
)


@pytest.fixture
def valid_record():
    return {
        "evidence_id": "TEST:001",
        "run_id": "TEST",
        "window_id": "W001",
        "window_start": "2026-12-18T10:00:00",
        "window_end": "2026-12-18T10:05:00",
        "requests": 100,
        "failures": 5,
        "duration_s": 300,
        "request_rate": 100/300,
        "failure_fraction": 0.05,
        "request_rate_change": 0.01,
    }


def test_valid_input_is_accepted(valid_record):
    assert validate_input(valid_record) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("requests", 0),
        ("failures", -1),
        ("failures", 101),
        ("duration_s", 0),
    ],
)
def test_invalid_counts_are_routed_to_review(valid_record, field, value):
    valid_record[field] = value

    result = validate_input(valid_record)

    assert result is not None
    assert result["status"] == "invalid_required_input"
    assert result["review_queue"] == "Needs Review"
    assert result["confidence"] is None
    assert result["supporting_alert_ids"] == []
    assert field in result["invalid_fields"]


def test_missing_requests_are_routed_to_review(valid_record):
    valid_record["requests"] = None

    result = validate_input(valid_record)

    assert result is not None
    assert result["review_queue"] == "Needs Review"
    assert result["confidence"] is None
    assert "requests" in result["missing_fields"]

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("requests", -1),
        ("duration_s", -1),
        ("requests", True),
        ("failures", "invalid"),
        ("duration_s", float("nan")),
        ("request_rate", float("inf")),
    ],
)
def test_invalid_numeric_values_are_routed_to_review(
    valid_record, field, value
):
    valid_record[field] = value

    result = validate_input(valid_record)

    assert result is not None
    assert result["review_queue"] == "Needs Review"
    assert result["confidence"] is None
    assert result["supporting_alert_ids"] == []
    assert field in result["invalid_fields"]

@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("requests", 10.5),
        ("failures", 2.5),
        ("request_rate", -0.2),
        ("failure_fraction", -0.1),
        ("failure_fraction", 1.1),
        ("request_rate", 0.5),
        ("failure_fraction", 0.2),
    ],
)
def test_inconsistent_or_out_of_range_features_are_rejected(
    valid_record, field, value
):
    valid_record[field] = value

    result = validate_input(valid_record)

    assert result is not None
    assert result["review_queue"] == "Needs Review"
    assert result["confidence"] is None
    assert field in result["invalid_fields"]

@pytest.mark.parametrize(
    "field",
    ["request_rate", "failure_fraction", "request_rate_change"],
)
def test_invalid_model_feature_skips_diagnostic_prediction(
    valid_record, field
):
    valid_record[field] = "invalid"

    validation_result = validate_input(valid_record)

    assert validation_result is not None
    assert validation_result["status"] == "invalid_required_input"

    result = safe_diagnostic_prediction(
        valid_record,
        validation_result,
        parameters={},
    )

    assert result == {
        "diagnostic_prediction": None,
        "diagnostic_confidence": None,
    }

def test_main_does_not_crash_on_invalid_model_feature(
    tmp_path, monkeypatch
):
    example = {
        "evidence_id": "TEST_INVALID_001",
        "requests": 100,
        "failures": 10,
        "duration_s": 300,
        "request_rate": "invalid",
        "failure_fraction": 0.1,
        "request_rate_change": 0.0,
    }

    input_file = tmp_path / "invalid_example.jsonl"
    output_file = tmp_path / "invalid_result.jsonl"

    input_file.write_text(
        json.dumps(example) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(pipeline, "EXAMPLES_PATH", input_file)
    monkeypatch.setattr(pipeline, "OUTPUT_PATH", output_file)

    monkeypatch.setattr(
        pipeline,
        "load_data",
        lambda: None,
    )

    monkeypatch.setattr(
        pipeline,
        "load_model",
        lambda: (None, None),
    )

    pipeline.main()

    result = json.loads(
        output_file.read_text(encoding="utf-8").strip()
    )

    assert result["status"] == "invalid_required_input"
    assert result["review_queue"] == "Needs Review"
    assert result["confidence"] is None
    assert result["diagnostic_prediction"] is None
    assert result["diagnostic_confidence"] is None
    assert result["automatic_decision"] is False
    assert "request_rate" in result["invalid_fields"]
