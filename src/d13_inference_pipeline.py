from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


ROOT = Path(__file__).resolve().parents[1]

EXAMPLES_PATH = ROOT / "Data" / "d13_examples.jsonl"

WINDOWS_PATH = ROOT / "Output" / "d8_windows.csv"
SPLITS_PATH = ROOT / "Output" / "d9_split_ids.csv"

MODEL_PATH = ROOT / "Output" / "d11_model" / "queue_neural_model.npz"
SETTINGS_PATH = ROOT / "Output" / "d11_model" / "queue_neural_settings.json"

OUTPUT_PATH = ROOT / "Output" / "d13_inference_results.jsonl"

FEATURES = [
    "request_rate",
    "failure_fraction",
    "request_rate_change",
]

K = 5
SIMILARITY_WEIGHT = 0.20
NEURAL_WEIGHT = 0.80
EPSILON = 1e-12

REQUIRED_FIELDS = [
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
]






def validate_input(record):
    missing_fields = []
    invalid_fields = []

    numeric_fields = [
        "requests",
        "failures",
        "duration_s",
        "request_rate",
        "failure_fraction",
        "request_rate_change",
    ]

    for field in REQUIRED_FIELDS + ["request_rate_change"]:
        value = record.get(field)

        if value is None or (
            isinstance(value, str) and value.strip() == ""
        ):
            missing_fields.append(field)

    for field in numeric_fields:
        value = record.get(field)

        if field in missing_fields:
            continue

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(value)
        ):
            invalid_fields.append(field)

    if not any(
        field in missing_fields or field in invalid_fields
        for field in ["requests", "failures", "duration_s"]
    ):
        requests = record["requests"]
        failures = record["failures"]
        duration_s = record["duration_s"]

        if requests <= 0 or not float(requests).is_integer():
            invalid_fields.append("requests")

        if (
            failures < 0
            or failures > requests
            or not float(failures).is_integer()
        ):
            invalid_fields.append("failures")

        if duration_s <= 0:
            invalid_fields.append("duration_s")

    if "request_rate" not in missing_fields and "request_rate" not in invalid_fields:
        if record["request_rate"] < 0:
            invalid_fields.append("request_rate")

    if "failure_fraction" not in missing_fields and "failure_fraction" not in invalid_fields:
        if not 0 <= record["failure_fraction"] <= 1:
            invalid_fields.append("failure_fraction")

    # Verify derived features against their source counts.
    if not any(
        field in missing_fields or field in invalid_fields
        for field in ["requests", "failures", "duration_s",
                      "request_rate", "failure_fraction"]
    ):
        if not np.isclose(
            record["request_rate"],
            requests / duration_s,
            atol=1e-6,
            rtol=0,
        ):
            invalid_fields.append("request_rate")

        if not np.isclose(
            record["failure_fraction"],
            failures / requests,
            atol=1e-6,
            rtol=0,
        ):
            invalid_fields.append("failure_fraction")

    if missing_fields or invalid_fields:
        return {
            "evidence_id": record.get("evidence_id"),
            "status": (
                "invalid_required_input"
                if invalid_fields
                else "missing_required_input"
            ),
            "review_queue": "Needs Review",
            "confidence": None,
            "supporting_alert_ids": [],
            "missing_fields": missing_fields,
            "invalid_fields": invalid_fields,
            "review_reason": (
                "Required input is missing or contains invalid values."
            ),
        }

    return None


def softmax(values):
    values = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def load_data():
    windows = pd.read_csv(WINDOWS_PATH)
    splits = pd.read_csv(SPLITS_PATH)

    data = windows.merge(
        splits[["evidence_id", "split", "queue_label"]],
        on="evidence_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(windows):
        raise ValueError("Some window records did not match the split file.")

    training = data[data["split"] == "train"].reset_index(drop=True)

    if len(training) != 72:
        raise ValueError("Unexpected training record count.")

    return training


def load_model():
    with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
        settings = json.load(file)

    model = np.load(MODEL_PATH)

    parameters = {
        name: model[name].copy()
        for name in model.files
    }

    model.close()

    return parameters, settings



def prepare_features(record, mean, std):
    values = []

    for feature in FEATURES:
        value = record.get(feature)

        if (
            value is None
            or (isinstance(value, str) and value.strip() == "")
            or (
                isinstance(value, (int, float))
                and not np.isfinite(value)
            )
        ):
            raise ValueError(f"Missing or invalid model feature: {feature}")

        values.append(float(value))

    values = np.asarray([values], dtype=float)

    standardized = (
        (values - mean) / np.where(std == 0, 1, std)
    )

    return standardized

def neural_probabilities(X, parameters):
    hidden = np.maximum(
        0,
        X @ parameters["W1"] + parameters["b1"]
    )

    logits = hidden @ parameters["W2"] + parameters["b2"]

    return softmax(logits)


def similarity_signal(
    input_X,
    training_X,
    training_labels,
    training_ids,
    classes,
):
    distances = pairwise_distances(
        input_X,
        training_X,
        metric="euclidean",
    )[0]

    nearest_indices = np.argsort(distances)[:K]
    nearest_distances = distances[nearest_indices]

    similarities = 1.0 / (nearest_distances + EPSILON)
    similarities = similarities / similarities.sum()

    scores = np.zeros(len(classes), dtype=float)

    for index, similarity in zip(nearest_indices, similarities):
        class_index = np.where(
            classes == training_labels[index]
        )[0][0]

        scores[class_index] += similarity

    supporting_ids = [
        training_ids[index]
        for index in nearest_indices
    ]

    return scores, supporting_ids


def infer_record(record, training, parameters):
    classes = parameters["classes"]
    mean = parameters["feature_mean"]
    std = parameters["feature_std"]

    # Prepare the input record.
    input_X = prepare_features(record, mean, std)

    # Prepare training features using the same preprocessing.
    training_features = training[FEATURES].copy()
    training_features["request_rate_change"] = (
        training_features["request_rate_change"].fillna(0)
    )

    training_X = (
        training_features.to_numpy(dtype=float) - mean
    ) / np.where(std == 0, 1, std)

    # Generate neural network probabilities.
    neural_probs = neural_probabilities(input_X, parameters)[0]

    # Generate similarity scores using training alerts only.
    similarity_scores, supporting_ids = similarity_signal(
        input_X,
        training_X,
        training["queue_label"].to_numpy(),
        training["evidence_id"].to_numpy(),
        classes,
    )

    # Combine both prediction signals.
    combined_probs = (
        NEURAL_WEIGHT * neural_probs
        + SIMILARITY_WEIGHT * similarity_scores
    )

    predicted_index = np.argmax(combined_probs)

    result = {
        "evidence_id": record["evidence_id"],
        "status": "success",
        "review_queue": str(classes[predicted_index]),
        "confidence": float(combined_probs[predicted_index]),
        "supporting_alert_ids": supporting_ids,
        "missing_fields": [],
        "missing_request_rate_change": (
            record.get("request_rate_change") is None
            or record.get("request_rate_change") == ""
        ),
    }

    return result


def diagnostic_prediction(record, parameters):
    """
    Calculate an audit-only prediction for incomplete input.
    Uses the frozen neural model and Day 17 zero-imputation method.
    This prediction must never drive automatic routing.
    """
    features = []

    for feature in FEATURES:
        value = record.get(feature)

        if (
            value is None
            or (isinstance(value, str) and value.strip() == "")
            or (
                isinstance(value, (int, float))
                and not np.isfinite(value)
            )
        ):
            value = 0.0

        features.append(float(value))

    X = np.asarray([features], dtype=float)

    mean = parameters["feature_mean"]
    std = parameters["feature_std"]

    X_scaled = (
        (X - mean) / np.where(std == 0, 1, std)
    )

    probabilities = neural_probabilities(X_scaled, parameters)[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "diagnostic_prediction": str(
            parameters["classes"][predicted_index]
        ),
        "diagnostic_confidence": float(
            probabilities[predicted_index]
        ),
    }

def safe_diagnostic_prediction(record, validation_result, parameters):
    """
    Skip audit-only prediction when a model feature is invalid.
    Invalid values must not be converted or silently imputed.
    """
    invalid_model_features = (
        set(validation_result.get("invalid_fields", []))
        & set(FEATURES)
    )

    if invalid_model_features:
        return {
            "diagnostic_prediction": None,
            "diagnostic_confidence": None,
        }

    return diagnostic_prediction(record, parameters)

def main():
    training = load_data()
    parameters, _ = load_model()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []

    with open(EXAMPLES_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            # Validate before running inference.
            validation_result = validate_input(record)

            if validation_result:
                result = validation_result

                # Preserve an audit-only prediction only when model features are valid.
                audit_result = safe_diagnostic_prediction(
                    record, validation_result, parameters
                )
                result.update(audit_result)

                # Incomplete inputs cannot receive automatic decisions.
                result["automatic_decision"] = False

            else:
                result = infer_record(
                    record,
                    training,
                    parameters,
                )

                # Complete inputs retain normal inference behavior.
                result["diagnostic_prediction"] = None
                result["diagnostic_confidence"] = None
                result["automatic_decision"] = True

            print(f"Example {line_number}: {result['status']}")
            results.append(result)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nDay 13 inference completed.")
    print("Examples processed:", len(results))
    print("Output saved to:", OUTPUT_PATH)

    print("\nResults:")
    for result in results:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
