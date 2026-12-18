
from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import d13_inference_pipeline as pipeline


ROOT = Path(__file__).resolve().parents[1]

WINDOWS_PATH = ROOT / "Output" / "d8_windows.csv"
SPLITS_PATH = ROOT / "Output" / "d9_split_ids.csv"

PREDICTIONS_PATH = ROOT / "Output" / "d18_sealed_predictions.csv"
METRICS_PATH = ROOT / "Output" / "d18_sealed_metrics.json"

EXPECTED_CLASSES = [
    "Demand Spike",
    "Repeated Failure",
    "Routine",
]


def main():
    windows = pd.read_csv(WINDOWS_PATH)
    splits = pd.read_csv(SPLITS_PATH)

    data = windows.merge(
        splits[["evidence_id", "run_id", "window_id", "split", "queue_label"]],
        on=["evidence_id", "run_id", "window_id"],
        how="inner",
        validate="one_to_one",
    )

    sealed = data[data["split"] == "sealed_test"].copy()

    if len(sealed) != 24:
        raise ValueError(
            f"Expected 24 sealed records, found {len(sealed)}."
        )

    training = pipeline.load_data()
    parameters, settings = pipeline.load_model()

    results = []

    for _, row in sealed.iterrows():
        record = row.to_dict()
        actual = str(record["queue_label"])

        validation = pipeline.validate_input(record)

        if validation is not None:
            result = validation
            predicted = "Needs Review"
            confidence = None
            automatic_decision = False
        else:
            result = pipeline.infer_record(
                record,
                training,
                parameters,
            )
            predicted = result["review_queue"]
            confidence = result["confidence"]
            automatic_decision = True

        results.append({
            "evidence_id": record["evidence_id"],
            "actual_queue": actual,
            "predicted_queue": predicted,
            "status": result["status"],
            "confidence": confidence,
            "automatic_decision": automatic_decision,
            "missing_fields": json.dumps(
                result.get("missing_fields", [])
            ),
            "supporting_alert_ids": json.dumps(
                result.get("supporting_alert_ids", [])
            ),
        })

    output = pd.DataFrame(results)
    output.to_csv(PREDICTIONS_PATH, index=False)

    eligible = output[output["automatic_decision"]].copy()

    y_true = eligible["actual_queue"]
    y_pred = eligible["predicted_queue"]

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    errors = eligible[eligible["actual_queue"] != eligible["predicted_queue"]]

    metrics = {
        "split": "sealed_test",
        "total_records": len(output),
        "automatic_predictions": len(eligible),
        "needs_review": int((~output["automatic_decision"]).sum()),
        "actual_class_counts": {
            label: int((output["actual_queue"] == label).sum())
            for label in EXPECTED_CLASSES
        },
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "correct_predictions": int((y_true == y_pred).sum()),
        "errors": len(errors),
        "error_evidence_ids": errors["evidence_id"].tolist(),
        "class_metrics": report,
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=EXPECTED_CLASSES,
        ).tolist(),
        "classes": EXPECTED_CLASSES,
        "evaluated_revision": "c0ff9feed840284ba302516dbd84ad600fb5ec71",
        "sealed_test_used_for_tuning": False,
        "model_or_preprocessing_changed": False,
        "settings": {
            "K": pipeline.K,
            "similarity_weight": pipeline.SIMILARITY_WEIGHT,
            "neural_weight": pipeline.NEURAL_WEIGHT,
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nDay 18 - Sealed Evaluation")
    print("--------------------------")
    print("Total records:", len(output))
    print("Automatic predictions:", len(eligible))
    print("Needs Review:", metrics["needs_review"])
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("Correct:", metrics["correct_predictions"])
    print("Errors:", metrics["errors"])
    print("Error evidence IDs:", metrics["error_evidence_ids"])
    print("\nClass metrics:")
    print(classification_report(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES,
        zero_division=0,
    ))
    print("Predictions saved:", PREDICTIONS_PATH)
    print("Metrics saved:", METRICS_PATH)


if __name__ == "__main__":
    main()