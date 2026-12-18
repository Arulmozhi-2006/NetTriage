from pathlib import Path
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "Output"

MAJORITY_FILE = OUTPUT_DIR / "queue_majority_predictions.csv"
LINEAR_FILE = OUTPUT_DIR / "queue_linear_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "metrics.csv"

CLASSES = [
    "Demand Spike",
    "Repeated Failure",
    "Routine",
]


# --------------------------------------------------
# 2. LOAD PREDICTIONS
# --------------------------------------------------

majority = pd.read_csv(MAJORITY_FILE)
linear = pd.read_csv(LINEAR_FILE)

required_columns = [
    "evidence_id",
    "actual_queue",
    "predicted_queue",
    "retrieved_runbook_id",
]

for column in required_columns:
    if column not in majority.columns:
        raise ValueError(f"Missing majority column: {column}")

    if column not in linear.columns:
        raise ValueError(f"Missing linear column: {column}")

if len(majority) != len(linear):
    raise ValueError("Prediction files have different row counts.")

if majority["evidence_id"].tolist() != linear["evidence_id"].tolist():
    raise ValueError("Evidence IDs do not match between prediction files.")

if majority["actual_queue"].tolist() != linear["actual_queue"].tolist():
    raise ValueError("Actual labels do not match between files.")

actual = linear["actual_queue"].to_numpy()
majority_pred = majority["predicted_queue"].to_numpy()
linear_pred = linear["predicted_queue"].to_numpy()


# --------------------------------------------------
# 3. MACRO-F1 CALCULATION
# --------------------------------------------------

def calculate_macro_f1(actual, predicted):
    scores = []

    for label in CLASSES:
        tp = np.sum((actual == label) & (predicted == label))
        fp = np.sum((actual != label) & (predicted == label))
        fn = np.sum((actual == label) & (predicted != label))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        scores.append(f1)

    return float(np.mean(scores))


majority_f1 = calculate_macro_f1(actual, majority_pred)
linear_f1 = calculate_macro_f1(actual, linear_pred)


# --------------------------------------------------
# 4. CONFUSION MATRIX
# --------------------------------------------------

rows = []

for actual_label in CLASSES:
    for predicted_label in CLASSES:
        count = int(
            np.sum(
                (actual == actual_label)
                & (linear_pred == predicted_label)
            )
        )

        rows.append({
            "model": "Linear",
            "metric": "confusion_matrix",
            "actual_queue": actual_label,
            "predicted_queue": predicted_label,
            "value": count,
        })


# --------------------------------------------------
# 5. HEALTHY SPIKE ROUTING ERROR
# --------------------------------------------------

healthy_spikes_sent_to_failure = int(
    np.sum(
        (actual == "Demand Spike")
        & (linear_pred == "Repeated Failure")
    )
)

majority_healthy_spikes_sent_to_failure = int(
    np.sum(
        (actual == "Demand Spike")
        & (majority_pred == "Repeated Failure")
    )
)


# --------------------------------------------------
# 6. SCORE AND ERROR SUMMARY
# --------------------------------------------------

summary = [
    {
        "model": "Majority",
        "metric": "macro_f1",
        "actual_queue": "",
        "predicted_queue": "",
        "value": round(majority_f1, 4),
    },
    {
        "model": "Linear",
        "metric": "macro_f1",
        "actual_queue": "",
        "predicted_queue": "",
        "value": round(linear_f1, 4),
    },
    {
        "model": "Majority",
        "metric": "healthy_spikes_sent_to_failure",
        "actual_queue": "Demand Spike",
        "predicted_queue": "Repeated Failure",
        "value": majority_healthy_spikes_sent_to_failure,
    },
    {
        "model": "Linear",
        "metric": "healthy_spikes_sent_to_failure",
        "actual_queue": "Demand Spike",
        "predicted_queue": "Repeated Failure",
        "value": healthy_spikes_sent_to_failure,
    },
]

results = pd.DataFrame(summary + rows)

results.to_csv(METRICS_FILE, index=False)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("ROUTING ERROR ANALYSIS")
print(f"Development rows: {len(linear)}")

print("\nMACRO-F1 COMPARISON")
print(f"Majority baseline: {majority_f1:.4f}")
print(f"Linear classifier: {linear_f1:.4f}")

print("\nLINEAR MODEL CONFUSION MATRIX")
confusion = pd.crosstab(
    pd.Categorical(actual, categories=CLASSES),
    pd.Categorical(linear_pred, categories=CLASSES),
    rownames=["Actual"],
    colnames=["Predicted"],
    dropna=False,
)

print(confusion)

print(
    "\nHealthy spikes routed to failure queue:",
    healthy_spikes_sent_to_failure,
)

print("\nSaved:", METRICS_FILE)