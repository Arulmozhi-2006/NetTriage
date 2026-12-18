from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Output"
MODEL_PATH = OUTPUT / "d11_model" / "queue_neural_model.npz"

FEATURES = [
    "request_rate",
    "failure_fraction",
    "request_rate_change",
]

# Load development records only.
windows = pd.read_csv(OUTPUT / "d8_windows.csv")
splits = pd.read_csv(OUTPUT / "d9_split_ids.csv")

dev = windows.merge(
    splits[["evidence_id", "run_id", "window_id", "split", "queue_label"]],
    on=["evidence_id", "run_id", "window_id"],
    how="inner",
    validate="one_to_one",
)

dev = dev[dev["split"] == "development"].copy()

# Only use records with an available original request_rate.
dev = dev[dev["request_rate"].notna()].copy()

if dev.empty:
    raise ValueError("No eligible development records found.")

# Load frozen Day 11 model and preprocessing values.
model = np.load(MODEL_PATH)

W1 = model["W1"]
b1 = model["b1"]
W2 = model["W2"]
b2 = model["b2"]
mean = model["feature_mean"]
std = model["feature_std"]
classes = model["classes"]

def predict(frame):
    # Reproduce the original Day 11 preprocessing.
    X = frame[FEATURES].fillna(0).to_numpy(dtype=float)
    X_scaled = (X - mean) / std

    hidden = np.maximum(0, X_scaled @ W1 + b1)
    logits = hidden @ W2 + b2

    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    indices = np.argmax(probabilities, axis=1)

    return (
        classes[indices],
        probabilities.max(axis=1),
    )

# Original complete examples.
original = dev.copy()
original_prediction, original_confidence = predict(original)

# Paired transformed examples: request_rate is missing.
missing = dev.copy()
missing["request_rate"] = np.nan
missing_prediction, missing_confidence = predict(missing)

# One row per original/transformed pair.
pairs = pd.DataFrame({
    "pair_id": [f"D17P{i:03d}" for i in range(1, len(dev) + 1)],
    "evidence_id": dev["evidence_id"].to_numpy(),
    "run_id": dev["run_id"].to_numpy(),
    "window_id": dev["window_id"].to_numpy(),
    "split": dev["split"].to_numpy(),
    "expected_queue": dev["queue_label"].to_numpy(),
    "missing_field": "request_rate",
    "original_request_rate": dev["request_rate"].to_numpy(),
    "transformed_request_rate": np.nan,
    "original_predicted_queue": original_prediction,
    "original_confidence": original_confidence,
    "missing_raw_model_prediction": missing_prediction,
    "missing_raw_model_confidence": missing_confidence,
    "original_system_action": original_prediction,
    "missing_system_action": "Needs Review",
    "decision_changed": original_prediction != missing_prediction,
    "review_triggered": True,
})

OUTPUT.mkdir(exist_ok=True)
destination = OUTPUT / "d17_stress_pairs.csv"
pairs.to_csv(destination, index=False)

print("Day 17 paired stress examples created.")
print("Pairs:", len(pairs))
print("Original examples:", len(original))
print("Missing-field examples:", len(missing))
print("Raw model prediction changes:", int(pairs["decision_changed"].sum()))
print("Missing-field review outcomes:", int(pairs["review_triggered"].sum()))
print("Output:", destination)
print("\nPreview:")
print(pairs.head().to_string(index=False))
