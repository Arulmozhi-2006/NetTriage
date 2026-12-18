
from pathlib import Path

import numpy as np
import pandas as pd


# 1. Paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "Output"

MODEL_FILE = OUTPUT_DIR / "model" / "queue_linear_model.npz"
WINDOWS_FILE = DATA_DIR / "d8_windows.csv"
SPLITS_FILE = DATA_DIR / "d9_split_ids.csv"
BASELINE_FILE = OUTPUT_DIR / "queue_baseline.csv"


# 2. Reload saved model
model = np.load(MODEL_FILE, allow_pickle=False)

weights = model["weights"]
bias = model["bias"]
feature_mean = model["feature_mean"]
feature_std = model["feature_std"]
classes = model["classes"].tolist()
features = model["feature_names"].tolist()


# 3. Load the same development data
windows = pd.read_csv(WINDOWS_FILE)
splits = pd.read_csv(SPLITS_FILE)

data = windows.merge(
    splits[["evidence_id", "split", "queue_label"]],
    on="evidence_id",
    how="inner",
    validate="one_to_one",
)

dev = data[data["split"] == "development"].copy()
dev[features] = dev[features].fillna(0.0)

X = dev[features].to_numpy(dtype=float)
X_scaled = (X - feature_mean) / feature_std


# 4. Score using saved weights (no training)
scores = X_scaled @ weights + bias
predicted_indices = np.argmax(scores, axis=1)
predictions = np.array(
    [classes[index] for index in predicted_indices]
)


# 5. Compare with original baseline
baseline = pd.read_csv(BASELINE_FILE)

assert len(dev) == 24, "Unexpected development row count."
assert len(baseline) == len(dev), "Row count mismatch."

assert dev["evidence_id"].tolist() == baseline["evidence_id"].tolist(), (
    "Development IDs do not match."
)

assert np.array_equal(
    predictions,
    baseline["linear_predicted_queue"].to_numpy(),
), "Reloaded predictions do not match original predictions."

# Check that the saved class scores also match.
for index, label in enumerate(classes):
    column = "linear_score_" + label.lower().replace(" ", "_")

    assert np.allclose(
        scores[:, index],
        baseline[column].to_numpy(dtype=float),
    ), f"Score mismatch for {label}."


# 6. Confirm retrieval results are preserved
required_retrieval_columns = [
    "majority_runbook_id",
    "majority_retrieval_score",
    "linear_runbook_id",
    "linear_retrieval_score",
]

for column in required_retrieval_columns:
    assert column in baseline.columns, f"Missing {column}."

assert baseline[required_retrieval_columns].notna().all().all(), (
    "Missing retrieval results."
)


# 7. Report verification
print("BASELINE HANDOFF VERIFICATION")
print("Reloaded model: PASS")
print("Development IDs: PASS")
print("Predicted queues: PASS")
print("Class scores: PASS")
print("Retrieval results: PASS")
print(f"Verified development rows: {len(dev)}")
print("Model retraining: NOT PERFORMED")
print("Sealed test data: NOT ACCESSED")
