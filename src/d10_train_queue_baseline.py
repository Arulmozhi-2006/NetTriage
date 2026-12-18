from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "Output"
MODEL_DIR = OUTPUT_DIR / "model"

WINDOWS_FILE = DATA_DIR / "d8_windows.csv"
SPLITS_FILE = DATA_DIR / "d9_split_ids.csv"
CARDS_FILE = DATA_DIR / "d8_runbook_cards.csv"
LEXICAL_FILE = DATA_DIR / "d9_lexical_index.joblib"

FEATURES = [
    "request_rate",
    "failure_fraction",
    "request_rate_change",
]

SEED = 42
LEARNING_RATE = 0.05
ITERATIONS = 1000
L2 = 0.001


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

windows = pd.read_csv(WINDOWS_FILE)
splits = pd.read_csv(SPLITS_FILE)
cards = pd.read_csv(CARDS_FILE)

required_window_columns = ["evidence_id", *FEATURES]
required_split_columns = [
    "evidence_id",
    "split",
    "queue_label",
]

for column in required_window_columns:
    if column not in windows.columns:
        raise ValueError(f"Missing column in windows file: {column}")

for column in required_split_columns:
    if column not in splits.columns:
        raise ValueError(f"Missing column in splits file: {column}")

if windows["evidence_id"].duplicated().any():
    raise ValueError("Duplicate evidence_id found in windows file.")

if splits["evidence_id"].duplicated().any():
    raise ValueError("Duplicate evidence_id found in split file.")

data = windows.merge(
    splits[["evidence_id", "split", "queue_label"]],
    on="evidence_id",
    how="inner",
    validate="one_to_one",
)

if len(data) != len(splits):
    raise ValueError("Some split records did not match a window.")

data[FEATURES] = data[FEATURES].apply(
    pd.to_numeric,
    errors="coerce",
)

# The first window has no previous window for comparison.
data["request_rate_change"] = (
    data["request_rate_change"].fillna(0.0)
)

if data[FEATURES].isna().any().any():
    raise ValueError("Feature data contains missing or invalid values.")

train = data[data["split"] == "train"].copy()
dev = data[data["split"] == "development"].copy()

if train.empty or dev.empty:
    raise ValueError("Training or development data is empty.")

if train["queue_label"].isna().any():
    raise ValueError("Training labels contain missing values.")

classes = sorted(train["queue_label"].unique().tolist())

if len(classes) != 3:
    raise ValueError(f"Expected 3 queue classes, found: {classes}")

if not set(dev["queue_label"].unique()).issubset(set(classes)):
    raise ValueError("Development data contains an unknown queue class.")

print("DATA CHECK")
print(f"Training windows: {len(train)}")
print(f"Development windows: {len(dev)}")
print(f"Classes: {classes}")


# --------------------------------------------------
# 3. PREPARE FEATURES
# --------------------------------------------------

X_train = train[FEATURES].to_numpy(dtype=float)
X_dev = dev[FEATURES].to_numpy(dtype=float)

y_train = train["queue_label"].to_numpy()
y_dev = dev["queue_label"].to_numpy()

# Calculate scaling values using training data only.
feature_mean = X_train.mean(axis=0)
feature_std = X_train.std(axis=0)

# Avoid division by zero.
feature_std[feature_std == 0] = 1.0

X_train_scaled = (X_train - feature_mean) / feature_std
X_dev_scaled = (X_dev - feature_mean) / feature_std

class_to_index = {
    label: index
    for index, label in enumerate(classes)
}

y_train_encoded = np.array(
    [class_to_index[label] for label in y_train]
)


# --------------------------------------------------
# 4. MAJORITY-CLASS BASELINE
# --------------------------------------------------

class_counts = train["queue_label"].value_counts()

# Alphabetical class order resolves ties.
majority_class = max(
    classes,
    key=lambda label: (class_counts.get(label, 0), -classes.index(label)),
)

majority_predictions = np.full(
    len(dev),
    majority_class,
    dtype=object,
)

print(f"\nMajority baseline prediction: {majority_class}")


# --------------------------------------------------
# 5. TRAIN NUMPY LINEAR CLASSIFIER
# --------------------------------------------------

rng = np.random.default_rng(SEED)

number_of_features = X_train_scaled.shape[1]
number_of_classes = len(classes)

weights = rng.normal(
    loc=0.0,
    scale=0.01,
    size=(number_of_features, number_of_classes),
)

bias = np.zeros(number_of_classes)

# One-hot encoded training labels.
y_one_hot = np.eye(number_of_classes)[y_train_encoded]

for iteration in range(ITERATIONS):

    # Calculate class scores.
    scores = X_train_scaled @ weights + bias

    # Convert scores into probabilities using softmax.
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    probabilities = exp_scores / exp_scores.sum(
        axis=1,
        keepdims=True,
    )

    # Calculate gradients.
    errors = probabilities - y_one_hot

    weight_gradient = (
        X_train_scaled.T @ errors / len(X_train_scaled)
    ) + (L2 * weights)

    bias_gradient = errors.mean(axis=0)

    # Update weights and bias.
    weights -= LEARNING_RATE * weight_gradient
    bias -= LEARNING_RATE * bias_gradient


# Predict development queues.
dev_scores = X_dev_scaled @ weights + bias

# Convert class scores into queue predictions.
# np.argmax selects the class with the highest score.
linear_class_indices = np.argmax(dev_scores, axis=1)

linear_predictions = np.array(
    [classes[index] for index in linear_class_indices],
    dtype=object,
)


# --------------------------------------------------
# 6. CALCULATE MACRO-F1
# --------------------------------------------------

def calculate_macro_f1(actual, predicted, labels):
    class_f1_scores = []

    for label in labels:
        true_positive = np.sum(
            (actual == label) & (predicted == label)
        )
        false_positive = np.sum(
            (actual != label) & (predicted == label)
        )
        false_negative = np.sum(
            (actual == label) & (predicted != label)
        )

        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative

        precision = (
            true_positive / precision_denominator
            if precision_denominator else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator else 0.0
        )

        f1_denominator = precision + recall

        f1 = (
            2 * precision * recall / f1_denominator
            if f1_denominator else 0.0
        )

        class_f1_scores.append(f1)

    return float(np.mean(class_f1_scores))


majority_macro_f1 = calculate_macro_f1(
    y_dev,
    majority_predictions,
    classes,
)

linear_macro_f1 = calculate_macro_f1(
    y_dev,
    linear_predictions,
    classes,
)


# --------------------------------------------------
# 7. LOAD LEXICAL INDEX AND RUNBOOK CARDS
# --------------------------------------------------

lexical = joblib.load(LEXICAL_FILE)

vectorizer = lexical["vectorizer"]
lexical_matrix = lexical["matrix"]
lexical_runbook_ids = list(lexical["runbook_ids"])

if len(lexical_runbook_ids) != lexical_matrix.shape[0]:
    raise ValueError("Lexical index IDs do not match matrix rows.")

if "runbook_id" not in cards.columns:
    raise ValueError("Runbook cards are missing runbook_id.")

cards_by_id = cards.set_index("runbook_id").to_dict("index")

for runbook_id in lexical_runbook_ids:
    if runbook_id not in cards_by_id:
        raise ValueError(
            f"Runbook card missing from cards file: {runbook_id}"
        )


# --------------------------------------------------
# 8. RETRIEVE BEST LEXICAL RUNBOOK
# --------------------------------------------------

queue_descriptions = {
    "Routine": "routine normal traffic low failures stable requests",
    "Demand Spike": "demand spike high traffic increasing request rate",
    "Repeated Failure": "repeated failure high failure fraction error rate",
}


def retrieve_runbook(queue, feature_values):
    route = queue.lower().replace(" ", "_")

    query = (
        f"{route} "
        f"{queue_descriptions.get(queue, '')} "
        f"request rate {feature_values[0]:.4f} "
        f"failure fraction {feature_values[1]:.4f} "
        f"request rate change {feature_values[2]:.4f}"
    )

    query_vector = vectorizer.transform([query])

    # TF-IDF vectors are normalized, so their dot product
    # gives cosine similarity.
    similarity_scores = (
        lexical_matrix @ query_vector.T
    ).toarray().ravel()

    best_index = int(np.argmax(similarity_scores))
    best_id = lexical_runbook_ids[best_index]
    best_card = cards_by_id[best_id]

    return {
        "retrieved_runbook_id": best_id,
        "retrieval_score": float(similarity_scores[best_index]),
        "retrieved_title": best_card.get("title", ""),
        "retrieved_guidance": best_card.get("guidance", ""),
    }


# Retrieve a runbook separately for each model's prediction.
majority_retrievals = []
linear_retrievals = []

for index, (_, row) in enumerate(dev.iterrows()):
    feature_values = row[FEATURES].to_numpy(dtype=float)

    majority_retrievals.append(
        retrieve_runbook(
            majority_predictions[index],
            feature_values,
        )
    )

    linear_retrievals.append(
        retrieve_runbook(
            linear_predictions[index],
            feature_values,
        )
    )


# --------------------------------------------------
# 9. CREATE PREDICTION FILES
# --------------------------------------------------

identifiers = dev[
    ["evidence_id", "run_id", "window_id"]
].reset_index(drop=True)

majority_output = identifiers.copy()
majority_output["actual_queue"] = y_dev
majority_output["predicted_queue"] = majority_predictions
majority_output = pd.concat(
    [
        majority_output,
        pd.DataFrame(majority_retrievals),
    ],
    axis=1,
)

linear_output = identifiers.copy()
linear_output["actual_queue"] = y_dev
linear_output["predicted_queue"] = linear_predictions

# Keep the individual class scores for the learned model.
for index, label in enumerate(classes):
    safe_label = label.lower().replace(" ", "_")
    linear_output[f"score_{safe_label}"] = dev_scores[:, index]

linear_output = pd.concat(
    [
        linear_output,
        pd.DataFrame(linear_retrievals),
    ],
    axis=1,
)

majority_output.to_csv(
    OUTPUT_DIR / "queue_majority_predictions.csv",
    index=False,
)

linear_output.to_csv(
    OUTPUT_DIR / "queue_linear_predictions.csv",
    index=False,
)

# Combined file: both predictions are aligned by evidence ID.
combined = identifiers.copy()
combined["actual_queue"] = y_dev
combined["majority_predicted_queue"] = majority_predictions
combined["majority_runbook_id"] = [
    item["retrieved_runbook_id"]
    for item in majority_retrievals
]
combined["majority_retrieval_score"] = [
    item["retrieval_score"]
    for item in majority_retrievals
]

combined["linear_predicted_queue"] = linear_predictions

for index, label in enumerate(classes):
    safe_label = label.lower().replace(" ", "_")
    combined[f"linear_score_{safe_label}"] = dev_scores[:, index]

combined["linear_runbook_id"] = [
    item["retrieved_runbook_id"]
    for item in linear_retrievals
]
combined["linear_retrieval_score"] = [
    item["retrieval_score"]
    for item in linear_retrievals
]

combined.to_csv(
    OUTPUT_DIR / "queue_baseline.csv",
    index=False,
)


# --------------------------------------------------
# 10. SAVE RELOADABLE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "queue_linear_model.npz"

np.savez(
    model_path,
    weights=weights,
    bias=bias,
    feature_mean=feature_mean,
    feature_std=feature_std,
    classes=np.array(classes),
    feature_names=np.array(FEATURES),
    seed=SEED,
    learning_rate=LEARNING_RATE,
    iterations=ITERATIONS,
    l2=L2,
)


# --------------------------------------------------
# 11. SAVE RUN SETTINGS AND RESULTS
# --------------------------------------------------

settings = {
    "target": "queue_label",
    "features": FEATURES,
    "classes": classes,
    "seed": SEED,
    "learning_rate": LEARNING_RATE,
    "iterations": ITERATIONS,
    "l2": L2,
    "scaling": "Training mean and standard deviation",
    "prediction_rule": "numpy.argmax",
    "retrieval": "TF-IDF lexical similarity",
    "majority_class": majority_class,
    "training_rows": len(train),
    "development_rows": len(dev),
    "sealed_test_used": False,
    "majority_macro_f1": majority_macro_f1,
    "linear_macro_f1": linear_macro_f1,
}

with open(
    OUTPUT_DIR / "queue_model_settings.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(settings, file, indent=4)


# Append experiment details to the run log.
run_log = OUTPUT_DIR / "run_log.md"

with open(run_log, "a", encoding="utf-8") as file:
    file.write("\n\n## Task 2 - Queue Prediction\n\n")
    file.write("**Run command:**\n\n")
    file.write(
        "```powershell\n"
        "python \"Project Implementation/Week 2/Day 10/"
        "src/train_queue_baseline.py\"\n"
        "```\n\n"
    )
    file.write(f"- Features: {', '.join(FEATURES)}\n")
    file.write(f"- Classes: {', '.join(classes)}\n")
    file.write(f"- Seed: {SEED}\n")
    file.write(f"- Learning rate: {LEARNING_RATE}\n")
    file.write(f"- Iterations: {ITERATIONS}\n")
    file.write(f"- L2 regularization: {L2}\n")
    file.write("- Prediction rule: `numpy.argmax()`\n")
    file.write("- Retrieval: TF-IDF lexical similarity\n")
    file.write("- Sealed test data used: No\n")
    file.write(f"- Majority class: {majority_class}\n")
    file.write(
        f"- Majority baseline Macro-F1: {majority_macro_f1:.4f}\n"
    )
    file.write(
        f"- Linear classifier Macro-F1: {linear_macro_f1:.4f}\n"
    )
    file.write("- Outputs: `queue_baseline.csv`\n")
    file.write("- Outputs: `queue_majority_predictions.csv`\n")
    file.write("- Outputs: `queue_linear_predictions.csv`\n")
    file.write("- Model: `model/queue_linear_model.npz`\n")
    file.write("- Settings: `queue_model_settings.json`\n")


# --------------------------------------------------
# 12. DISPLAY RESULTS
# --------------------------------------------------

print("\nMODEL RESULTS")
print(f"Majority baseline Macro-F1: {majority_macro_f1:.4f}")
print(f"Linear classifier Macro-F1: {linear_macro_f1:.4f}")

print("\nPREDICTION COUNTS")
print("\nMajority baseline:")
print(pd.Series(majority_predictions).value_counts())

print("\nLinear classifier:")
print(pd.Series(linear_predictions).value_counts())

print("\nSAVED FILES")
print("Output/queue_baseline.csv")
print("Output/queue_majority_predictions.csv")
print("Output/queue_linear_predictions.csv")
print("Output/model/queue_linear_model.npz")
print("Output/queue_model_settings.json")
print("Output/run_log.md")

print("\nTask 2 completed successfully.")