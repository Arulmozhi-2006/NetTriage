
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


ROOT = Path(__file__).resolve().parents[1]

WINDOWS_PATH = ROOT / "Output" / "d8_windows.csv"
SPLITS_PATH = ROOT / "Output" / "d9_split_ids.csv"
MODEL_PATH = ROOT / "Output" / "d11_model" / "queue_neural_model.npz"
SETTINGS_PATH = ROOT / "Output" / "d11_model" / "queue_neural_settings.json"

OUTPUT_PATH = ROOT / "Output" / "d12_component_enabled.csv"
SETTINGS_OUTPUT_PATH = ROOT / "Output" / "d12_component_settings.json"

FEATURES = [
    "request_rate",
    "failure_fraction",
    "request_rate_change",
]

K = 5
SIMILARITY_WEIGHT = 0.20
NEURAL_WEIGHT = 0.80
EPSILON = 1e-12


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

    return data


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


def prepare_features(data, mean, std):
    features = data[FEATURES].copy()

    missing_change = features["request_rate_change"].isna()

    # Match Day 11 preprocessing.
    features["request_rate_change"] = (
        features["request_rate_change"].fillna(0)
    )

    values = features.to_numpy(dtype=float)

    # Use the saved Day 11 training statistics.
    standardized = (values - mean) / np.where(std == 0, 1, std)

    return standardized, missing_change.to_numpy()


def neural_probabilities(X, parameters):
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]

    hidden = np.maximum(0, X @ W1 + b1)
    logits = hidden @ W2 + b2

    return softmax(logits)


def similarity_signal(
    development_X,
    training_X,
    training_labels,
    training_ids,
    classes,
    k,
):
    # Euclidean distance between standardized feature vectors.
    distances = pairwise_distances(
        development_X,
        training_X,
        metric="euclidean",
    )

    all_scores = []
    all_support_ids = []

    for row_distances in distances:
        nearest_indices = np.argsort(row_distances)[:k]
        nearest_distances = row_distances[nearest_indices]

        # Convert distances into positive similarity weights.
        similarities = 1.0 / (nearest_distances + EPSILON)
        similarities = similarities / similarities.sum()

        queue_scores = np.zeros(len(classes), dtype=float)

        for index, similarity in zip(nearest_indices, similarities):
            class_index = np.where(
                classes == training_labels[index]
            )[0][0]

            queue_scores[class_index] += similarity

        all_scores.append(queue_scores)
        all_support_ids.append(
            [training_ids[index] for index in nearest_indices]
        )

    return np.asarray(all_scores), all_support_ids


def main():
    data = load_data()
    parameters, model_settings = load_model()

    classes = parameters["classes"]
    mean = parameters["feature_mean"]
    std = parameters["feature_std"]

    training = data[data["split"] == "train"].reset_index(drop=True)
    development = data[
        data["split"] == "development"
    ].reset_index(drop=True)

    if len(training) != 72 or len(development) != 24:
        raise ValueError("Unexpected training or development record count.")

    training_X, training_missing = prepare_features(
        training, mean, std
    )
    development_X, development_missing = prepare_features(
        development, mean, std
    )

    # Generate probabilities using the saved Day 11 neural network.
    neural_probs = neural_probabilities(
        development_X,
        parameters,
    )

    # Find similar labelled alerts from training data only.
    similarity_scores, support_ids = similarity_signal(
        development_X,
        training_X,
        training["queue_label"].to_numpy(),
        training["evidence_id"].to_numpy(),
        classes,
        K,
    )

    # Combine the neural and similarity signals.
    combined_probs = (
        NEURAL_WEIGHT * neural_probs
        + SIMILARITY_WEIGHT * similarity_scores
    )

    predicted_indices = np.argmax(combined_probs, axis=1)
    predictions = classes[predicted_indices]
    confidence = np.max(combined_probs, axis=1)

    output = pd.DataFrame({
        "evidence_id": development["evidence_id"],
        "actual_queue": development["queue_label"],
        "neural_prediction": classes[np.argmax(neural_probs, axis=1)],
        "similarity_prediction": classes[
            np.argmax(similarity_scores, axis=1)
        ],
        "final_queue": predictions,
        "confidence": confidence,
        "missing_request_rate_change": development_missing,
        "supporting_alert_ids": [
            "|".join(ids) for ids in support_ids
        ],
    })

    # Preserve all three probability distributions for review.
    for index, class_name in enumerate(classes):
        safe_name = class_name.lower().replace(" ", "_")

        output[f"neural_prob_{safe_name}"] = neural_probs[:, index]
        output[f"similarity_score_{safe_name}"] = similarity_scores[:, index]
        output[f"combined_prob_{safe_name}"] = combined_probs[:, index]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    component_settings = {
        "component_name": "Neural Probability + Similarity Signal",
        "source_model": "Day 11 saved NumPy Neural Network",
        "source_model_settings": str(SETTINGS_PATH.relative_to(ROOT)),
        "features": FEATURES,
        "training_records_used_for_similarity": len(training),
        "development_records_evaluated": len(development),
        "sealed_test_accessed": False,
        "nearest_training_alerts": K,
        "similarity_metric": "Euclidean distance on standardized features",
        "similarity_weight": SIMILARITY_WEIGHT,
        "neural_weight": NEURAL_WEIGHT,
        "similarity_weighting": "Normalized inverse distance",
        "missing_value_handling": (
            "request_rate_change filled with 0 to match Day 11; "
            "missingness recorded separately"
        ),
        "classes": classes.tolist(),
        "output_file": str(OUTPUT_PATH.relative_to(ROOT)),
    }

    with open(
        SETTINGS_OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(component_settings, file, indent=2)

    print("Task 2 component completed.")
    print("Training records:", len(training))
    print("Development records:", len(development))
    print("Sealed test accessed: No")
    print("Output:", OUTPUT_PATH)
    print("Settings:", SETTINGS_OUTPUT_PATH)
    print("\nPrediction counts:")
    print(output["final_queue"].value_counts().to_string())
    print("\nFirst five output records:")
    print(output.head().to_string(index=False))


if __name__ == "__main__":
    main()
