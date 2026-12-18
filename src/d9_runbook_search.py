
"""Build lexical and dense indexes for Network Operator Alert Triage."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = PROJECT_ROOT / "Output" / "d8_runbook_cards.csv"

OUTPUT_DIR = PROJECT_ROOT / "Output"

LEXICAL_DIR = OUTPUT_DIR / "d9_lexical_index"
DENSE_DIR = OUTPUT_DIR / "d9_dense_index"


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. LOAD AND PREPARE RUNBOOK RECORDS
# --------------------------------------------------

def load_runbooks():

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Runbook source file not found: {SOURCE_FILE}"
        )

    df = pd.read_csv(SOURCE_FILE).fillna("")

    required_columns = [
        "runbook_id",
        "route",
        "title",
        "signal_features",
        "guidance"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["runbook_id"] = df["runbook_id"].astype(str).str.strip()

    # Build searchable text from all relevant fields.
    text_columns = [
        "route",
        "title",
        "signal_features",
        "guidance"
    ]

    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()

    df["search_text"] = df[text_columns].agg(
        " ".join, axis=1
    ).str.strip()

    # Only records with an ID and searchable text are eligible.
    df = df[
        (df["runbook_id"] != "") &
        (df["search_text"] != "")
    ].copy()

    if df["runbook_id"].duplicated().any():
        raise ValueError("Duplicate runbook IDs found.")

    if df.empty:
        raise ValueError("No eligible runbook records found.")

    return df


# --------------------------------------------------
# 3. BUILD LEXICAL INDEX
# --------------------------------------------------

def build_lexical_index(df):

    print("\nBuilding lexical index...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        df["search_text"].tolist()
    )

    lexical_index = {
        "vectorizer": vectorizer,
        "matrix": tfidf_matrix,
        "runbook_ids": df["runbook_id"].tolist(),
        "search_text": df["search_text"].tolist()
    }

    LEXICAL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        lexical_index,
        LEXICAL_DIR / "lexical_index.joblib"
    )

    with open(
        OUTPUT_DIR / "lexical_source_ids.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(df["runbook_id"].tolist()) + "\n")

    print("Lexical index saved.")


# --------------------------------------------------
# 4. BUILD DENSE INDEX
# --------------------------------------------------

def build_dense_index(df):

    print("\nLoading SentenceTransformer model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Encoding runbook descriptions...")

    embeddings = model.encode(
        df["search_text"].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    DENSE_DIR.mkdir(parents=True, exist_ok=True)

    np.save(
        DENSE_DIR / "dense_embeddings.npy",
        embeddings
    )

    metadata = {
        "model_name": MODEL_NAME,
        "runbook_ids": df["runbook_id"].tolist(),
        "search_text": df["search_text"].tolist(),
        "embedding_dimension": int(embeddings.shape[1]),
        "record_count": len(df)
    }

    with open(
        DENSE_DIR / "dense_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    with open(
        OUTPUT_DIR / "dense_source_ids.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(df["runbook_id"].tolist()) + "\n")

    print("Dense index saved.")


# --------------------------------------------------
# 5. VERIFY INDEX MEMBERSHIP
# --------------------------------------------------

def verify_indexes(df):

    lexical_ids = (
        OUTPUT_DIR / "lexical_source_ids.txt"
    ).read_text(encoding="utf-8").splitlines()

    dense_ids = (
        OUTPUT_DIR / "dense_source_ids.txt"
    ).read_text(encoding="utf-8").splitlines()

    expected_ids = df["runbook_id"].tolist()

    if lexical_ids != dense_ids:
        raise AssertionError(
            "Lexical and dense index memberships differ."
        )

    if lexical_ids != expected_ids:
        raise AssertionError(
            "Index membership does not match eligible source records."
        )

    print("\nIndex membership verification passed!")
    print("Eligible evidence IDs:", len(expected_ids))
    print("Lexical IDs:", len(lexical_ids))
    print("Dense IDs:", len(dense_ids))


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading runbook records...")

    df = load_runbooks()

    print("Total source records:", len(pd.read_csv(SOURCE_FILE)))
    print("Eligible records:", len(df))

    build_lexical_index(df)

    build_dense_index(df)

    verify_indexes(df)

    print("\nTask 2 indexing completed successfully!")


if __name__ == "__main__":
    main()
