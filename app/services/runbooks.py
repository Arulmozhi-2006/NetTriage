
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[2]

CARDS_FILE = ROOT / "Output" / "d8_runbook_cards.csv"
LEXICAL_FILE = ROOT / "Output" / "d9_lexical_index" / "lexical_index.joblib"
DENSE_FILE = ROOT / "Output" / "d9_dense_index" / "dense_embeddings.npy"
METADATA_FILE = ROOT / "Output" / "d9_dense_index" / "dense_metadata.json"
ABSTENTION_THRESHOLD = 0.30


class RunbookService:

    def __init__(self):
        self.cards = None
        self.lexical = None
        self.dense_embeddings = None
        self.model = None

    def load(self):
        # Load runbook cards
        self.cards = pd.read_csv(CARDS_FILE).fillna("")

        required = {
            "runbook_id",
            "route",
            "title",
            "signal_features",
            "guidance",
        }

        if not required.issubset(self.cards.columns):
            raise ValueError("Required runbook columns are missing.")

        # Load existing TF-IDF index
        self.lexical = joblib.load(LEXICAL_FILE)

        # Load existing MiniLM embeddings and metadata
        self.dense_embeddings = np.load(DENSE_FILE)

        with open(METADATA_FILE, encoding="utf-8") as file:
            metadata = json.load(file)

        card_ids = self.cards["runbook_id"].astype(str).tolist()

        # Verify index membership and ordering
        if self.lexical["runbook_ids"] != card_ids:
            raise ValueError("Lexical index membership mismatch.")

        if metadata["runbook_ids"] != card_ids:
            raise ValueError("Dense index membership mismatch.")

        if self.dense_embeddings.shape[0] != len(self.cards):
            raise ValueError("Dense embedding count mismatch.")

        # Import only when the semantic model needs to be loaded
        from sentence_transformers import SentenceTransformer

        # Load the same SentenceTransformer model used in Day 9
        self.model = SentenceTransformer(metadata["model_name"])

    def is_loaded(self):
        return all(
            item is not None
            for item in [
                self.cards,
                self.lexical,
                self.dense_embeddings,
                self.model,
            ]
        )

    def search(self, query, top_k=3):

        if not self.is_loaded():
            raise RuntimeError("Runbook service has not been loaded.")

        query = str(query).strip()

        if not query:
            raise ValueError("Search query cannot be empty.")

        if not 1 <= top_k <= len(self.cards):
            raise ValueError("Invalid number of results requested.")

        # TF-IDF lexical similarity
        query_vector = self.lexical["vectorizer"].transform([query])

        lexical_scores = cosine_similarity(
            query_vector,
            self.lexical["matrix"]
        )[0]

        # MiniLM semantic similarity
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        dense_scores = cosine_similarity(
            query_embedding,
            self.dense_embeddings
        )[0]

        # Same equal-weight combination as Day 9
        combined_scores = (
            0.5 * lexical_scores +
            0.5 * dense_scores
        )
        # Abstain when the best matching runbook is below threshold
        if float(np.max(combined_scores)) < ABSTENTION_THRESHOLD:
            return []

        top_indices = np.argsort(-combined_scores)[:top_k]

        results = []

        for rank, index in enumerate(top_indices, start=1):
            card = self.cards.iloc[index]

            results.append({
                "rank": rank,
                "runbook_id": str(card["runbook_id"]),
                "route": str(card["route"]),
                "title": str(card["title"]),
                "signal_features": str(card["signal_features"]),
                "guidance": str(card["guidance"]),
                "lexical_score": round(
                    float(lexical_scores[index]), 6
                ),
                "dense_score": round(
                    float(dense_scores[index]), 6
                ),
                "combined_score": round(
                    float(combined_scores[index]), 6
                ),
            })

        return results


def create_runbook_service():
    service = RunbookService()
    service.load()
    return service
