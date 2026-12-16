
import numpy as np
import pandas as pd
import pytest

from app.services.runbooks import (
    RunbookService,
    ABSTENTION_THRESHOLD,
)


class FakeVectorizer:
    def transform(self, queries):
        return np.array([[1.0]])


class FakeModel:
    def encode(self, queries, **kwargs):
        return np.array([[1.0]])


def make_service(monkeypatch, score):
    service = RunbookService.__new__(RunbookService)

    service.cards = pd.DataFrame({
        "runbook_id": ["RB01", "RB02", "RB03"],
        "route": ["Routine", "Demand Spike", "Repeated Failure"],
        "title": ["Baseline", "Spike", "Failure"],
        "signal_features": ["request_rate"] * 3,
        "guidance": ["Monitor", "Check capacity", "Investigate"],
    })

    service.lexical = {
        "vectorizer": FakeVectorizer(),
        "matrix": np.array([[1.0], [0.0], [0.0]]),
    }

    service.dense_embeddings = np.array([
        [1.0], [0.0], [0.0]
    ])

    service.model = FakeModel()

    def fake_cosine_similarity(query, matrix):
        return np.array([[score, 0.0, 0.0]])

    monkeypatch.setattr(
        "app.services.runbooks.cosine_similarity",
        fake_cosine_similarity,
    )

    return service


def test_below_threshold_abstains(monkeypatch):
    service = make_service(monkeypatch, 0.29)

    assert service.search("network query") == []


def test_at_threshold_returns_results(monkeypatch):
    service = make_service(
        monkeypatch, ABSTENTION_THRESHOLD
    )

    results = service.search("network query")

    assert len(results) == 3
    assert results[0]["runbook_id"] == "RB01"


def test_above_threshold_returns_results(monkeypatch):
    service = make_service(monkeypatch, 0.40)

    results = service.search("network query")

    assert len(results) == 3
