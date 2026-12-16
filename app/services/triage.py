
import sys
from pathlib import Path

# Locate the repository root.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

# Make the existing Day 13 pipeline importable.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import d13_inference_pipeline as pipeline


class TriageService:
    """Application service for network alert triage."""

    def __init__(self):
        self.training = None
        self.parameters = None
        self.settings = None

    def load(self):
        """Load the existing training data and saved model."""
        self.training = pipeline.load_data()
        self.parameters, self.settings = pipeline.load_model()

    def is_loaded(self):
        return self.training is not None and self.parameters is not None

    def analyze(self, record):
        """Validate and classify one alert."""
        if not self.is_loaded():
            raise RuntimeError("Triage model has not been loaded.")

        validation = pipeline.validate_input(record)

        if validation:
            return validation

        try:
            result = pipeline.infer_record(
                record,
                self.training,
                self.parameters,
            )
            return result

        except (ValueError, TypeError, KeyError) as exc:
            return {
                "evidence_id": record.get("evidence_id"),
                "status": "invalid_input",
                "review_queue": "Needs Review",
                "confidence": None,
                "supporting_alert_ids": [],
                "missing_fields": [],
                "review_reason": str(exc),
            }


def create_triage_service():
    """Create and initialize the triage service."""
    service = TriageService()
    service.load()
    return service
