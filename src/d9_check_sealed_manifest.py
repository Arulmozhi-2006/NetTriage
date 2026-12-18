
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

DAY9_DIR = Path(__file__).resolve().parents[1]

TEST_FILE = DAY9_DIR / "Sealed" / "test_queries.csv"
INDEX_FILE = DAY9_DIR / "Output" / "split_index.json"
MANIFEST_FILE = DAY9_DIR / "Sealed" / "sealed_manifest.json"

ANSWER_KEY_FIELDS = [
    "query_id",
    "expected_status",
    "relevant_runbook_id",
    "expected_route",
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    with TEST_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        queries = list(csv.DictReader(file))

    with INDEX_FILE.open("r", encoding="utf-8") as file:
        split_index = json.load(file)

    # Validate query structure.
    query_ids = [row["query_id"] for row in queries]

    if len(queries) != 12:
        raise ValueError("Expected exactly 12 sealed queries.")

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate sealed query IDs found.")

    status_counts = Counter(
        row["expected_status"] for row in queries
    )

    if status_counts != {"answerable": 8, "unsupported": 4}:
        raise ValueError(
            f"Unexpected sealed query distribution: {dict(status_counts)}"
        )

    # Hash the complete sealed file.
    sealed_file_digest = sha256_file(TEST_FILE)

    # Hash only the answer-key fields in a stable order.
    answer_key = [
        {
            field: row[field]
            for field in ANSWER_KEY_FIELDS
        }
        for row in sorted(queries, key=lambda row: row["query_id"])
    ]

    canonical_key = json.dumps(
        answer_key,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    answer_key_digest = hashlib.sha256(
        canonical_key
    ).hexdigest()

    # Compare the sealed file digest with split_index.json.
    indexed_checksums = {
        key.replace("\\", "/"): value
        for key, value in split_index["checksums_sha256"].items()
    }

    expected_digest = indexed_checksums.get(
        "Sealed/test_queries.csv"
    )

    if expected_digest != sealed_file_digest:
        raise ValueError(
            "Sealed file checksum does not match split_index.json."
        )

    manifest = {
        "project": "Network Operations Alert Triage",
        "task": "Day 9 - Task 4: Sealed Judgments",
        "sealed_file": "Sealed/test_queries.csv",
        "query_count": len(queries),
        "status_counts": dict(sorted(status_counts.items())),
        "sealed_file_sha256": sealed_file_digest,
        "answer_key_sha256": answer_key_digest,
        "answer_key_fields": ANSWER_KEY_FIELDS,
        "answer_key_contents_included": False,
        "validation": {
            "query_count": "PASS",
            "unique_query_ids": "PASS",
            "answerable_unsupported_counts": "PASS",
            "split_index_checksum_match": "PASS",
            "answer_key_digest_generated": "PASS",
        },
    }

    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)

    with MANIFEST_FILE.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("Sealed manifest created and checked successfully.")
    print(f"Sealed queries: {len(queries)}")
    print(f"Answerable: {status_counts['answerable']}")
    print(f"Unsupported: {status_counts['unsupported']}")
    print("Split index checksum match: PASS")
    print("Answer key contents included: NO")
    print(f"Saved to: {MANIFEST_FILE}")


if __name__ == "__main__":
    main()
