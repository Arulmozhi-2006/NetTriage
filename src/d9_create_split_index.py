
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter, defaultdict

DAY9_DIR = Path(__file__).resolve().parents[1]

SPLIT_FILE = DAY9_DIR / "Output" / "split_ids.csv"
DEV_FILE = DAY9_DIR / "Output" / "dev_queries.csv"
TEST_FILE = DAY9_DIR / "Sealed" / "test_queries.csv"
WINDOWS_FILE = DAY9_DIR / "Data" / "d8_windows.csv"
LABELS_FILE = DAY9_DIR / "Data" / "d8_run_labels.csv"
CARDS_FILE = DAY9_DIR / "Data" / "d8_runbook_cards.csv"

INDEX_FILE = DAY9_DIR / "Output" / "split_index.json"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    required_files = [
        SPLIT_FILE,
        DEV_FILE,
        TEST_FILE,
        WINDOWS_FILE,
        LABELS_FILE,
        CARDS_FILE,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    splits = read_csv(SPLIT_FILE)
    dev_queries = read_csv(DEV_FILE)
    test_queries = read_csv(TEST_FILE)
    windows = read_csv(WINDOWS_FILE)
    labels = read_csv(LABELS_FILE)
    cards = read_csv(CARDS_FILE)

    # Verify split records correspond to source windows.
    source_keys = {
        (row["run_id"], row["window_id"])
        for row in windows
    }

    split_keys = {
        (row["run_id"], row["window_id"])
        for row in splits
    }

    if len(split_keys) != len(splits):
        raise ValueError("Duplicate run/window entries in split file")

    if source_keys != split_keys:
        raise ValueError("Split records do not match source windows")

    # Verify run isolation.
    runs_by_split = defaultdict(set)

    for row in splits:
        runs_by_split[row["split"]].add(row["run_id"])

    split_names = ["train", "development", "sealed_test"]

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            if not runs_by_split[first].isdisjoint(
                runs_by_split[second]
            ):
                raise ValueError(
                    f"Run leakage between {first} and {second}"
                )

    # Calculate counts.
    split_counts = {}

    for split_name in split_names:
        rows = [
            row for row in splits
            if row["split"] == split_name
        ]

        split_counts[split_name] = {
            "run_count": len(runs_by_split[split_name]),
            "window_count": len(rows),
            "class_counts": dict(
                sorted(Counter(
                    row["queue_label"] for row in rows
                ).items())
            ),
        }

    # Validate query sets.
    card_routes = {
        row["runbook_id"]: row["route"]
        for row in cards
    }

    def validate_queries(queries, expected_name):
        if len(queries) != 12:
            raise ValueError(
                f"{expected_name} must contain 12 queries"
            )

        answerable = [
            row for row in queries
            if row["expected_status"] == "answerable"
        ]

        unsupported = [
            row for row in queries
            if row["expected_status"] == "unsupported"
        ]

        if len(answerable) != 8 or len(unsupported) != 4:
            raise ValueError(
                f"{expected_name} must have 8 answerable "
                "and 4 unsupported queries"
            )

        for row in answerable:
            runbook_id = row["relevant_runbook_id"]

            if runbook_id not in card_routes:
                raise ValueError(
                    f"Unknown runbook ID: {runbook_id}"
                )

            if card_routes[runbook_id] != row["expected_route"]:
                raise ValueError(
                    f"Incorrect route for query {row['query_id']}"
                )

        for row in unsupported:
            if row["relevant_runbook_id"] or row["expected_route"]:
                raise ValueError(
                    f"Unsupported query {row['query_id']} "
                    "must not have an expected runbook or route"
                )

        return {
            "total": len(queries),
            "answerable": len(answerable),
            "unsupported": len(unsupported),
        }

    dev_counts = validate_queries(
        dev_queries, "Development queries"
    )

    test_counts = validate_queries(
        test_queries, "Sealed test queries"
    )

    dev_ids = {row["query_id"] for row in dev_queries}
    test_ids = {row["query_id"] for row in test_queries}

    if not dev_ids.isdisjoint(test_ids):
        raise ValueError("Development and test query IDs overlap")

    # Build file checksums.
    tracked_files = [
        WINDOWS_FILE,
        LABELS_FILE,
        CARDS_FILE,
        SPLIT_FILE,
        DEV_FILE,
        TEST_FILE,
    ]

    checksums = {
        str(path.relative_to(DAY9_DIR)): sha256_file(path)
        for path in tracked_files
    }

    index = {
        "project": "Network Operations Alert Triage",
        "task": "Day 9 - Scenario Splits and Evidence Indexes",
        "split_method": "Group-based run isolation",
        "group_column": "run_id",
        "source_window_file": "Data/d8_windows.csv",
        "label_source_file": "Data/d8_run_labels.csv",
        "split_file": "Output/split_ids.csv",
        "development_queries": "Output/dev_queries.csv",
        "sealed_test_queries": "Sealed/test_queries.csv",
        "total_windows": len(splits),
        "total_runs": len({
            row["run_id"] for row in splits
        }),
        "split_counts": split_counts,
        "query_counts": {
            "development": dev_counts,
            "sealed_test": test_counts,
        },
        "validation": {
            "source_window_matching": "PASS",
            "run_isolation": "PASS",
            "development_test_id_separation": "PASS",
            "runbook_reference_validation": "PASS",
        },
        "checksums_sha256": checksums,
    }

    with INDEX_FILE.open("w", encoding="utf-8") as file:
        json.dump(index, file, indent=4)

    print("Split index created successfully.")
    print(f"Total runs: {index['total_runs']}")
    print(f"Total windows: {index['total_windows']}")
    print("Run isolation: PASS")
    print("Query validation: PASS")
    print("SHA-256 checksums generated.")
    print(f"Saved to: {INDEX_FILE}")


if __name__ == "__main__":
    main()
