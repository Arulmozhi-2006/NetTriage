
import csv
from pathlib import Path
from collections import Counter, defaultdict

DAY9_DIR = Path(__file__).resolve().parents[1]

WINDOWS_FILE = DAY9_DIR / "Data" / "d8_windows.csv"
LABELS_FILE = DAY9_DIR / "Data" / "d8_run_labels.csv"
OUTPUT_FILE = DAY9_DIR / "Output" / "split_ids.csv"

# Keep every window from a run in the same split.
SPLIT_GROUPS = {
    "train": (
        list(range(1, 7))
        + list(range(11, 17))
        + list(range(21, 27))
    ),
    "development": (
        list(range(7, 9))
        + list(range(17, 19))
        + list(range(27, 29))
    ),
    "sealed_test": (
        list(range(9, 11))
        + list(range(19, 21))
        + list(range(29, 31))
    ),
}


def load_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def main():
    windows = load_csv(WINDOWS_FILE)
    labels = load_csv(LABELS_FILE)

    # Match labels using run_id and normalized window number.
    label_lookup = {}

    for row in labels:
        run_id = row["run_id"]
        window_id = row["window_id"]
        key = (run_id, window_id)

        if key in label_lookup:
            raise ValueError(f"Duplicate label entry: {key}")

        label_lookup[key] = row["queue_label"]

    split_lookup = {}

    for split_name, run_numbers in SPLIT_GROUPS.items():
        for number in run_numbers:
            run_id = f"RUN{number:03d}"

            if run_id in split_lookup:
                raise ValueError(f"Run assigned more than once: {run_id}")

            split_lookup[run_id] = split_name

    output_rows = []
    seen_windows = set()
    runs_by_split = defaultdict(set)

    for row in windows:
        run_id = row["run_id"]
        window_id = row["window_id"]

        window_number = int(window_id.replace("W", ""))
        label_window_id = f"{run_id}_W{window_number:02d}"
        key = (run_id, label_window_id)

        if key in seen_windows:
            raise ValueError(f"Duplicate window: {key}")
        seen_windows.add(key)

        if run_id not in split_lookup:
            raise ValueError(f"No split assigned for {run_id}")

        if key not in label_lookup:
            raise ValueError(f"No label found for {key}")

        split_name = split_lookup[run_id]
        runs_by_split[split_name].add(run_id)

        output_rows.append({
            "run_id": run_id,
            "window_id": window_id,
            "evidence_id": row["evidence_id"],
            "split": split_name,
            "queue_label": label_lookup[key],
        })

    # Validate expected dataset size and run/window structure.
    if len(output_rows) != 120:
        raise ValueError(f"Expected 120 windows, found {len(output_rows)}")

    if len(runs_by_split["train"]) != 18:
        raise ValueError("Expected 18 training runs")

    if len(runs_by_split["development"]) != 6:
        raise ValueError("Expected 6 development runs")

    if len(runs_by_split["sealed_test"]) != 6:
        raise ValueError("Expected 6 sealed-test runs")

    # Verify run isolation.
    split_names = list(runs_by_split)

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            if not runs_by_split[first].isdisjoint(runs_by_split[second]):
                raise ValueError(f"Run overlap: {first} and {second}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "run_id",
                "window_id",
                "evidence_id",
                "split",
                "queue_label",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("Split file created successfully.")
    print(f"Total windows: {len(output_rows)}")

    for split_name in ("train", "development", "sealed_test"):
        split_rows = [
            row for row in output_rows if row["split"] == split_name
        ]
        print(
            f"{split_name}: "
            f"{len(runs_by_split[split_name])} runs, "
            f"{len(split_rows)} windows"
        )
        print("  Class counts:", dict(Counter(
            row["queue_label"] for row in split_rows
        )))

    print("Run isolation: PASS")


if __name__ == "__main__":
    main()
