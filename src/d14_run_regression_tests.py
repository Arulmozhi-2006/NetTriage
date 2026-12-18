
from pathlib import Path
import json

import pandas as pd

import d13_inference_pipeline as pipeline


ROOT = Path(__file__).resolve().parents[1]

CASES_PATH = ROOT / "Data" / "d14_regression_cases.csv"
WINDOWS_PATH = ROOT / "Output" / "d8_windows.csv"
OUTPUT_PATH = ROOT / "Output" / "d14_development_results.csv"


def main():
    cases = pd.read_csv(CASES_PATH)
    windows = pd.read_csv(WINDOWS_PATH)

    training = pipeline.load_data()
    parameters, _ = pipeline.load_model()

    records = windows.set_index("evidence_id")

    results = []

    for _, case in cases.iterrows():
        evidence_id = case["evidence_id"]

        if evidence_id not in records.index:
            raise ValueError(f"Record not found: {evidence_id}")

        record = records.loc[evidence_id].to_dict()
        record["evidence_id"] = evidence_id

        validation_result = pipeline.validate_input(record)

        valid_input = validation_result is None

        if validation_result:
            result = validation_result
        else:
            result = pipeline.infer_record(
                record,
                training,
                parameters,
            )

        actual_status = result["status"]
        actual_queue = result["review_queue"]

        expected_status = case["expected_status"]
        expected_queue = case["expected_review_queue"]

        status_pass = actual_status == expected_status

        queue_pass = actual_queue == expected_queue

        unnecessarily_deferred = (
            valid_input and actual_queue == "Needs Review"
        )

        results.append({
            "case_id": case["case_id"],
            "evidence_id": evidence_id,
            "case_type": case["case_type"],
            "valid_input": valid_input,
            "expected_status": expected_status,
            "actual_status": actual_status,
            "actual_review_queue": actual_queue,
            "confidence": result.get("confidence"),
            "missing_fields": json.dumps(
                result.get("missing_fields", [])
            ),
            "review_reason": result.get("review_reason", ""),
            "unnecessarily_deferred": unnecessarily_deferred,
            "passed": status_pass and queue_pass,
        })

        print(
            f"{evidence_id}: "
            f"{'PASS' if status_pass and queue_pass else 'FAIL'}"
        )

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_PATH, index=False)

    valid_count = int(output["valid_input"].sum())

    deferred_count = int(
        output["unnecessarily_deferred"].sum()
    )

    unnecessary_rate = (
        deferred_count / valid_count * 100
        if valid_count else 0
    )

    print("\nDay 14 Regression Results")
    print("-------------------------")
    print("Total cases:", len(output))
    print("Passed:", int(output["passed"].sum()))
    print("Failed:", int((~output["passed"]).sum()))
    print("Valid inputs:", valid_count)
    print("Valid inputs unnecessarily deferred:", deferred_count)
    print(f"Unnecessary review rate: {unnecessary_rate:.2f}%")
    print("Results saved to:", OUTPUT_PATH)

    if not output["passed"].all():
        raise SystemExit("Regression tests failed.")


if __name__ == "__main__":
    main()
