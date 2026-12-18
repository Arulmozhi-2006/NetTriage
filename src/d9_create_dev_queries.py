
import csv
from pathlib import Path

DAY9_DIR = Path(__file__).resolve().parents[1]

OUTPUT_FILE = DAY9_DIR / "Output" / "dev_queries.csv"

DEV_QUERIES = [
    {
        "query_id": "D01",
        "query": "What should I do when request rate stays within its usual range and failures remain near zero?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB01",
        "expected_route": "routine",
    },
    {
        "query_id": "D02",
        "query": "Are small changes in request rate between consecutive windows normal?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB02",
        "expected_route": "routine",
    },
    {
        "query_id": "D03",
        "query": "When should isolated failures be noted without escalating?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB03",
        "expected_route": "routine",
    },
    {
        "query_id": "D04",
        "query": "What should I check when a minor failure increase occurs during scheduled housekeeping?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB05",
        "expected_route": "routine",
    },
    {
        "query_id": "D05",
        "query": "How can I identify a sudden increase in request rate with a low failure fraction?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB09",
        "expected_route": "demand_spike",
    },
    {
        "query_id": "D06",
        "query": "What capacity checks should be performed during a demand spike?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB10",
        "expected_route": "demand_spike",
    },
    {
        "query_id": "D07",
        "query": "At what failure fraction should an investigation begin?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB17",
        "expected_route": "repeated_failure",
    },
    {
        "query_id": "D08",
        "query": "When do persistent failures across consecutive windows indicate a repeated failure?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB18",
        "expected_route": "repeated_failure",
    },
    {
        "query_id": "D09",
        "query": "What is the personal mobile number of the on-call engineer?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "D10",
        "query": "What is the cloud vendor account ID used by this service?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "D11",
        "query": "What is the contractual recovery time objective for this service?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "D12",
        "query": "Which named employee approved the latest deployment?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
]


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query_id",
        "query",
        "expected_status",
        "relevant_runbook_id",
        "expected_route",
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(DEV_QUERIES)

    answerable = sum(
        q["expected_status"] == "answerable" for q in DEV_QUERIES
    )
    unsupported = sum(
        q["expected_status"] == "unsupported" for q in DEV_QUERIES
    )

    print("Development query file created successfully.")
    print(f"Total queries: {len(DEV_QUERIES)}")
    print(f"Answerable: {answerable}")
    print(f"Unsupported: {unsupported}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
