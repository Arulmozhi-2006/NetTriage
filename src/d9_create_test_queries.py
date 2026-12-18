
import csv
from pathlib import Path

DAY9_DIR = Path(__file__).resolve().parents[1]

OUTPUT_FILE = DAY9_DIR / "Sealed" / "test_queries.csv"

TEST_QUERIES = [
    {
        "query_id": "T01",
        "query": "What should be checked when request volume drops slightly but failures remain stable?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB04",
        "expected_route": "routine",
    },
    {
        "query_id": "T02",
        "query": "How should each queue's request rate be reviewed during a weekly baseline review?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB06",
        "expected_route": "routine",
    },
    {
        "query_id": "T03",
        "query": "Which basic counter conditions should be checked for valid service window records?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB07",
        "expected_route": "routine",
    },
    {
        "query_id": "T04",
        "query": "What information should be included in a routine closure note?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB08",
        "expected_route": "routine",
    },
    {
        "query_id": "T05",
        "query": "When should additional consumers be added during a sustained demand spike?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB11",
        "expected_route": "demand_spike",
    },
    {
        "query_id": "T06",
        "query": "What can be done to reduce pressure from low-priority clients when latency increases?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB13",
        "expected_route": "demand_spike",
    },
    {
        "query_id": "T07",
        "query": "Which downstream components and dependencies should be inspected during repeated failures?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB20",
        "expected_route": "repeated_failure",
    },
    {
        "query_id": "T08",
        "query": "When should a repeated failure lasting across multiple windows be escalated to the on-call owner?",
        "expected_status": "answerable",
        "relevant_runbook_id": "RB23",
        "expected_route": "repeated_failure",
    },
    {
        "query_id": "T09",
        "query": "What is the hostname of the primary production database?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "T10",
        "query": "What is the external vendor support ticket number for this incident?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "T11",
        "query": "What is the monthly cost of the service worker pool?",
        "expected_status": "unsupported",
        "relevant_runbook_id": "",
        "expected_route": "",
    },
    {
        "query_id": "T12",
        "query": "Which cloud region hosts the disaster recovery environment?",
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
        writer.writerows(TEST_QUERIES)

    answerable = sum(
        q["expected_status"] == "answerable" for q in TEST_QUERIES
    )
    unsupported = sum(
        q["expected_status"] == "unsupported" for q in TEST_QUERIES
    )

    print("Sealed test query file created successfully.")
    print(f"Total queries: {len(TEST_QUERIES)}")
    print(f"Answerable: {answerable}")
    print(f"Unsupported: {unsupported}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
