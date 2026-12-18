
import json

import d13_inference_pipeline as pipeline


INPUT_PATH = pipeline.ROOT / "Data" / "d15_replay_inputs.jsonl"
OUTPUT_PATH = pipeline.ROOT / "Output" / "d15_replay_results.jsonl"


def main():
    print("Starting Day 15 clean replay...")

    # Load the existing training data and saved model.
    training = pipeline.load_data()
    parameters, _ = pipeline.load_model()

    results = []

    # Process the three selected replay inputs.
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            case_id = record["case_id"]

            validation_result = pipeline.validate_input(record)

            if validation_result:
                result = validation_result
            else:
                result = pipeline.infer_record(
                    record,
                    training,
                    parameters,
                )

            result["case_id"] = case_id
            results.append(result)

            print(
                f"{case_id}: "
                f"{result['status']} - "
                f"{result['review_queue']}"
            )

    # Save replay outputs separately.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\nDay 15 clean replay completed.")
    print("Examples processed:", len(results))
    print("Output saved to:", OUTPUT_PATH)

    print("\nFull results:")
    for result in results:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
