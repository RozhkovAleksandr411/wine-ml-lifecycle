import argparse
import json
from pathlib import Path

from src.models import MODELS

from src.prepare import DATA_HASH, EVAL_HASH, load_eval


MIN_CORRECT = 15
EXPECTED_VALID = 18
EXPECTED_INVALID = 2


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def check_completeness(prepared, result, eval_cases):
    eval_ids = result["eval_ids"]
    rejected_ids = result["rejected_ids"]
    predictions = result["predictions"]

    expected_rejected = [
        case["id"]
        for case in eval_cases
        if case["category"] == "invalid"
    ]

    return (
        len(eval_ids) == EXPECTED_VALID
        and len(predictions) == EXPECTED_VALID
        and len(rejected_ids) == EXPECTED_INVALID
        and eval_ids == prepared["test_ids"]
        and sorted(rejected_ids) == sorted(expected_rejected)
        and set(eval_ids + rejected_ids) == {case["id"] for case in eval_cases}
    )

def check_versions(prepared, result):
    return (
        prepared["data_hash"] == result["data_hash"] == DATA_HASH
        and prepared["eval_hash"] == result["eval_hash"] == EVAL_HASH
    )

def quality_gate(prepared, result, eval_cases):
    complete = check_completeness(prepared, result, eval_cases)
    versions_match = check_versions(prepared, result)

    correct = result["metrics"]["correct_predictions"]

    reasons = []

    if complete:
        expected = {
            case["id"]: case["expected"]
            for case in eval_cases
            if case["category"] != "invalid"
        }

        actual_correct = sum(
            prediction == expected[case_id]
            for case_id, prediction in zip(
                result["eval_ids"], result["predictions"]
            )
        )

        if actual_correct != correct:
            reasons.append("Prediction count mismatch")

    if not complete:
        reasons.append("Incomplete evaluation dataset")

    if not versions_match:
        reasons.append("Data version mismatch")

    if correct < MIN_CORRECT:
        reasons.append("Accuracy below threshold")

    return {
        "variant": result["variant"],
        "run_id": result["run_id"],
        "model_uri": result["model_uri"],
        "correct_predictions": correct,
        "min_correct": MIN_CORRECT,
        "rejected_ids": result["rejected_ids"],
        "eval_complete": complete,
        "versions_match": versions_match,
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", type=Path, required=True)

    parser.add_argument(
        "--variant",
        choices=list(MODELS),
        required=True
    )

    args = parser.parse_args()

    prepared = load_json(args.run_dir / "prepare.json")
    result = load_json(args.run_dir / f"{args.variant}.json")

    eval_cases = load_eval()

    decision = quality_gate(prepared, result, eval_cases)

    print(json.dumps(decision, indent=4))

    filename = f"validation_{args.variant}.json"

    with open(args.run_dir / filename, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=4)

    if decision["status"] == "FAIL":
        raise SystemExit(1)

