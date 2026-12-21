from src.prepare import DATA_HASH, EVAL_HASH, load_eval
from src.validate import quality_gate


def make_test_data(correct):
    eval_cases = load_eval()

    valid_cases = [
        case for case in eval_cases
        if case["category"] != "invalid"
    ]

    eval_ids = [case["id"] for case in valid_cases]
    predictions = [case["expected"] for case in valid_cases]

    for i in range(correct, len(predictions)):
        predictions[i] = predictions[i] % 3 + 1

    prepared = {
        "data_hash": DATA_HASH,
        "eval_hash": EVAL_HASH,
        "test_ids": eval_ids.copy()
    }

    result = {
        "variant": "test",
        "run_id": "test_run",
        "model_uri": "test_model",
        "data_hash": DATA_HASH,
        "eval_hash": EVAL_HASH,
        "eval_ids": eval_ids,
        "predictions": predictions,
        "rejected_ids": [179, 180],
        "metrics": {
            "correct_predictions": correct
        }
    }

    return prepared, result, eval_cases


def test_threshold_pass():
    prepared, result, eval_cases = make_test_data(15)

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "PASS"
    assert decision["reasons"] == []


def test_threshold_fail():
    prepared, result, eval_cases = make_test_data(14)

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Accuracy below threshold" in decision["reasons"]


def test_missing_rejection():
    prepared, result, eval_cases = make_test_data(18)
    result["rejected_ids"] = [179]

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Incomplete evaluation dataset" in decision["reasons"]


def test_incomplete_eval():
    prepared, result, eval_cases = make_test_data(18)
    result["eval_ids"].pop()
    result["predictions"].pop()

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Incomplete evaluation dataset" in decision["reasons"]


def test_duplicate_ids():
    prepared, result, eval_cases = make_test_data(18)
    result["eval_ids"][0] = result["eval_ids"][1]

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Incomplete evaluation dataset" in decision["reasons"]


def test_data_hash_mismatch():
    prepared, result, eval_cases = make_test_data(18)
    result["data_hash"] = "wrong_hash"

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Data version mismatch" in decision["reasons"]


def test_eval_hash_mismatch():
    prepared, result, eval_cases = make_test_data(18)
    result["eval_hash"] = "wrong_hash"

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Data version mismatch" in decision["reasons"]


def test_prediction_count_mismatch():
    prepared, result, eval_cases = make_test_data(14)
    result["metrics"]["correct_predictions"] = 18

    decision = quality_gate(prepared, result, eval_cases)

    assert decision["status"] == "FAIL"
    assert "Prediction count mismatch" in decision["reasons"]
