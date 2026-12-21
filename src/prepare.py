from pathlib import Path
import hashlib
import pandas as pd
import json
from collections import Counter
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "wine.csv"
EVAL_PATH = PROJECT_ROOT / "eval" / "wine_v1.jsonl"

DATA_HASH = "3c690dfddc7796d9a575095ffca64fbbd71bfd562a307c0ce69cfcff416aff2d"
EVAL_HASH = "ff3598520c4635f62b82f92cc2b1cf2a92ef88665a34d8b91675f9ba976b3515"


def check_hash(path, expected_hash):
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(f"Hash mismatch: {path.name}")

def load_data():
    df = pd.read_csv(DATA_PATH)

    if df.shape != (178, 14):
        raise ValueError("Unexpected dataset shape")

    if df.isna().any().any():
        raise ValueError("Missing values found")

    if df.duplicated().any():
        raise ValueError("Duplicate rows found")

    if set(df["target"]) != {1, 2, 3}:
        raise ValueError("Unexpected target classes")

    return df

def load_eval():
    with open(EVAL_PATH, encoding="utf-8") as f:
        eval_cases = [json.loads(line) for line in f]

    if len(eval_cases) != 20:
        raise ValueError("Unexpected eval size")

    ids = [case["id"] for case in eval_cases]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate eval IDs")

    categories = Counter(case["category"] for case in eval_cases)

    if categories != {"normal": 16, "boundary": 2, "invalid": 2}:
        raise ValueError("Unexpected eval categories")

    return eval_cases

def validate_eval(df, eval_cases):
    for case in eval_cases:
        if case["category"] == "invalid":
            continue

        case_id = case["id"]
        row = df.loc[case_id - 1]

        if row.drop("target").to_dict() != case["input"]:
            raise ValueError(f"Feature mismatch: ID {case_id}")

        if row["target"] != case["expected"]:
            raise ValueError(f"Target mismatch: ID {case_id}")

def split_data(df, eval_cases):
    test_indices = [
        case["id"] - 1
        for case in eval_cases
        if case["category"] != "invalid"
    ]

    X = df.drop(columns="target")
    y = df["target"]

    X_train = X.drop(index=test_indices)
    X_test = X.loc[test_indices]

    y_train = y.drop(index=test_indices)
    y_test = y.loc[test_indices]

    return X_train, X_test, y_train, y_test

def save_prepare(run_dir, X_train, X_test):
    run_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "data_hash": DATA_HASH,
        "eval_hash": EVAL_HASH,
        "train_ids": (X_train.index + 1).tolist(),
        "test_ids": (X_test.index + 1).tolist()
    }

    with open(run_dir / "prepare.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    check_hash(DATA_PATH, DATA_HASH)
    check_hash(EVAL_PATH, EVAL_HASH)

    print("Data integrity check passed")

    df = load_data()

    print("Dataset shape:", df.shape)
    print("Dataset validation passed")

    eval_cases = load_eval()

    print("Eval size:", len(eval_cases))
    print("Eval validation passed")

    validate_eval(df, eval_cases)

    print("Eval matches the original dataset")

    X_train, X_test, y_train, y_test = split_data(df, eval_cases)

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    save_prepare(args.run_dir, X_train, X_test)

    print("Preparation results saved")