import argparse
import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.models import MODELS, create_pipeline, create_buggy_preprocessor
from src.prepare import PROJECT_ROOT, DATA_PATH, EVAL_PATH, check_hash, load_data, load_eval
from src.schemas import WineRequest

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix

import mlflow
import mlflow.sklearn

import platform
import subprocess

import numpy as np
import sklearn

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

CV_SPLITS = 5
RANDOM_STATE = 42
EXPERIMENT_NAME = "wine"


def setup_mlflow():
    mlflow.set_tracking_uri(
        f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    )

    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=(PROJECT_ROOT / "mlartifacts").as_uri()
        )

    return mlflow.set_experiment(EXPERIMENT_NAME)

def get_params(variant):
    config = MODELS[variant]

    return {
        "model_type": config["classifier"].__name__,
        **config["params"],
        "features": config["features"],
        "n_features": len(config["features"]),
        "scaler": "StandardScaler" if config["scale"] else "passthrough",
        "cv_method": "StratifiedKFold",
        "cv_splits": CV_SPLITS,
        "cv_shuffle": True,
        "cv_random_state": RANDOM_STATE,
        "split_random_state": 42
    }

def get_git_commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True
    ).strip()

def get_tags(variant, prepared):
    return {
        "project": EXPERIMENT_NAME,
        "model_variant": variant,
        "git_commit": get_git_commit(),
        "data_version": prepared["data_hash"],
        "eval_version": "v1",
        "eval_hash": prepared["eval_hash"],
        "preprocessing_version": MODELS[variant].get("preprocessing_version", "v1"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "mlflow_version": mlflow.__version__,
        "source": "cli"
    }

def load_prepare(run_dir):
    with open(run_dir / "prepare.json", encoding="utf-8") as f:
        prepared = json.load(f)

    check_hash(DATA_PATH, prepared["data_hash"])
    check_hash(EVAL_PATH, prepared["eval_hash"])

    return prepared

def validate_inputs(eval_cases):
    valid_inputs = {}
    rejected_ids = []

    for case in eval_cases:
        try:
            request = WineRequest.model_validate(case["input"])
            valid_inputs[case["id"]] = request.model_dump()
        except ValidationError:
            rejected_ids.append(case["id"])

    X_eval = pd.DataFrame.from_dict(valid_inputs, orient="index")

    return X_eval, rejected_ids

def restore_data(prepared):
    df = load_data()
    df.index = df.index + 1

    train_ids = prepared["train_ids"]
    test_ids = prepared["test_ids"]

    if sorted(train_ids + test_ids) != df.index.tolist():
        raise ValueError("Invalid dataset split")

    X_train = df.loc[train_ids].drop(columns="target")
    y_train = df.loc[train_ids, "target"]
    y_eval = df.loc[test_ids, "target"]

    return X_train, y_train, y_eval

def train_and_evaluate(model, X_train, y_train, X_eval, y_eval, variant):
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    y_pred_cv = cross_val_predict(model, X_train, y_train, cv=cv)

    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)

    if variant == "candidate_bug":
        model.set_params(
            preprocessor=create_buggy_preprocessor(X_train)
        )

    y_pred_eval = model.predict(X_eval)

    metrics = {
        "accuracy_train": accuracy_score(y_train, y_pred_train),
        "accuracy_test": accuracy_score(y_eval, y_pred_eval),
        "accuracy_cv": accuracy_score(y_train, y_pred_cv),
        "correct_predictions": int((y_eval == y_pred_eval).sum())
    }

    cm = confusion_matrix(y_eval, y_pred_eval, labels=[1, 2, 3])

    return metrics, cm, y_pred_eval, y_pred_cv

def log_artifacts(cm, y_eval, y_pred_eval, y_train, y_pred_cv, rejected_ids):
    fig, ax = plt.subplots(figsize=(6, 5))

    display_cm = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[1, 2, 3]
    )

    display_cm.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)

    predictions = pd.DataFrame({
        "id": y_eval.index,
        "actual": y_eval.to_numpy(),
        "predicted": y_pred_eval
    })

    mlflow.log_text(
        predictions.to_csv(index=False),
        "predictions.csv"
    )

    cv_predictions = pd.DataFrame({
        "id": y_train.index,
        "actual": y_train.to_numpy(),
        "predicted": y_pred_cv
    })

    mlflow.log_text(
        cv_predictions.to_csv(index=False),
        "cv_predictions.csv"
    )

    mlflow.log_dict(
        {"rejected_ids": rejected_ids},
        "rejected_ids.json"
    )

def run_experiment(variant, prepared, X_train, y_train,
                   X_eval, y_eval, rejected_ids):

    model = create_pipeline(variant)

    with mlflow.start_run(run_name=variant) as run:
        params = get_params(variant)
        tags = get_tags(variant, prepared)

        mlflow.log_params(params)
        mlflow.set_tags(tags)

        metrics, cm, y_pred_eval, y_pred_cv = train_and_evaluate(
            model, X_train, y_train, X_eval, y_eval, variant
        )

        mlflow.log_metrics(metrics)

        log_artifacts(
            cm, y_eval, y_pred_eval, y_train, y_pred_cv, rejected_ids
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train.head(1)
        )

        result = {
            "variant": variant,
            "preprocessing_version": tags["preprocessing_version"],
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "git_commit": tags["git_commit"],
            "data_hash": prepared["data_hash"],
            "eval_hash": prepared["eval_hash"],
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "eval_ids": y_eval.index.tolist(),
            "predictions": y_pred_eval.tolist(),
            "rejected_ids": rejected_ids
        }

        return result

def save_results(run_dir, result):
    filename = f"{result['variant']}.json"

    with open(run_dir / filename, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=list(MODELS),
        required=True
    )
    args = parser.parse_args()

    prepared = load_prepare(args.run_dir)
    eval_cases = load_eval()

    X_eval, rejected_ids = validate_inputs(eval_cases)

    if X_eval.index.tolist() != prepared["test_ids"]:
        raise ValueError("Test IDs mismatch")

    X_train, y_train, y_eval = restore_data(prepared)

    setup_mlflow()

    result = run_experiment(
        args.variant,
        prepared,
        X_train,
        y_train,
        X_eval,
        y_eval,
        rejected_ids
    )

    save_results(args.run_dir, result)

    print("Model:", result["variant"])
    print("Run ID:", result["run_id"])
    print("Model URI:", result["model_uri"])
    print("Metrics:", result["metrics"])
    print("Rejected IDs:", result["rejected_ids"])