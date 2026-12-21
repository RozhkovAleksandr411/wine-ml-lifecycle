import argparse
import json
from pathlib import Path

import mlflow

from src.evaluate import setup_mlflow
from src.models import MODELS
from src.prepare import load_eval
from src.validate import load_json, quality_gate


MODEL_NAME = "wine-classifier"


def load_reports(run_dir, variant):
    result = load_json(run_dir / f"{variant}.json")
    decision = load_json(run_dir / f"validation_{variant}.json")

    if result["variant"] != variant or decision["variant"] != variant:
        raise ValueError("Model variant mismatch")

    return result, decision


def verify_reports(reports, prepared, eval_cases):
    if len(reports) == 2:
        first, second = reports[0][0], reports[1][0]

        if first["git_commit"] != second["git_commit"]:
            raise ValueError("Training code version mismatch")

        if first["data_hash"] != second["data_hash"]:
            raise ValueError("Dataset mismatch")

        if first["eval_hash"] != second["eval_hash"]:
            raise ValueError("Evaluation dataset mismatch")

        if first["eval_ids"] != second["eval_ids"]:
            raise ValueError("Evaluation IDs mismatch")

    for result, decision in reports:
        actual_decision = quality_gate(prepared, result, eval_cases)

        if actual_decision != decision:
            raise ValueError("Quality gate decision mismatch")


def select_model(reports):
    approved = [
        result
        for result, decision in reports
        if decision["status"] == "PASS"
    ]

    if not approved:
        raise SystemExit("No models passed the quality gate")

    best_model = max(
        approved,
        key=lambda result: (
            result["metrics"]["correct_predictions"],
            result["metrics"]["accuracy_cv"]
        )
    )

    return best_model


def register_model(best_model):
    model_uri = best_model["model_uri"]
    model_id = model_uri.removeprefix("models:/")

    model = mlflow.get_logged_model(model_id)

    if model.source_run_id != best_model["run_id"]:
        raise ValueError("MLflow model run ID mismatch")

    versions = mlflow.search_model_versions(
        filter_string=f"name = '{MODEL_NAME}'"
    )
    
    for version in versions:
        if version.source == model_uri:
            return version

    return mlflow.register_model(model_uri, MODEL_NAME)


def download_model(run_dir, version):
    model_uri = f"models:/{version.name}/{version.version}/model.skops"

    mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(run_dir)
    )


def save_selection(run_dir, reports, best_model, version):
    selection = {
        "run_ids": {
            result["variant"]: result["run_id"]
            for result, _ in reports
        },
        "selected_variant": best_model["variant"],
        "selected_run_id": best_model["run_id"],
        "model_uri": best_model["model_uri"],
        "model_name": version.name,
        "model_version": version.version
    }

    with open(run_dir / "selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)

    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(MODELS),
        required=True
    )

    args = parser.parse_args()

    if len(args.variants) > 2:
        parser.error("At most two model variants are allowed")

    if len(args.variants) != len(set(args.variants)):
        parser.error("Model variants must be different")

    output_dir = args.output_dir or args.run_dir

    reports = []

    for variant in args.variants:
        result, decision = load_reports(args.run_dir, variant)
        reports.append((result, decision))

        print("Model:", variant)
        print("Run ID:", result["run_id"])
        print("Accuracy:", result["metrics"]["accuracy_test"])
        print("Quality Gate:", decision["status"])
        print()

    prepared = load_json(args.run_dir / "prepare.json")
    eval_cases = load_eval()

    verify_reports(reports, prepared, eval_cases)

    print("Reports verified")

    best_model = select_model(reports)

    print("Selected model:", best_model["variant"])
    print("Selected Run ID:", best_model["run_id"])
    print("Selected Model URI:", best_model["model_uri"])

    setup_mlflow()

    version = register_model(best_model)

    print("Registered model:", version.name)
    print("Model version:", version.version)

    output_dir.mkdir(parents=True, exist_ok=True)

    download_model(output_dir, version)
    print("Model downloaded")

    save_selection(output_dir, reports, best_model, version)
    print("Selection saved")