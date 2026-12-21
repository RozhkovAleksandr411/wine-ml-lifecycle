from airflow.sdk import DAG, Param
from airflow.providers.standard.operators.bash import BashOperator


with DAG(
    dag_id="wine_pipeline",
    schedule=None,
    catchup=False,
    params={
        "candidate": Param(
            "candidate",
            type="string",
            enum=["candidate", "candidate_bug"]
        )
    },
    default_args={
        "cwd": "/opt/airflow/project",
        "append_env": True,
        "env": {
            "PYTHON_BIN": "/opt/airflow/wine-env/bin/python",
            "RUN_DIR": "artifacts/runs/{{ run_id }}",
            "CANDIDATE": "{{ params.candidate }}"
        }
    }
) as dag:

    prepare = BashOperator(
        task_id="prepare",
        bash_command='$PYTHON_BIN -m src.prepare --run-dir "$RUN_DIR"'
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command="""
            set -e
            $PYTHON_BIN -m src.evaluate --run-dir "$RUN_DIR" --variant baseline
            $PYTHON_BIN -m src.evaluate --run-dir "$RUN_DIR" --variant "$CANDIDATE"
        """
    )

    validate = BashOperator(
        task_id="validate",
        bash_command="""
            set -e
            $PYTHON_BIN -m src.validate --run-dir "$RUN_DIR" --variant baseline
            $PYTHON_BIN -m src.validate --run-dir "$RUN_DIR" --variant "$CANDIDATE"
        """
    )

    publish = BashOperator(
        task_id="publish",
        bash_command=(
            '$PYTHON_BIN -m src.publish --run-dir "$RUN_DIR" '
            '--variants baseline "$CANDIDATE"'
        )
    )

    prepare >> evaluate >> validate >> publish