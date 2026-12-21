from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.schemas import WineRequest


ALL_FEATURES = list(WineRequest.model_fields)

BASELINE_FEATURES = [
    "flavanoids",
    "color_intensity",
    "proline"
]

LOGREG_PARAMS = {
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 1000
}


MODELS = {
    "baseline": {
        "classifier": LogisticRegression,
        "params": LOGREG_PARAMS,
        "features": BASELINE_FEATURES,
        "scale": True
    },
    "candidate": {
        "classifier": LogisticRegression,
        "params": LOGREG_PARAMS,
        "features": ALL_FEATURES,
        "scale": True
    }
}


def create_pipeline(variant):
    config = MODELS[variant]

    scaler = StandardScaler() if config["scale"] else "passthrough"

    preprocessor = ColumnTransformer([
        ("scaler", scaler, config["features"])
    ])

    classifier = config["classifier"](**config["params"])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return model