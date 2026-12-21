import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import skops.io as sio

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.schemas import WineRequest
from src.validate import load_json


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("wine_service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.environ["MODEL_DIR"])

    app.state.model = sio.load(model_dir / "model.skops")
    app.state.selection = load_json(model_dir / "selection.json")

    yield


app = FastAPI(
    title="Wine Classification API",
    version="1.0.0",
    lifespan=lifespan
)


class WineResponse(BaseModel):
    prediction: int
    model_version: int
    request_id: str


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = perf_counter()
    request.state.request_id = uuid4().hex

    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    finally:
        record = {
            "request_id": request.state.request_id,
            "method": request.method,
            "endpoint": getattr(request.scope.get("route"), "path", None),
            "status": status_code,
            "model_version": app.state.selection["model_version"],
            "duration_ms": round((perf_counter() - started) * 1000, 3)
        }

        if hasattr(request.state, "prediction"):
            record["prediction"] = request.state.prediction
            record["inference_ms"] = request.state.inference_ms

        logger.info(json.dumps(record))


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid input. Expected 13 numeric wine features.",
            "request_id": request.state.request_id
        }
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    selection = app.state.selection

    return {
        "model_name": selection["model_name"],
        "model_version": selection["model_version"],
        "variant": selection["selected_variant"],
        "run_id": selection["selected_run_id"]
    }


@app.post("/predict", response_model=WineResponse)
def predict(payload: WineRequest, request: Request):
    features = pd.DataFrame([payload.model_dump()])

    started = perf_counter()
    prediction = int(app.state.model.predict(features)[0])
    inference_ms = round((perf_counter() - started) * 1000, 3)

    request.state.prediction = prediction
    request.state.inference_ms = inference_ms

    return WineResponse(
        prediction=prediction,
        model_version=app.state.selection["model_version"],
        request_id=request.state.request_id
    )