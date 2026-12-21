FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ src/

ARG MODEL_DIR

COPY ${MODEL_DIR}/model.skops /app/model/model.skops
COPY ${MODEL_DIR}/selection.json /app/model/selection.json

ENV MODEL_DIR=/app/model

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]