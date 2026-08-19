FROM python:3.11-slim

WORKDIR /app

# System deps for xgboost / scientific stack
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the champion model at build time if it isn't already baked into the
# image/checkout. This makes `docker compose up --build` work from a clean
# clone with zero manual steps.
RUN if [ ! -f models/model.joblib ]; then python train_model.py; fi

EXPOSE 8000

ENV MODEL_PATH=models/model.joblib \
    MODEL_CARD_PATH=models/model_card.json \
    LOG_DIR=logs

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
