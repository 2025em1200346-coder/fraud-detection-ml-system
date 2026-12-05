FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY serving/ ./serving/
COPY artifacts/model_pipeline.joblib ./artifacts/model_pipeline.joblib
COPY artifacts/model_metadata.json ./artifacts/model_metadata.json

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
