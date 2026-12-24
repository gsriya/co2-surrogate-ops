# Model server (FastAPI). The registry folder holds the promoted model and its config (run pipeline.py first).
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt uvicorn
COPY co2ops ./co2ops
COPY registry ./registry
ENV CO2_REGISTRY=/app/registry
EXPOSE 8000
CMD ["uvicorn", "co2ops.serve:app", "--host", "0.0.0.0", "--port", "8000"]
