FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt uvicorn[standard]

COPY app/ ./app/
COPY frontend/ ./frontend/
COPY models/iddaw_seg_best.onnx ./models/iddaw_seg_best.onnx
COPY models/pothole_best.onnx ./models/pothole_best.onnx

ENV SEG_MODEL_PATH=/app/models/iddaw_seg_best.onnx
ENV POTHOLE_MODEL_PATH=/app/models/pothole_best.onnx

EXPOSE 7860
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
