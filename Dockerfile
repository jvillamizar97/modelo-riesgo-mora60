FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080

COPY requirements-serving.txt .

RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src ./src
COPY app ./app

COPY artifacts/model.joblib ./artifacts/model.joblib
COPY artifacts/metadata.json ./artifacts/metadata.json

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]