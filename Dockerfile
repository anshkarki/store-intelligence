FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    "uvicorn[standard]>=0.24.0" \
    "pydantic>=2.4.0" \
    "sqlalchemy>=2.0.0" \
    aiosqlite>=0.19.0 \
    pandas>=2.0.0 \
    python-dateutil>=2.8.0 \
    httpx>=0.25.0 \
    python-multipart>=0.0.6 \
    structlog>=23.2.0

COPY pipeline/ /pipeline/
COPY app/ /app/
COPY data/ /app/data/

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]