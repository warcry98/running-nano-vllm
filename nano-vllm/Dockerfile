FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl && \
    rm -rf /var/lib/apt/lists/*

COPY . /app

RUN pip install --upgrade pip && \
    pip install \
        fastapi==0.115.0 \
        uvicorn[standard]==0.30.6 \
        transformers==4.44.2 \
        sentence-transformers==3.0.1 \
        torch==2.3.1 --extra-index-url https://download.pytorch.org/whl/cpu && \
    true

EXPOSE 8000

ENV HOST=0.0.0.0 \
    PORT=8001 

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8001"]