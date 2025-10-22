FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl && \
    rm -rf /var/lib/apt/lists/*

COPY . /app

RUN pip install -e . --no-build-isolation --no-deps

RUN pip install --upgrade pip && \
    pip install \
        fastapi==0.119.1 \
        uvicorn==0.38.0 \
        transformers==4.57.1 \
        sentence-transformers==3.0.1 \
        torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu \
        tqdm==4.67.1 \
        xxhash==3.6.0 \
        triton==3.5.0 && \
    true

EXPOSE 8001

ENV HOST=0.0.0.0 \
    PORT=8001 

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8001"]