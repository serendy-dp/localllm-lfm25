FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml .
COPY lfm25_api/ lfm25_api/

RUN uv pip install --system -e .

RUN CMAKE_ARGS="-DGGML_METAL=OFF" uv pip install --system --force-reinstall llama-cpp-python

EXPOSE 8000

ENV LFM_HOST=0.0.0.0
ENV LFM_PORT=8000
ENV LFM_MODEL_PATH=/models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
ENV LFM_N_GPU_LAYERS=0

CMD ["python", "-m", "lfm25_api.main"]
