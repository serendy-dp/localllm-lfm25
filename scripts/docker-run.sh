#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

MODELS_DIR="$PROJECT_DIR/models"
MODEL_FILE="$MODELS_DIR/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"

if [ ! -f "$MODEL_FILE" ]; then
    echo "Model not found. Downloading..."
    mkdir -p "$MODELS_DIR"
    
    if command -v uv &> /dev/null; then
        uv run lfm-download -q Q4_K_M -o "$MODELS_DIR"
    else
        pip install huggingface-hub
        python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='LiquidAI/LFM2.5-1.2B-Instruct-GGUF',
    filename='LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
    local_dir='$MODELS_DIR',
    local_dir_use_symlinks=False
)
"
    fi
fi

echo "Building and starting container..."
docker compose up --build -d

echo ""
echo "=== LFM 2.5 API Started ==="
echo "URL: http://localhost:8000"
echo "Health: http://localhost:8000/health"
echo "Docs: http://localhost:8000/docs"
echo ""
echo "Logs: docker compose logs -f"
echo "Stop: docker compose down"
