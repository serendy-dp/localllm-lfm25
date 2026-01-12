#!/bin/bash
set -e

echo "=== LFM 2.5 API Setup ==="

if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "Installing dependencies..."
uv sync

MODELS_DIR="models"
MODEL_FILE="$MODELS_DIR/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"

if [ ! -f "$MODEL_FILE" ]; then
    echo "Downloading model..."
    mkdir -p "$MODELS_DIR"
    uv run lfm-download -q Q4_K_M -o "$MODELS_DIR"
else
    echo "Model already exists: $MODEL_FILE"
fi

echo ""
echo "=== Setup Complete ==="
echo "Run: uv run lfm-server"
