#!/bin/bash

export UV_CACHE_DIR="/goinfre/$USER/.cache/uv"
export UV_PROJECT_ENVIRONMENT="/goinfre/$USER/rag-against-the-machine-venv"
export HF_HOME="/goinfre/$USER/hf-cache"
export UV_LINK_MODE=copy

mkdir -p "$UV_CACHE_DIR" "$HF_HOME"

echo "42 storage environment configured"
echo "UV cache: $UV_CACHE_DIR"
echo "Virtual environment: $UV_PROJECT_ENVIRONMENT"
echo "Hugging Face cache: $HF_HOME"
