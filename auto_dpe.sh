#!/bin/bash

set -e

if [ $# -eq 0 ]; then
    echo "Usage: $0 <model_path>"
    exit 1
fi

MODEL_PATH="$1"
MODEL_NAME=$(basename "$MODEL_PATH")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="dpe_auto_${MODEL_NAME}_${TIMESTAMP}"

echo "==============================================="
echo "DPE Auto Configuration for: $MODEL_NAME"
echo "Output: $OUTPUT_DIR"
echo "==============================================="

mkdir -p "$OUTPUT_DIR"

# Clone DPE repo if not exists
if [ ! -d "DPE" ]; then
    git clone https://github.com/LuLuLuyi/DPE.git
fi

# Setup Python environment
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install -q transformers==4.47.0 torch accelerate sentencepiece protobuf pyyaml numpy scipy tqdm
pip install -q flash-attn --no-build-isolation 2>/dev/null || true

# Run the complete DPE pipeline
python3 auto_dpe_pipeline.py "$MODEL_PATH" "$OUTPUT_DIR"

echo "==============================================="
echo "Complete! Results in: $OUTPUT_DIR"
echo "DPE Config: $OUTPUT_DIR/dpe_config.yaml"