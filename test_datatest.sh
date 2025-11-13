#!/bin/bash

# Run PRVQL inference on datatest directory
# This script processes custom test videos with query images

DATATEST_DIR="./datatest"
CONFIG_FILE="./config/val.yaml"

echo "=== PRVQL Datatest Inference ==="
echo "Datatest directory: $DATATEST_DIR"
echo "Config file: $CONFIG_FILE"
echo ""

python inference_predict_datatest.py \
    --cfg $CONFIG_FILE \
    --datatest-dir $DATATEST_DIR

echo ""
echo "=== Inference Complete ==="
echo "Check the output directory for:"
echo "  - inference_cache_datatest/: Prediction results (.pt files)"
echo "  - visualizations/: GIF visualizations with bounding boxes"
