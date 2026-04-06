#!/bin/bash
# Chạy benchmark qua đêm — kết quả lưu vào results/ + log vào overnight.log

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$SCRIPT_DIR/overnight.log"

echo "========================================"  | tee "$LOG"
echo "Started: $(date)"                          | tee -a "$LOG"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)" | tee -a "$LOG"
echo "========================================"  | tee -a "$LOG"

conda run -n grad_1 python "$SCRIPT_DIR/run_benchmark.py" 2>&1 | tee -a "$LOG"

echo ""                                          | tee -a "$LOG"
echo "Finished: $(date)"                         | tee -a "$LOG"
