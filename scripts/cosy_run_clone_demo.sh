#!/bin/bash
# 完整链路演示：长参考生成 → 克隆音色 + 多情绪
set -e
COSY_ROOT="${COSY_ROOT:-/tmp/cosyvoice_rocm}"
VENV_PY="${VENV_PY:-/tmp/cosy_env3/bin/python}"
export COSY_MODEL="${COSY_MODEL:-/tmp/cosy_model}"
export COSY_REF="${COSY_REF:-/mnt/d/Qwen TTS/output}"
export COSY_OUT="${COSY_OUT:-/mnt/d/Qwen TTS/cosy_out}"

export HSA_ENABLE_DXG_DETECTION=1
export HIP_VISIBLE_DEVICES=0
export PYTHONPATH="$COSY_ROOT:$COSY_ROOT/third_party/Matcha-TTS"

LOG="$COSY_OUT/run_clone_demo.log"
mkdir -p "$COSY_OUT"
echo "=== RUN START $(date) ===" >> "$LOG"
cd "$COSY_ROOT"
"$VENV_PY" "/mnt/d/Qwen TTS/cosy_clone_demo.py" >> "$LOG" 2>&1
echo "=== RUN END rc=$? $(date) ===" >> "$LOG"
