#!/bin/bash
# 启动 CosyVoice2 多情绪配音工作台（WebUI）
# 前置要求: 已完成环境部署（见 README），模型已下载
set -e

# ===== 可配置路径（按需修改或设置环境变量）=====
# WSL 内 CosyVoice-ROCm 仓库路径
COSY_ROOT="${COSY_ROOT:-/tmp/cosyvoice_rocm}"
# venv python
VENV_PY="${VENV_PY:-/tmp/cosy_env3/bin/python}"
# 模型目录
export COSY_MODEL="${COSY_MODEL:-/tmp/cosy_model}"
# 输出目录（Windows 侧挂载）
export COSY_OUT="${COSY_OUT:-/mnt/d/Qwen TTS/cosy_out}"
# WebUI 端口
PORT="${PORT:-7863}"

# ===== ROCm GPU 环境（AMD RX 9070 XT / WSL2 必需）=====
export HSA_ENABLE_DXG_DETECTION=1
export HIP_VISIBLE_DEVICES=0
export PYTHONPATH="$COSY_ROOT:$COSY_ROOT/third_party/Matcha-TTS"

LOG="$COSY_OUT/webui.log"
mkdir -p "$COSY_OUT"
echo "=== WEBUI START $(date) ===" >> "$LOG"
cd "$COSY_ROOT"
"$VENV_PY" "/mnt/d/Qwen TTS/cosy_webui.py" --port "$PORT" --server_name 0.0.0.0 >> "$LOG" 2>&1
echo "=== WEBUI EXIT rc=$? $(date) ===" >> "$LOG"
