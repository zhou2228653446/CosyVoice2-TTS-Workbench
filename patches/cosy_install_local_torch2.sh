#!/bin/bash
# 本地安装 torch wheel + 带 rocm7.2 索引解析 triton-rocm 依赖
set -x
LOG=/tmp/torch_local_install2.log
echo "=== START $(date) ===" > $LOG

echo "=== 1. 本地安装 torch (带 rocm7.2 索引) ===" >> $LOG
pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/rocm7.2 \
    "/mnt/d/Qwen TTS/torch-2.12.1+rocm7.2-cp310-cp310-manylinux_2_28_x86_64.whl" >> $LOG 2>&1
echo "TORCH_RC=$?" >> $LOG

echo "=== 2. 补装 torchaudio 2.11.0 + torchvision 0.27.1 ===" >> $LOG
pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/rocm7.2 \
    torchaudio==2.11.0 torchvision==0.27.1 >> $LOG 2>&1
echo "AUX_RC=$?" >> $LOG

echo "=== 3. 验证 ===" >> $LOG
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
/tmp/cosy_env3/bin/python -c "
import torch, torchaudio, torchvision
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available())
print('dev', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
print('torchaudio', torchaudio.__version__)
print('torchvision', torchvision.__version__)
import triton
from triton._C.libtriton import ir
print('triton', triton.__version__, 'ir OK')
" >> $LOG 2>&1
echo "=== DONE $(date) ===" >> $LOG
