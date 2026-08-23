#!/bin/bash
# 清空 matcha/utils/__init__.py 的训练工具 import（推理只需要 audio 子模块）
set -e
F=/tmp/cosyvoice_rocm/third_party/Matcha-TTS/matcha/utils/__init__.py
cp "$F" "$F.bak2"
cat > "$F" << 'EOF'
# patched for inference only: 训练工具(lightning/hydra/omegaconf/gdown)不再导入
# 推理仅使用 matcha.utils.audio 等子模块，通过 from matcha.utils.audio import ... 直接导入
EOF
echo "=== patched ==="
cat "$F"
echo "=== verify ==="
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
export PYTHONPATH=/tmp/cosyvoice_rocm:/tmp/cosyvoice_rocm/third_party/Matcha-TTS
/tmp/cosy_env3/bin/python -c "
import traceback
try:
    from cosyvoice.flow.flow_matching import ConditionalCFM
    print('ConditionalCFM import OK')
    from matcha.utils.audio import mel_spectrogram
    print('mel_spectrogram OK')
except Exception:
    traceback.print_exc()
" 2>&1 | tail -10
