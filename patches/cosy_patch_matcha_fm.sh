#!/bin/bash
# patch Matcha flow_matching.py: 用标准 logging 替代 matcha.utils.pylogger (推理不需要 lightning)
set -x
F=/tmp/cosyvoice_rocm/third_party/Matcha-TTS/matcha/models/components/flow_matching.py
cp "$F" "$F.bak"
# 替换 import pylogger 行
sed -i 's|^from matcha.utils.pylogger import get_pylogger|import logging  # patched: inference only|' "$F"
# 替换 get_pylogger 调用行
sed -i 's|^log = get_pylogger(__name__)|log = logging.getLogger(__name__)|' "$F"
echo "=== patched head ==="
head -12 "$F"
echo "=== verify import ==="
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
export PYTHONPATH=/tmp/cosyvoice_rocm:/tmp/cosyvoice_rocm/third_party/Matcha-TTS
/tmp/cosy_env3/bin/python -c "
import torch
torch.compiler.disable = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
torch.compile = lambda *a, **k: (a[0] if a else (lambda f: f))
import traceback
try:
    from matcha.models.components.flow_matching import BASECFM
    print('BASECFM import OK')
except Exception:
    traceback.print_exc()
" 2>&1 | tail -20
