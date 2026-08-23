#!/bin/bash
# patch matcha/utils/__init__.py: 注释掉 instantiators (推理不需要 lightning/hydra)
set -x
F=/tmp/cosyvoice_rocm/third_party/Matcha-TTS/matcha/utils/__init__.py
cp "$F" "$F.bak"
# 把 instantiators 行注释
sed -i 's/^from matcha.utils.instantiators import instantiate_callbacks, instantiate_loggers/# from matcha.utils.instantiators import instantiate_callbacks, instantiate_loggers  # patched: inference only/' "$F"
echo "=== patched ==="
cat "$F"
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
