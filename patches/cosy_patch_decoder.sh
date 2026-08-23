#!/bin/bash
# patch decoder.py: get_activation 本地兜底实现，避免 diffusers→transformers→triton 链路
set -x
F=/tmp/cosyvoice_rocm/third_party/Matcha-TTS/matcha/models/components/decoder.py
cp "$F" "$F.bak"

python3 << 'PYEOF'
import re
p = "/tmp/cosyvoice_rocm/third_party/Matcha-TTS/matcha/models/components/decoder.py"
src = open(p, encoding="utf-8").read()
old = "from diffusers.models.activations import get_activation"
new = (
    "# patched: local get_activation to avoid diffusers->transformers->triton chain\n"
    "import torch.nn as _nn\n"
    "def get_activation(act_fn: str):\n"
    "    _map = {'swish': _nn.SiLU(), 'silu': _nn.SiLU(), 'mish': _nn.Mish(), 'gelu': _nn.GELU(), 'relu': _nn.ReLU()}\n"
    "    key = act_fn.lower()\n"
    "    if key not in _map:\n"
    "        raise ValueError(f'Unsupported activation function: {act_fn}')\n"
    "    return _map[key]"
)
assert old in src, "pattern not found!"
src = src.replace(old, new)
open(p, "w", encoding="utf-8").write(src)
print("patched decoder.py")
PYEOF

echo "=== verify: 无 stub 导入 cosyvoice.flow.flow_matching ==="
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
export PYTHONPATH=/tmp/cosyvoice_rocm:/tmp/cosyvoice_rocm/third_party/Matcha-TTS
/tmp/cosy_env3/bin/python -c "
import traceback
try:
    import cosyvoice.flow.flow_matching as fm
    print('NO-STUB import OK')
except Exception:
    traceback.print_exc()
" 2>&1 | tail -12
