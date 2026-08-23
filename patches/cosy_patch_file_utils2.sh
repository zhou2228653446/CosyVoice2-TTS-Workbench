#!/bin/bash
# 升级 patch file_utils.py load_wav: 同时支持 路径 和 tensor 输入
set -e
F=/tmp/cosyvoice_rocm/cosyvoice/utils/file_utils.py
cp "$F" "$F.bak2"
python3 << 'PYEOF'
p = "/tmp/cosyvoice_rocm/cosyvoice/utils/file_utils.py"
src = open(p, encoding="utf-8").read()
old = '''def load_wav(wav, target_sr, min_sr=16000):
    import soundfile as sf
    import numpy as np
    import torchaudio.functional as TAF
    data, sample_rate = sf.read(wav, dtype="float32")
    if data.ndim == 1:
        speech = torch.from_numpy(data).unsqueeze(0)
    else:
        speech = torch.from_numpy(data.T)
    speech = speech.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        assert sample_rate >= min_sr, 'wav sample rate {} must be greater than {}'.format(sample_rate, target_sr)
        speech = TAF.resample(speech, sample_rate, target_sr)
    return speech'''
new = '''def load_wav(wav, target_sr, min_sr=16000):
    import torch as _torch
    import soundfile as sf
    import numpy as np
    import torchaudio.functional as TAF
    if isinstance(wav, _torch.Tensor):
        # 输入已是 tensor: 直接当作 16k 单声道波形 (CosyVoice 内部传 tensor 的约定)
        speech = wav
        sample_rate = target_sr
        if speech.dim() == 1:
            speech = speech.unsqueeze(0)
    else:
        data, sample_rate = sf.read(wav, dtype="float32")
        if data.ndim == 1:
            speech = _torch.from_numpy(data).unsqueeze(0)
        else:
            speech = _torch.from_numpy(data.T)
        speech = speech.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        assert sample_rate >= min_sr, 'wav sample rate {} must be greater than {}'.format(sample_rate, target_sr)
        speech = TAF.resample(speech, sample_rate, target_sr)
    return speech'''
assert old in src, "load_wav v2 pattern not found!"
src = src.replace(old, new)
open(p, "w", encoding="utf-8").write(src)
print("patched file_utils.py load_wav v2 (path+tensor)")
PYEOF
echo "=== verify ==="
export HSA_ENABLE_DXG_DETECTION=1 HIP_VISIBLE_DEVICES=0
export PYTHONPATH=/tmp/cosyvoice_rocm:/tmp/cosyvoice_rocm/third_party/Matcha-TTS
/tmp/cosy_env3/bin/python -c "
import torch
from cosyvoice.utils.file_utils import load_wav
# 路径输入
w = load_wav('/mnt/d/Qwen TTS/output/20260822_164717_vivian_12345.wav', 16000)
print('path input OK:', tuple(w.shape))
# tensor 输入 (模拟 CosyVoice 内部)
t = torch.randn(1, 32000)
w2 = load_wav(t, 24000)
print('tensor input OK:', tuple(w2.shape))
" 2>&1 | tail -5
