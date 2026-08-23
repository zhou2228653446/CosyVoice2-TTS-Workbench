#!/bin/bash
# CosyVoice venv 全套依赖 + GPU 门禁验证
export HSA_ENABLE_DXG_DETECTION=1
export HIP_VISIBLE_DEVICES=0
V=/tmp/cosy_env3/bin/python

echo "=== torch + GPU ==="
$V -c "import torch; print('torch', torch.__version__, '| cuda_avail', torch.cuda.is_available()); print('dev', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" 2>&1 | tail -3

echo "=== onnxruntime ==="
$V -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())" 2>&1 | tail -2

echo "=== matcha import ==="
PYTHONPATH=/tmp/cosyvoice_rocm/third_party/Matcha-TTS $V -c "import matcha; print('matcha ok', matcha.__file__)" 2>&1 | tail -3

echo "=== transformers/modelscope ==="
$V -c "import transformers, modelscope; print('tf', transformers.__version__, '| ms', modelscope.__version__)" 2>&1 | tail -2

echo "=== whisper ==="
$V -c "import whisper; print('whisper ok')" 2>&1 | tail -2

echo "=== hyperpyyaml / ruamel ==="
$V -c "import hyperpyyaml; import ruamel.yaml; print('hyperpyyaml ok, ruamel', ruamel.yaml.__version__)" 2>&1 | tail -2

echo "=== torchaudio ==="
$V -c "import torchaudio; print('torchaudio', torchaudio.__version__)" 2>&1 | tail -2
