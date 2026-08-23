# CosyVoice2 多情绪配音工作台

基于 **CosyVoice2-0.5B** 的定制 TTS 工作台，核心能力是**「一次调用同时完成音色克隆 + 自然语言情绪控制」**（`inference_instruct2`）。

在 **AMD RX 9070 XT + ROCm（WSL2）** 上实测跑通（RTF ≈ 1.5）。

## 核心工作流

```
① 先生成一段满意的角色长语音（定音色）  ← 用「生成参考音频」或任意方式
② 拿这段语音当参考音频 → 克隆它的音色 + 任意情绪指令 → 批量出台词
```

- 参考音频 = 音色来源（可以是你录的、或先生成的一段语音）
- 情绪指令 = 自然语言，如 `用非常愤怒、咆哮的语气说这句话<|endofprompt|>`
- 同一个参考音频可以切换任何情绪（愤怒/悲伤/喜悦/惊讶/嘲讽/虚弱/威严…）

## 功能

| 页面 | 功能 |
|------|------|
| 🎬 单句生成 | 台词 + 情绪模板 + 参考音频 → 生成/播放/下载 |
| 📜 生成参考音频 | 用台词定角色音色，产出参考 wav |
| 📚 批量生成 | CSV（台词, 情绪指令）→ 批量产出 + 汇总列表 |

输出目录：`$COSY_OUT`（默认 `D:\Qwen TTS\cosy_out`）

---

## 环境要求

| 项 | 要求 |
|----|------|
| 操作系统 | **WSL2（Ubuntu 22.04）** + Windows 11 |
| GPU | **AMD RX 9000 系列（RX 9070 XT 实测）**，ROCm 7.2+ |
| Python | 3.10（WSL 内） |
| 磁盘 | 模型约 5.3GB + torch 约 6GB |

> ⚠️ 本项目针对 AMD ROCm 调优。NVIDIA 用户建议直接用官方 CosyVoice 仓库（`FunAudioLLM/CosyVoice`），无需本项目的 patch。

---

## 一、部署步骤

### 1. 克隆仓库与依赖

```bash
# WSL 内执行
cd ~
git clone --depth 1 https://github.com/alexhegitorg/CosyVoice-ROCm.git cosyvoice_rocm

# 放入 Matcha-TTS（CosyVoice 的 third_party 依赖）
# 下载 https://github.com/shivammehta25/Matcha-TTS/archive/refs/heads/main.zip
# 解压后复制为:
cp -r /path/to/Matcha-TTS-main /tmp/cosyvoice_rocm/third_party/Matcha-TTS
```

### 2. 创建 Python 环境（venv 继承系统包）

```bash
python3 -m venv --system-site-packages /tmp/cosy_env3
```

> 系统 Python 需要已有 `torch 2.12.1+rocm7.2`（AMD ROCm 版，见第 3 步）。

### 3. 安装 torch（AMD ROCm 版，关键！）

WSL 直连 `download.pytorch.org` 不稳定，建议**手动下载 wheel** 再本地安装：

```
文件名: torch-2.12.1+rocm7.2-cp310-cp310-manylinux_2_28_x86_64.whl  (6.1GB)
网址:   https://download.pytorch.org/whl/rocm7.2/torch-2.12.1%2Brocm7.2-cp310-cp310-manylinux_2_28_x86_64.whl
```

```bash
# 本地安装（必须带 rocm7.2 索引，否则找不到 triton-rocm 依赖）
pip3 install --index-url https://download.pytorch.org/whl/rocm7.2 \
    /path/to/torch-2.12.1+rocm7.2-cp310-cp310-manylinux_2_28_x86_64.whl

# 补装 torchaudio / torchvision（注意: rocm 索引里是 2.11.0，不是 2.11.1）
pip3 install --index-url https://download.pytorch.org/whl/rocm7.2 \
    torchaudio==2.11.0 torchvision==0.27.1
```

### 4. 修复 triton（关键！）

系统 triton 的 `libtriton.so` 常损坏（症状：`module 'triton' has no attribute 'backends'`、`cannot import name 'ir'`）。
**必须从 pytorch rocm 官方索引重装**（PyPI 默认源只有 triton-rocm 3.0.0rc1，不匹配）：

```bash
pip3 uninstall -y triton
pip3 install --index-url https://download.pytorch.org/whl/rocm7.2 triton
# 验证:
python3 -c "from triton._C.libtriton import ir; print('triton OK')"
```

### 5. 安装其余依赖（--no-deps 防止连带升级 torch！）

```bash
pip3 install --no-deps \
    onnxruntime-rocm==1.22.2.post3 \
    transformers==4.51.3 modelscope==1.20.0 openai-whisper \
    hyperpyyaml ruamel.yaml==0.17.21 soundfile librosa scipy \
    einops inflect Unidecode conformer==0.3.2 rich gdown wget \
    tensorboard pandas pyworld matplotlib protobuf==4.25 \
    x-transformers wetext torchcodec==0.9.1 \
    cycler kiwisolver contourpy fonttools pillow packaging python-dateutil \
    beautifulsoup4 pyparsing
```

> ⚠️ **血泪教训**：在继承系统包的 venv 里 `pip install` 不带 `--no-deps`，会把 torch 从 ROCm 版升级成 CPU 版（GPU 丢失）。**任何 pip 安装都加 `--no-deps`**。

### 6. 下载模型

```bash
# CosyVoice2-0.5B（约 5.3GB），ModelScope 下载
# 放到 /tmp/cosy_model，目录内应有:
#   CosyVoice-BlankEN/ campplus.onnx cosyvoice2.yaml flow.* llm.pt speech_tokenizer_v2.onnx 等
export HF_ENDPOINT=https://hf-mirror.com
python3 -c "from modelscope import snapshot_download; snapshot_download('iic/CosyVoice2-0.5B', local_dir='/tmp/cosy_model')"
```

### 7. 应用 patch（关键！本项目的核心适配）

```bash
# 所有 patch 脚本在 patches/ 目录，依次执行:
bash patches/cosy_fix_triton.sh        # 如第4步已做可跳过
bash patches/cosy_fix_rocprof.sh       # 修复 torch wheel 自带 rocprofiler 与系统 ROCm 不兼容
bash patches/cosy_patch_matcha_utils.sh  # Matcha utils 清空训练 import
bash patches/cosy_patch_matcha_fm.sh   # Matcha flow_matching 用标准 logging
bash patches/cosy_patch_decoder.sh     # 绕开 diffusers 依赖（triton 修复后可选）
bash patches/cosy_patch_file_utils2.sh # load_wav 用 soundfile + 支持 tensor 输入
```

patch 内容说明（都打在 `cosyvoice_rocm/` 内）：

| Patch | 文件 | 作用 |
|-------|------|------|
| `cosy_fix_rocprof.sh` | `torch/lib/librocprofiler-*.so` | torch wheel 自带 8.3MB rocprofiler 与系统 ROCm 7.2.4（17KB stub）不兼容 → 替换为系统版，否则 `torch.cuda.is_available()` 崩溃 |
| `cosy_patch_matcha_utils.sh` | `third_party/Matcha-TTS/matcha/utils/__init__.py` | 推理只需 audio 子模块，清空训练 import（lightning/hydra/omegaconf/gdown） |
| `cosy_patch_matcha_fm.sh` | `third_party/Matcha-TTS/matcha/models/components/flow_matching.py` | `pylogger` → 标准 `logging`（避免拉 lightning） |
| `cosy_patch_decoder.sh` | `third_party/Matcha-TTS/matcha/models/components/decoder.py` | `diffusers get_activation` → 本地实现（绕开 diffusers→transformers→triton 链） |
| `cosy_patch_file_utils2.sh` | `cosyvoice/utils/file_utils.py` | `load_wav` 用 soundfile 读写 + 支持 tensor 输入（绕开 torchaudio 2.11 强制 torchcodec） |

### 8. 验证环境

```bash
bash scripts/cosy_env_check.sh
# 期望:
#   torch 2.12.1+rocm7.2 | cuda_avail True
#   dev AMD Radeon RX 9070 XT
#   onnxruntime 1.22.2 ['ROCMExecutionProvider', 'CPUExecutionProvider']
```

> ⚠️ WSL2 下 AMD GPU 必须设置 `HSA_ENABLE_DXG_DETECTION=1` 和 `HIP_VISIBLE_DEVICES=0`（运行脚本已内置）。

---

## 二、运行

### 启动 WebUI

```bash
bash scripts/cosy_run_webui.sh
# 浏览器访问 http://localhost:7863 （WSL2 自动端口转发，Windows 浏览器直接可开）
```

### 命令行验证

```bash
# 单条生成（愤怒长句，用参考音频克隆音色）
bash scripts/cosy_run_instruct2.sh

# 完整链路演示: 长参考生成 → 克隆音色 + 愤怒/悲伤
bash scripts/cosy_run_clone_demo.sh
```

### 路径配置（环境变量）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `COSY_ROOT` | `/tmp/cosyvoice_rocm` | CosyVoice 仓库路径 |
| `COSY_MODEL` | `/tmp/cosy_model` | 模型目录 |
| `COSY_REF` | `/mnt/d/Qwen TTS/output` | 参考音频目录（命令行脚本用） |
| `COSY_OUT` | `/mnt/d/Qwen TTS/cosy_out` | 输出目录 |
| `VENV_PY` | `/tmp/cosy_env3/bin/python` | venv python |
| `PORT` | `7863` | WebUI 端口 |

---

## 三、使用示例

### 单句生成（WebUI 或脚本）

```python
from cosyvoice.cli.cosyvoice import CosyVoice2

model = CosyVoice2("/tmp/cosy_model", load_jit=False, load_trt=False, fp16=False)

tts_text = "给我滚开！再靠近一步，我就让你后悔来到这个世界上！"
instruct = "用非常愤怒、咆哮的语气说这句话<|endofprompt|>"
prompt_wav = "/path/to/role_reference.wav"   # 参考音频 = 音色来源

for out in model.inference_instruct2(tts_text, instruct, prompt_wav, stream=False, speed=1.0):
    wav = out["tts_speech"]
    # 保存 wav（24kHz）
```

### 批量生成（CSV）

CSV 两列：`台词`、`情绪指令`（第二列可留空，默认自然语气）。

```
给我滚开！,用非常愤怒、咆哮的语气说这句话<|endofprompt|>
为什么你要这样对我,用悲伤、哽咽的语气说这句话<|endofprompt|>
太好了你来了,用开心、轻快的语气说这句话<|endofprompt|>
```

---

## 四、常见问题（FAQ）

| 问题 | 解决 |
|------|------|
| 生成的音频"狗屁不通/时长离谱" | 检查指令是否带 `<|endofprompt|>` 结束符；**参考音频必须传路径字符串**，不要预先转 tensor |
| `torch.cuda.is_available()` 崩溃（rocprofiler agents） | 执行 `cosy_fix_rocprof.sh`（torch 自带 rocprofiler 与系统 ROCm 不兼容） |
| `module 'triton' has no attribute 'backends'` | 从 pytorch rocm7.2 索引重装 triton（见部署第 4 步） |
| pip 装包后 GPU 消失 | 任何 `pip install` 加 `--no-deps`（防止 torch 被升级成 CPU 版） |
| torchaudio.load 报 torchcodec/FFmpeg 错误 | 已由 `cosy_patch_file_utils2.sh` 解决（soundfile 替代） |
| 找不到 triton-rocm==3.7.1 | 必须带 `--index-url https://download.pytorch.org/whl/rocm7.2` |
| 情绪指令不生效 | 确认指令格式：`用XXX的语气说这句话<|endofprompt|>`；太短的台词（如"你好"）情绪体现不明显 |

---

## 五、目录结构

```
cosyvoice2-workbench/
├── README.md                 # 本文件
├── scripts/
│   ├── cosy_webui.py         # WebUI 工作台（主入口）
│   ├── cosy_verify3.py       # 单条生成验证脚本
│   ├── cosy_clone_demo.py    # 完整链路演示（长参考→多情绪克隆）
│   ├── cosy_run_webui.sh     # 启动 WebUI
│   ├── cosy_run_instruct2.sh # 命令行单条生成
│   ├── cosy_run_clone_demo.sh# 命令行链路演示
│   └── cosy_env_check.sh     # 环境门禁检查
└── patches/
    ├── cosy_fix_triton.sh
    ├── cosy_fix_rocprof.sh
    ├── cosy_patch_matcha_utils.sh
    ├── cosy_patch_matcha_fm.sh
    ├── cosy_patch_decoder.sh
    ├── cosy_patch_file_utils2.sh
    └── cosy_install_*.sh      # 依赖安装参考
```

## 六、致谢

- [CosyVoice / CosyVoice-ROCm](https://github.com/alexhegitorg/CosyVoice-ROCm)（阿里 FunAudioLLM）
- [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS)
- 模型：`iic/CosyVoice2-0.5B`（ModelScope）

## License

Apache-2.0（跟随上游 CosyVoice）
