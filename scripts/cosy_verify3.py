import os, sys, glob, torch

# triton 已修复(3.7.1从pytorch官方源重装)，无需 stub
print("torch:", torch.__version__, "cuda_avail:", torch.cuda.is_available(), flush=True)
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)

from cosyvoice.cli.cosyvoice import CosyVoice2
import soundfile as sf
import torchaudio

def load_wav_sf(path, sr=16000):
    """用 soundfile 读 wav（绕开 torchaudio 的 torchcodec/FFmpeg 依赖）"""
    data, file_sr = sf.read(path, dtype="float32")
    if data.ndim == 1:
        data = data[None, :]
    else:
        data = data.T
    if file_sr != sr:
        t = torch.from_numpy(data)
        resampled = torchaudio.functional.resample(t, file_sr, sr)
        data = resampled.numpy()
    return torch.from_numpy(data)

MODEL_DIR = os.environ.get("COSY_MODEL", "/tmp/cosy_model")
REF_DIR = os.environ.get("COSY_REF", "/mnt/d/Qwen TTS/output")
OUT_DIR = os.environ.get("COSY_OUT", "/mnt/d/Qwen TTS/cosy_out")

model_dir = MODEL_DIR
print("loading CosyVoice2 ...", flush=True)
model = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=False)
print("model loaded OK", flush=True)

# 参考音频：优先 vivian 克隆音色样本 —— 传路径字符串（官方用法），不要预先转 tensor
cands = sorted(glob.glob(os.path.join(REF_DIR, "*.wav")))
prompt_path = cands[0] if cands else None
print("prompt wav:", prompt_path, flush=True)
if prompt_path is None:
    sr = 16000
    w = torch.sin(2 * 3.14159 * 220 * torch.linspace(0, 1, sr)).unsqueeze(0)
    prompt_path = os.path.join(OUT_DIR, "_sine_prompt.wav")
    torchaudio.save(prompt_path, w, sr)
    print("used sine fallback", flush=True)

print("prompt path:", prompt_path, flush=True)

tts_text = "你给我听好了！这里是我的地盘，不允许任何人侵犯！你最好马上给我滚出去！"
instruct = "用非常愤怒、激动的语气说这句话<|endofprompt|>"
print("calling inference_instruct2 ...", flush=True)
with torch.no_grad():
    for i, out in enumerate(model.inference_instruct2(tts_text, instruct, prompt_path, stream=False, speed=1.0)):
        print("chunk", i, "type", type(out), flush=True)
        if isinstance(out, dict):
            wav = out.get("tts_speech")
            print("wav shape:", tuple(wav.shape), flush=True)
            os.makedirs(OUT_DIR, exist_ok=True)
            out_path = os.path.join(OUT_DIR, "test_zh_angry_long.wav")
            sf.write(out_path, wav.squeeze(0).cpu().numpy(), 24000)
            print("SAVED " + out_path, flush=True)
        break
print("DONE", flush=True)
