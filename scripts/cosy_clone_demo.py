import os, sys, glob, torch

print("torch:", torch.__version__, "cuda_avail:", torch.cuda.is_available(), flush=True)

from cosyvoice.cli.cosyvoice import CosyVoice2
import soundfile as sf

MODEL_DIR = os.environ.get("COSY_MODEL", "/tmp/cosy_model")
REF_DIR = os.environ.get("COSY_REF", "/mnt/d/Qwen TTS/output")
OUT_DIR = os.environ.get("COSY_OUT", "/mnt/d/Qwen TTS/cosy_out")

model_dir = MODEL_DIR
print("loading CosyVoice2 ...", flush=True)
model = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=False)
print("model loaded OK", flush=True)

# 基础音色参考（仅用于第一步生成长参考音频）
cands = sorted(glob.glob(os.path.join(REF_DIR, "*.wav")))
prompt_path = cands[0]
print("base prompt:", prompt_path, flush=True)

os.makedirs(OUT_DIR, exist_ok=True)

# ========== Step 1: 生成一段"平静语气"的长参考音频 ==========
ref_text = "我叫米娅，是一个来自边境小镇的旅行者。我喜欢在黄昏时分爬上屋顶，看远方的山脉被夕阳染成金色。"
ref_instruct = "用平静、温柔的语气说这句话<|endofprompt|>"
ref_path = os.path.join(OUT_DIR, "ref_calm_long.wav")
print("=== STEP1: 生成平静长参考音频 ===", flush=True)
with torch.no_grad():
    for i, out in enumerate(model.inference_instruct2(ref_text, ref_instruct, prompt_path, stream=False, speed=1.0)):
        if isinstance(out, dict):
            wav = out.get("tts_speech")
            sf.write(ref_path, wav.squeeze(0).cpu().numpy(), 24000)
            print("STEP1 SAVED", ref_path, "len", wav.shape[1]/24000, "s", flush=True)
        break

# ========== Step 2: 用 Step1 的长音频克隆音色 + 愤怒情绪 ==========
clone_text = "给我滚开！再靠近一步，我就让你后悔来到这个世界上！"
clone_instruct = "用非常愤怒、咆哮的语气说这句话<|endofprompt|>"
clone_path = os.path.join(OUT_DIR, "clone_from_long_angry.wav")
print("=== STEP2: 用长参考音频克隆 + 愤怒 ===", flush=True)
with torch.no_grad():
    for i, out in enumerate(model.inference_instruct2(clone_text, clone_instruct, ref_path, stream=False, speed=1.0)):
        if isinstance(out, dict):
            wav = out.get("tts_speech")
            sf.write(clone_path, wav.squeeze(0).cpu().numpy(), 24000)
            print("STEP2 SAVED", clone_path, "len", wav.shape[1]/24000, "s", flush=True)
        break

# ========== Step 3: 同一参考音频，另一种情绪（悲伤）对比 ==========
sad_text = "为什么……为什么要这样对我。我以为我们是朋友啊……"
sad_instruct = "用悲伤、哽咽的语气说这句话<|endofprompt|>"
sad_path = os.path.join(OUT_DIR, "clone_from_long_sad.wav")
print("=== STEP3: 同参考 + 悲伤情绪 ===", flush=True)
with torch.no_grad():
    for i, out in enumerate(model.inference_instruct2(sad_text, sad_instruct, ref_path, stream=False, speed=1.0)):
        if isinstance(out, dict):
            wav = out.get("tts_speech")
            sf.write(sad_path, wav.squeeze(0).cpu().numpy(), 24000)
            print("STEP3 SAVED", sad_path, "len", wav.shape[1]/24000, "s", flush=True)
        break

print("ALL DONE", flush=True)
