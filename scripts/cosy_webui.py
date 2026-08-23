# -*- coding: utf-8 -*-
"""
CosyVoice2 多情绪配音工作台 (定制版)
工作流: 参考音频(克隆音色) + 台词 + 情绪指令 → inference_instruct2 生成
功能: 单句生成 / CSV 批量生成 / 音频试听与下载
"""
import os, sys, glob, csv, io
import argparse
import torch
import numpy as np
import gradio as gr
import soundfile as sf

# 路径配置：可用环境变量覆盖（默认适配本机 WSL+ROCm 环境）
ROOT_DIR = os.environ.get("COSY_ROOT", "/tmp/cosyvoice_rocm")
MODEL_DIR = os.environ.get("COSY_MODEL", "/tmp/cosy_model")
OUT_DIR = os.environ.get("COSY_OUT", "/mnt/d/Qwen TTS/cosy_out")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, "{}/third_party/Matcha-TTS".format(ROOT_DIR))

from cosyvoice.cli.cosyvoice import CosyVoice2

os.makedirs(OUT_DIR, exist_ok=True)

# 参考音频候选目录（可选下拉用）
REF_CANDIDATES = sorted(glob.glob(os.path.join(OUT_DIR, "*.wav")))

# 常用情绪指令模板
EMO_TEMPLATES = {
    "平静": "用平静、温柔的语气说这句话<|endofprompt|>",
    "愤怒": "用非常愤怒、咆哮的语气说这句话<|endofprompt|>",
    "悲伤": "用悲伤、哽咽的语气说这句话<|endofprompt|>",
    "喜悦": "用开心、轻快的语气说这句话<|endofprompt|>",
    "惊讶": "用震惊、难以置信的语气说这句话<|endofprompt|>",
    "嘲讽": "用轻蔑、嘲讽的语气说这句话<|endofprompt|>",
    "虚弱": "用虚弱、吃力的语气说这句话<|endofprompt|>",
    "威严": "用威严、低沉的语气说这句话<|endofprompt|>",
}

model = None
SEQ = 0

def load_model():
    global model
    if model is not None:
        return model
    print("loading CosyVoice2 ...", flush=True)
    model = CosyVoice2(MODEL_DIR, load_jit=False, load_trt=False, fp16=False)
    print("model loaded OK", flush=True)
    return model

def synth(tts_text, instruct, prompt_path, name="gen"):
    """单条合成: 返回输出 wav 路径"""
    global SEQ
    SEQ += 1
    if not prompt_path or not os.path.exists(prompt_path):
        raise gr.Error("请先提供参考音频（上传或从下拉选择）")
    if not tts_text.strip():
        raise gr.Error("台词文本不能为空")
    out_path = os.path.join(OUT_DIR, "{}_{:03d}.wav".format(name, SEQ))
    with torch.no_grad():
        for out in model.inference_instruct2(tts_text, instruct, prompt_path, stream=False, speed=1.0):
            if isinstance(out, dict):
                wav = out.get("tts_speech")
                sf.write(out_path, wav.squeeze(0).cpu().numpy(), 24000)
                break
    return out_path

def on_gen(tts_text, instruct, prompt_choice, prompt_upload, emo):
    load_model()
    if prompt_upload is not None:
        prompt = prompt_upload
    else:
        prompt = prompt_choice
    if emo != "自定义":
        instruct = EMO_TEMPLATES[emo]
    if not instruct.strip():
        instruct = "用自然的语气说这句话<|endofprompt|>"
    path = synth(tts_text, instruct, prompt, "single")
    return path, path

def on_batch(file_obj, prompt_choice, prompt_upload, name_prefix):
    """CSV 批量: 列 = 台词文本, 情绪指令(可选)"""
    load_model()
    if prompt_upload is not None:
        prompt = prompt_upload
    else:
        prompt = prompt_choice
    if file_obj is None:
        raise gr.Error("请上传 CSV 文件（列: 台词, 情绪指令）")
    # gradio 上传文件可能是路径或 file 对象
    csv_path = file_obj if isinstance(file_obj, str) else file_obj.name
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        header = next(rd, None)
        for r in rd:
            if not r or not r[0].strip():
                continue
            text = r[0].strip()
            ins = r[1].strip() if len(r) > 1 and r[1].strip() else "用自然的语气说这句话<|endofprompt|>"
            rows.append((text, ins))
    if not rows:
        raise gr.Error("CSV 中没有有效台词")
    results = []
    for i, (text, ins) in enumerate(rows):
        try:
            p = synth(text, ins, prompt, name_prefix or "batch")
            results.append((text, ins, p))
        except Exception as e:
            results.append((text, ins, "ERROR: {}".format(e)))
    # 汇总文件列表
    lines = []
    for text, ins, p in results:
        lines.append("{}\t{}\t{}".format(text, ins, p))
    summary = os.path.join(OUT_DIR, "{}_summary.txt".format(name_prefix or "batch"))
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return [(r[0], r[1], r[2]) for r in results], summary

def build_ui():
    with gr.Blocks(title="CosyVoice2 多情绪配音工作台") as demo:
        gr.Markdown("# 🎙 CosyVoice2 多情绪配音工作台\n"
                    "工作流：**参考音频（克隆音色）→ 台词 + 情绪指令 → 生成**。\n"
                    "参考音频可用左侧「生成参考」先做一段满意语音，再拿它克隆多情绪台词。")
        with gr.Tab("🎬 单句生成"):
            with gr.Row():
                with gr.Column():
                    tts_text = gr.Textbox(label="台词文本", lines=4,
                                          value="给我滚开！再靠近一步，我就让你后悔来到这个世界上！")
                    emo = gr.Dropdown(label="情绪模板", choices=list(EMO_TEMPLATES.keys()) + ["自定义"],
                                      value="愤怒")
                    instruct = gr.Textbox(label="情绪指令（选模板自动填充）",
                                          value=EMO_TEMPLATES["愤怒"], lines=2)
                    emo.change(lambda e: "" if e == "自定义" else EMO_TEMPLATES[e],
                               inputs=emo, outputs=instruct)
                    with gr.Accordion("参考音频（克隆音色）", open=True):
                        prompt_choice = gr.Dropdown(label="从已生成音频选", choices=REF_CANDIDATES,
                                                    value=REF_CANDIDATES[0] if REF_CANDIDATES else None)
                        prompt_upload = gr.Audio(label="或上传参考音频", type="filepath")
                    gen_btn = gr.Button("🎬 生成", variant="primary")
                with gr.Column():
                    out_audio = gr.Audio(label="生成结果", type="filepath")
                    out_dl = gr.File(label="下载")
            gen_btn.click(on_gen, [tts_text, instruct, prompt_choice, prompt_upload, emo],
                          [out_audio, out_dl])
        with gr.Tab("📜 生成参考音频"):
            ref_text = gr.Textbox(label="参考台词（用这段定下角色音色）", lines=4,
                                  value="我叫米娅，是一个来自边境小镇的旅行者。我喜欢在黄昏时分爬上屋顶，看远方的山脉被夕阳染成金色。")
            ref_emo = gr.Dropdown(label="参考情绪", choices=list(EMO_TEMPLATES.keys()), value="平静")
            ref_prompt_choice = gr.Dropdown(label="基础音色参考", choices=REF_CANDIDATES,
                                            value=REF_CANDIDATES[0] if REF_CANDIDATES else None)
            ref_prompt_upload = gr.Audio(label="或上传基础参考", type="filepath")
            ref_name = gr.Textbox(label="参考命名", value="ref_role")
            ref_btn = gr.Button("📜 生成参考音频", variant="primary")
            ref_out = gr.Audio(label="参考音频", type="filepath")
            def on_ref(ref_text, ref_emo, rc, ru, rn):
                load_model()
                prompt = ru if ru is not None else rc
                ins = EMO_TEMPLATES[ref_emo]
                p = synth(ref_text, ins, prompt, rn or "ref")
                return p
            ref_btn.click(on_ref, [ref_text, ref_emo, ref_prompt_choice, ref_prompt_upload, ref_name], ref_out)
        with gr.Tab("📚 批量生成"):
            with gr.Row():
                with gr.Column():
                    csv_file = gr.File(label="CSV 文件（第一列=台词，第二列=情绪指令，可留空）")
                    b_prompt_choice = gr.Dropdown(label="参考音频", choices=REF_CANDIDATES,
                                                  value=REF_CANDIDATES[0] if REF_CANDIDATES else None)
                    b_prompt_upload = gr.Audio(label="或上传参考", type="filepath")
                    b_name = gr.Textbox(label="批量命名前缀", value="batch")
                    b_btn = gr.Button("📚 批量生成", variant="primary")
                with gr.Column():
                    b_table = gr.Dataframe(label="批量结果", headers=["台词", "情绪指令", "文件"], interactive=False)
                    b_summary = gr.File(label="汇总列表")
            b_btn.click(on_batch, [csv_file, b_prompt_choice, b_prompt_upload, b_name],
                        [b_table, b_summary])
        gr.Markdown("---\n输出目录：`D:\\Qwen TTS\\cosy_out\\` | 模型：CosyVoice2-0.5B @ RX 9070 XT (ROCm)")
    return demo

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--server_name", default="0.0.0.0")
    args = parser.parse_args()
    load_model()
    demo = build_ui()
    demo.launch(server_name=args.server_name, server_port=args.port)
