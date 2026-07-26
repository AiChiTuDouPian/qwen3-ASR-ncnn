#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_all_music.py — 用官方 PyTorch Qwen3-ASR 对 F:/Qwen-ASR/music 下所有 mp3
做端到端 ASR，作为 C++ ncnn 实现的「金标准」对照。

- 模型只加载一次，逐个音频 generate
- 每个音频输出：原始 token id 序列 + 解码文本
- 文本写入 _pt_ref/<name>.txt（与 C++ 的 asr_result.txt 对照）
- 同时打印，便于直接比对

用法：
  python infer_all_music.py
"""
import os, glob, sys
import numpy as np
import librosa
import torch

import qwen_asr.core.transformers_backend.modeling_qwen3_asr as M
from transformers import AutoProcessor

MODEL    = r"F:/Qwen-ASR/modle"
MUSIC    = r"F:/Qwen-ASR/music"
OUT_DIR  = r"F:/Qwen-ASR/Qwen-ASR-ncnn/_pt_ref"
MAX_NEW  = 512  # 与 C++ 推理用的上限一致（生成遇 IM_END 即停）

os.makedirs(OUT_DIR, exist_ok=True)

print("loading model (CPU, float32) ...", flush=True)
model = M.Qwen3ASRForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).to("cpu").eval()
proc  = AutoProcessor.from_pretrained(MODEL, fix_mistral_regex=True)
print("model loaded.", flush=True)

def run_one(mp3):
    name = os.path.splitext(os.path.basename(mp3))[0]
    wav, sr = librosa.load(mp3, sr=16000, mono=True)
    wav = wav.astype(np.float32)
    dur = len(wav) / sr
    print(f"\n=== {name} | sr={sr} samples={len(wav)} ({dur:.2f}s) ===", flush=True)

    msgs = [{"role": "system", "content": ""},
            {"role": "user",   "content": [{"type": "audio", "audio": ""}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=[text], audio=[wav], return_tensors="pt", sampling_rate=sr)
    n_pad = int((inputs["input_ids"] == 151676).sum())
    T = inputs["input_features"].shape[-1]
    print(f"  mel T={T}  audio_pad count={n_pad}  prompt_len={inputs['input_ids'].shape[1]}", flush=True)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW)
    gen = out.sequences[0][inputs["input_ids"].shape[1]:]
    gen_ids = gen.tolist()
    # 去掉尾部 IM_END(151645) 等，保留语言标记(8453 等普通 token)
    text_skip = proc.decode(gen, skip_special_tokens=True)
    text_raw  = proc.decode(gen, skip_special_tokens=False)

    # 过滤掉 > vocab 范围的特殊 token，模拟 C++ 的 decode 行为（C++ 只跳过超出词表的 id）
    # 这里直接保存 skip_special 版本（与 C++ 输出语义对齐：保留语言标记）
    with open(os.path.join(OUT_DIR, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write(text_skip)

    print(f"  gen tokens = {len(gen_ids)}", flush=True)
    print(f"  RAW IDS  : {gen_ids[:40]}{'...' if len(gen_ids)>40 else ''}", flush=True)
    print(f"  PT TEXT  : {text_skip}", flush=True)
    return name, gen_ids, text_skip

if __name__ == "__main__":
    mp3s = sorted(glob.glob(os.path.join(MUSIC, "*.mp3")))
    print(f"found {len(mp3s)} mp3 files: {[os.path.basename(m) for m in mp3s]}", flush=True)
    results = []
    for mp3 in mp3s:
        results.append(run_one(mp3))
    print("\n===== ALL DONE =====", flush=True)
    for name, ids, txt in results:
        print(f"  {name}: {txt}", flush=True)
