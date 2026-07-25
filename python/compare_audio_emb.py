#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 C++ 音频塔输出 cpp_audio_emb.bin 与 PyTorch golden _golden_audio_emb.bin。"""
import os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

cpp = np.fromfile(os.path.join(D, "cpp_audio_emb.bin"), dtype=np.float32)
gold = np.fromfile(os.path.join(D, "_golden_audio_emb.bin"), dtype=np.float32)

print(f"[info] cpp floats={cpp.size}  golden floats={gold.size}")
if cpp.size != gold.size:
    # 尝试按 1024 维 reshape
    nf_cpp = cpp.size // 1024
    nf_gold = gold.size // 1024
    print(f"[warn] 帧数不一致 cpp={nf_cpp} golden={nf_gold}，截断到较小者比较")
    n = min(nf_cpp, nf_gold)
    cpp = cpp[: n * 1024].reshape(n, 1024)
    gold = gold[: n * 1024].reshape(n, 1024)
else:
    n = cpp.size // 1024
    cpp = cpp.reshape(n, 1024)
    gold = gold.reshape(n, 1024)

# 整体余弦
gc = gold - gold.mean()
cc = cpp - cpp.mean()
cos_all = float(np.dot(gc.ravel(), cc.ravel()) / (np.linalg.norm(gc.ravel()) * np.linalg.norm(cc.ravel()) + 1e-12))
print(f"[overall] cosine = {cos_all:.6f}")
print(f"[overall] max abs diff = {np.abs(cpp - gold).max():.6e}")
print(f"[overall] mean abs diff = {np.abs(cpp - gold).mean():.6e}")

# 逐帧余弦 + 末尾几帧细节
cos_per = np.sum(gold * cpp, axis=1) / (np.linalg.norm(gold, axis=1) * np.linalg.norm(cpp, axis=1) + 1e-12)
print(f"[per-frame] mean cosine = {cos_per.mean():.6f}  min = {cos_per.min():.6f}")
for i in (0, 1, n // 2, n - 2, n - 1):
    print(f"   frame {i}: cosine={cos_per[i]:.6f}  maxabsdiff={np.abs(cpp[i]-gold[i]).max():.4e}")
