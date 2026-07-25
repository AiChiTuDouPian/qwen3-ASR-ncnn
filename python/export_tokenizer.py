#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 Qwen3-ASR 官方 vocab.json + merges.txt 抽取 vocab.txt / merges.txt / special_tokens.txt。
C++ 端用这些文件做 byte-level BPE decode（生成文本可读性验证）。
"""
import os, json
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
VOCAB_JSON = "F:/Qwen-ASR/modle/vocab.json"
MERGES_TXT = "F:/Qwen-ASR/modle/merges.txt"
TOK_CFG = "F:/Qwen-ASR/modle/tokenizer_config.json"

print("reading vocab.json")
with open(VOCAB_JSON, "r", encoding="utf-8") as f:
    vocab = json.load(f)   # token_str -> id

# 1) vocab.txt: 按 id 排序
maxid = max(vocab.values())
with open(os.path.join(OUT, "vocab.txt"), "w", encoding="utf-8") as f:
    for i in range(maxid + 1):
        f.write(vocab.get(i, "") + "\n")
print("vocab.txt lines:", maxid + 1)

# 2) merges.txt（已存在，但重新规范写出）
with open(MERGES_TXT, "r", encoding="utf-8") as f:
    merges = [l.rstrip("\n").rstrip("\r") for l in f if l.strip()]
with open(os.path.join(OUT, "merges.txt"), "w", encoding="utf-8") as f:
    for m in merges:
        f.write(m + "\n")
print("merges.txt lines:", len(merges))

# 3) special tokens（从 tokenizer_config.json 的 added_tokens）
special = []
if os.path.exists(TOK_CFG):
    with open(TOK_CFG, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for a in cfg.get("added_tokens", []):
        special.append((a["id"], a["content"]))
with open(os.path.join(OUT, "special_tokens.txt"), "w", encoding="utf-8") as f:
    for sid, content in special:
        f.write(f"{sid}\t{content}\n")
print("special_tokens:", len(special))
print("done")
