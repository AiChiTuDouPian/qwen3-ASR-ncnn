#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
golden_layers.py — 不依赖 qwen_asr 包的纯 PyTorch 逐算子参考。
直接读 model.safetensors 权重，按与 C++ process_one 完全一致的顺序复现
完整 28 层文本解码器前向（因果注意力，最后一个 token 视角），逐层 dump hidden。
与 C++ AsrModel::debug_dump_layers 对比，定位第几层开始发散。

PROMPT 与 C++ test_text_decode.cpp 一致（同一 15-token 序列）。
"""
import math, torch, numpy as np
from safetensors import safe_open

MODEL_DIR = "F:/Qwen-ASR/modle"
ST = MODEL_DIR + "/model.safetensors"
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

PROMPT = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151670, 151645, 198, 151644, 77091, 198]

HIDDEN=1024; NHEAD=16; NKV=8; HEAD_DIM=128; NREP=2; ATTN_FLAT=2048
EPS=1e-6; THETA=1_000_000.0; SCALING=1.0/math.sqrt(HEAD_DIM)

W = {}
with safe_open(ST, framework="pt") as f:
    for k in f.keys():
        if "thinker.model." in k or "thinker.lm_head" in k:
            W[k.split("thinker.")[-1]] = f.get_tensor(k).float()

emb = W["model.embed_tokens.weight"]          # [V,H]

def rmsnorm(x, w, eps=EPS):
    ss = (x*x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ss+eps) * w

def head_rmsnorm(x, w, eps=EPS):
    ss = (x*x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ss+eps) * w

def rope_rotate_half(x, pos):
    cosv = torch.zeros(HEAD_DIM//2); sinv = torch.zeros(HEAD_DIM//2)
    for i in range(HEAD_DIM//2):
        t = pos / (THETA ** (2*i/HEAD_DIM))
        cosv[i]=math.cos(t); sinv[i]=math.sin(t)
    half=HEAD_DIM//2
    xe=x[:, :half]; xo=x[:, half:]
    out=torch.empty_like(x)
    out[:, :half] = xe*cosv - xo*sinv
    out[:, half:] = xo*cosv + xe*sinv
    return out

layers = []
for L in range(28):
    p = f"model.layers.{L}."
    layers.append(dict(
        inln=W[p+"input_layernorm.weight"],
        qp=W[p+"self_attn.q_proj.weight"],
        kp=W[p+"self_attn.k_proj.weight"],
        vp=W[p+"self_attn.v_proj.weight"],
        op=W[p+"self_attn.o_proj.weight"],
        qnorm=W[p+"self_attn.q_norm.weight"],
        knorm=W[p+"self_attn.k_norm.weight"],
        postln=W[p+"post_attention_layernorm.weight"],
        gate=W[p+"mlp.gate_proj.weight"],
        up=W[p+"mlp.up_proj.weight"],
        down=W[p+"mlp.down_proj.weight"],
    ))

# 每层独立 K/V cache
Kc=[[] for _ in range(28)]; Vc=[[] for _ in range(28)]
perlayer=[]
for p in range(len(PROMPT)):
    x = emb[PROMPT[p]].clone()
    for L in range(28):
        ly = layers[L]
        h = rmsnorm(x, ly["inln"])
        q = (h @ ly["qp"].t()).reshape(NHEAD, HEAD_DIM)
        k = (h @ ly["kp"].t()).reshape(NKV, HEAD_DIM)
        v = (h @ ly["vp"].t()).reshape(NKV, HEAD_DIM)
        q = head_rmsnorm(q, ly["qnorm"]); k = head_rmsnorm(k, ly["knorm"])
        q = rope_rotate_half(q, p);       k = rope_rotate_half(k, p)
        Kc[L].append(k); Vc[L].append(v)
        attn = torch.zeros(NHEAD, HEAD_DIM)
        for hh in range(NHEAD):
            kvh = hh // NREP
            qh = q[hh]
            Kh = torch.stack(Kc[L][:p+1])[:, kvh, :]
            Vh = torch.stack(Vc[L][:p+1])[:, kvh, :]
            s = (Kh @ qh) * SCALING
            s = s - s.max(); w = torch.softmax(s, -1)
            attn[hh] = w @ Vh
        ao = attn.reshape(ATTN_FLAT) @ ly["op"].t()
        x = x + ao
        h2 = rmsnorm(x, ly["postln"])
        mlp = (torch.nn.functional.silu(h2 @ ly["gate"].t()) * (h2 @ ly["up"].t())) @ ly["down"].t()
        x = x + mlp
        if p == len(PROMPT)-1:
            perlayer.append(x.detach().numpy().astype("float32").copy())

arr = np.concatenate(perlayer, axis=0)  # [28, HIDDEN]
arr.tofile(OUT + "/_golden_layers.bin")
print("GOLDEN layers dumped. final norm=%.4f" % float(np.linalg.norm(arr[-1])))
print("layer0 norm=%.4f" % float(np.linalg.norm(arr[0])))
