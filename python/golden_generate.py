#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
golden_generate.py — 用 plain-RoPE 逐算子 PyTorch 做贪心生成，
与 C++ AsrModel::generate 输出 token 序列对比，确认解码器端到端正确。
PROMPT 与 test_text_decode.cpp 一致。
"""
import math, torch, numpy as np
from safetensors import safe_open

MODEL_DIR = "F:/Qwen-ASR/modle"
ST = MODEL_DIR + "/model.safetensors"
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

PROMPT = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151670, 151645, 198, 151644, 77091, 198]
MAX_NEW = 64
IM_END = 151645

HIDDEN=1024; NHEAD=16; NKV=8; HEAD_DIM=128; NREP=2; ATTN_FLAT=2048
EPS=1e-6; THETA=1_000_000.0; SCALING=1.0/math.sqrt(HEAD_DIM)

W = {}
with safe_open(ST, framework="pt") as f:
    for k in f.keys():
        if "thinker.model." in k or "thinker.lm_head" in k:
            W[k.split("thinker.")[-1]] = f.get_tensor(k).float()
emb = W["model.embed_tokens.weight"]
norm_w = W["model.norm.weight"]
lm_head = W["lm_head.weight"]  # [V, H]

def rmsnorm(x, w, eps=EPS):
    return x * torch.rsqrt((x*x).mean(-1, keepdim=True)+eps) * w
def head_rmsnorm(x, w, eps=EPS):
    return x * torch.rsqrt((x*x).mean(-1, keepdim=True)+eps) * w
def rope(x, pos):
    cosv=torch.zeros(HEAD_DIM//2); sinv=torch.zeros(HEAD_DIM//2)
    for i in range(HEAD_DIM//2):
        t=pos/(THETA**(2*i/HEAD_DIM)); cosv[i]=math.cos(t); sinv[i]=math.sin(t)
    half=HEAD_DIM//2; xe=x[:,:half]; xo=x[:,half:]
    out=torch.empty_like(x)
    out[:,:half]=xe*cosv-xo*sinv; out[:,half:]=xo*cosv+xe*sinv
    return out

layers=[]
for L in range(28):
    p=f"model.layers.{L}."
    layers.append(dict(
        inln=W[p+"input_layernorm.weight"], qp=W[p+"self_attn.q_proj.weight"],
        kp=W[p+"self_attn.k_proj.weight"], vp=W[p+"self_attn.v_proj.weight"],
        op=W[p+"self_attn.o_proj.weight"], qnorm=W[p+"self_attn.q_norm.weight"],
        knorm=W[p+"self_attn.k_norm.weight"], postln=W[p+"post_attention_layernorm.weight"],
        gate=W[p+"mlp.gate_proj.weight"], up=W[p+"mlp.up_proj.weight"], down=W[p+"mlp.down_proj.weight"]))

Kc=[[] for _ in range(28)]; Vc=[[] for _ in range(28)]

def process_token(tok_id, pos):
    """跑一个 token 过 28 层，更新每层 KV cache，返回最后层 hidden（未 norm）"""
    x = emb[tok_id].clone()
    for L in range(28):
        ly=layers[L]
        h=rmsnorm(x, ly["inln"])
        q=(h@ly["qp"].t()).reshape(NHEAD,HEAD_DIM)
        k=(h@ly["kp"].t()).reshape(NKV,HEAD_DIM)
        v=(h@ly["vp"].t()).reshape(NKV,HEAD_DIM)
        q=head_rmsnorm(q,ly["qnorm"]); k=head_rmsnorm(k,ly["knorm"])
        q=rope(q,pos); k=rope(k,pos)
        Kc[L].append(k); Vc[L].append(v)
        attn=torch.zeros(NHEAD,HEAD_DIM)
        for hh in range(NHEAD):
            kvh=hh//NREP; qh=q[hh]
            Kh=torch.stack(Kc[L])[:,kvh,:]; Vh=torch.stack(Vc[L])[:,kvh,:]
            s=(Kh@qh)*SCALING; s=s-s.max(); w=torch.softmax(s,-1)
            attn[hh]=w@Vh
        ao=attn.reshape(ATTN_FLAT)@ly["op"].t()
        x=x+ao
        h2=rmsnorm(x,ly["postln"])
        mlp=(torch.nn.functional.silu(h2@ly["gate"].t())*(h2@ly["up"].t()))@ly["down"].t()
        x=x+mlp
    return x

def logits_of_last():
    x = emb[PROMPT[-1]].clone()  # placeholder; 实际用最后处理 token 的 hidden
    return x

# prefill 全部 prompt token（位置 0..n-1），与 C++ generate 语义一致
# C++: for i in 0..n-2: process_one(prompt[i]); 然后 step(prompt[-1]) 处理最后
# 这里直接把所有 prompt token 依次 process_token，最后一个的位置 = n-1
for i in range(len(PROMPT)):
    h_last = process_token(PROMPT[i], i)
# h_last 现在是 prompt[-1] 过全层后的 hidden（位置 n-1）
def logits_from_hidden(h):
    hn = rmsnorm(h, norm_w)
    return lm_head @ hn   # [V]

logits = logits_from_hidden(h_last)
tok = int(torch.argmax(logits).item())
gen=[]
next_pos = len(PROMPT)  # 新生成 token 从位置 n 开始
for st in range(MAX_NEW):
    if tok == IM_END: break
    gen.append(tok)
    h_new = process_token(tok, next_pos)
    next_pos += 1
    logits = logits_from_hidden(h_new)
    tok = int(torch.argmax(logits).item())

print("GOLDEN generated tokens:", " ".join(str(t) for t in gen))
# 同时 dump 首步 top10 用于对比 debug_topk
topk = torch.topk(logits_from_hidden(h_last), 10)
print("GOLDEN first-step top10:")
for v,i in zip(topk.values.tolist(), topk.indices.tolist()):
    print("   tok=%d logit=%.4f" % (i,v))
