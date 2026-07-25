#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
layer0_ref.py — 用 HF 权重在 PyTorch 里逐算子复现 C++ 的 layer0 处理，
与 C++ debug_dump_upto_layer(prompt,0) 对比，定位 layer0 数值偏差来源。

复现内容（与 src/asr_model.cpp process_one 的 L=0 迭代一致）：
  x = embed[prompt[i]]  (i=0..14)
  for each token: 
    h = input_layernorm(x)              # ncnn pre 图内含
    q = q_proj(h).reshape(16,128)
    k = k_proj(h).reshape(8,128)
    v = v_proj(h).reshape(8,128)
    q,k = rotate_half RoPE(pos)         # 配对 (d, d+64)
    append k,v 到 cache
    attn: GQA, nrep=2, scaling=1/sqrt(128), causal, softmax
    ao = o_proj(attn_flat)
    x = x + ao
    x = x + mlp(post_layernorm(x))
输出：prompt[-1] 经过 layer0 后的 x（1024）——与 C++ _cpp_hidden_l0.bin 对比。
"""
import os, sys, math, torch, numpy as np

MODEL_DIR = "F:/Qwen-ASR/modle"
PROMPT = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151670, 151645, 198, 151644, 77091, 198]
HIDDEN=1024; NHEAD=16; NKV=8; HEAD_DIM=128; NREP=2; ATTN_FLAT=2048
EPS=1e-6; THETA=1_000_000.0; SCALING=1.0/math.sqrt(HEAD_DIM)

def rope_rotate_half(x, pos):
    # x: [n, HEAD_DIM]；rotate_half 配对 (d, d+64)
    cosv = torch.zeros(HEAD_DIM//2)
    sinv = torch.zeros(HEAD_DIM//2)
    for i in range(HEAD_DIM//2):
        t = pos / (THETA ** (2*i/HEAD_DIM))
        cosv[i]=math.cos(t); sinv[i]=math.sin(t)
    half=HEAD_DIM//2
    xe=x[:, :half]; xo=x[:, half:]
    out=torch.empty_like(x)
    out[:, :half] = xe*cosv - xo*sinv
    out[:, half:] = xo*cosv + xe*sinv
    return out

def rmsnorm(x, w, eps=EPS):
    ss = (x*x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ss+eps) * w

def head_rmsnorm(x, w, eps=EPS):
    # x: [n, HEAD_DIM]，对每个 head 内 128 维做 RMSNorm（Qwen3 q_norm/k_norm）
    ss = (x*x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ss+eps) * w

def main():
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    txt = m.model.thinker.model
    layer = txt.layers[0]
    emb = txt.embed_tokens.weight.detach().float()
    norm_w = txt.norm.weight.detach().float()

    qp=layer.self_attn.q_proj.weight.detach().float()
    kp=layer.self_attn.k_proj.weight.detach().float()
    vp=layer.self_attn.v_proj.weight.detach().float()
    op=layer.self_attn.o_proj.weight.detach().float()
    inln=layer.input_layernorm.weight.detach().float()
    postln=layer.post_attention_layernorm.weight.detach().float()
    qnorm_w=layer.self_attn.q_norm.weight.detach().float()
    knorm_w=layer.self_attn.k_norm.weight.detach().float()
    gate=layer.mlp.gate_proj.weight.detach().float()
    up=layer.mlp.up_proj.weight.detach().float()
    down=layer.mlp.down_proj.weight.detach().float()

    K=[]; V=[]  # list of [NKV,HEAD_DIM] tensors
    x = emb[PROMPT[0]].clone()
    for p in range(len(PROMPT)):
        x = emb[PROMPT[p]].clone()   # 每个 token 独立从自身 embedding 出发（KV-cache 语义）
        h = rmsnorm(x, inln)
        q = (h @ qp.t()).reshape(NHEAD, HEAD_DIM)
        k = (h @ kp.t()).reshape(NKV, HEAD_DIM)
        v = (h @ vp.t()).reshape(NKV, HEAD_DIM)
        # Qwen3: q_norm/k_norm（每个 head 内 RMSNorm）后再 RoPE
        q = head_rmsnorm(q, qnorm_w)
        k = head_rmsnorm(k, knorm_w)
        q = rope_rotate_half(q, p)
        k = rope_rotate_half(k, p)
        if p == len(PROMPT)-1:
            q.reshape(NHEAD,HEAD_DIM).detach().numpy().astype("float32").tofile(
                "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_ref_q_last.bin")
            k.reshape(NKV,HEAD_DIM).detach().numpy().astype("float32").tofile(
                "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_ref_k_last.bin")
        K.append(k); V.append(v)
        # attention for current token p (causal: tokens 0..p)
        attn = torch.zeros(NHEAD, HEAD_DIM)
        for hh in range(NHEAD):
            kvh = hh // NREP
            qh = q[hh]
            Kh = torch.stack(K[:p+1])[:, kvh, :]  # [p+1, HEAD_DIM]
            Vh = torch.stack(V[:p+1])[:, kvh, :]
            scores = (Kh @ qh) * SCALING  # [p+1]
            scores = scores - scores.max()
            w = torch.softmax(scores, -1)
            attn[hh] = w @ Vh
            if p == len(PROMPT)-1 and hh == 0:
                sc0 = scores.detach().numpy().astype("float32")
                sc0.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_ref_scores_h0.bin")
        ao = attn.reshape(ATTN_FLAT) @ op.t()
        x = x + ao
        if p == len(PROMPT)-1:
            ao_last = ao.detach().numpy().astype("float32")
            ao_last.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_ref_ao_last.bin")
        # mlp
        h2 = rmsnorm(x, postln)
        mlp = (torch.nn.functional.silu(h2 @ gate.t()) * (h2 @ up.t())) @ down.t()
        x = x + mlp
    out = x.detach().numpy().astype("float32")
    out.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_ref_l0.bin")
    print("REF layer0 norm=%.4f" % float(np.linalg.norm(out)))
    # compare
    cpp = np.fromfile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_cpp_hidden_l0.bin", dtype="float32")
    cos = float(np.dot(cpp,out)/(np.linalg.norm(cpp)*np.linalg.norm(out)+1e-12))
    print("cosine cpp vs ref =", cos)
    print("first 8 cpp:", np.round(cpp[:8],4))
    print("first 8 ref:", np.round(out[:8],4))

if __name__=="__main__":
    main()
