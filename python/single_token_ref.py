#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""single_token_ref.py — 单 token 走一遍 layer0，对比 HF 单 token 的 layer0 输出，
隔离“逐 token 单层核心数学”是否正确（不受多 token 注意力累积影响）。"""
import torch, numpy as np, math
MODEL_DIR="F:/Qwen-ASR/modle"
HIDDEN=1024;NHEAD=16;NKV=8;HEAD_DIM=128;NREP=2;ATTN_FLAT=2048;EPS=1e-6
THETA=1_000_000.0; SCALING=1.0/math.sqrt(HEAD_DIM)
TOK=151644  # 第一个 prompt token

def rmsnorm(x,w):
    return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+EPS)*w
def head_rms(x,w):
    return x*torch.rsqrt((x*x).mean(-1,keepdim=True)+EPS)*w
def rope(q,pos):
    cosv=torch.zeros(HEAD_DIM//2); sinv=torch.zeros(HEAD_DIM//2)
    for i in range(HEAD_DIM//2):
        t=pos/(THETA**(2*i/HEAD_DIM)); cosv[i]=math.cos(t); sinv[i]=math.sin(t)
    half=HEAD_DIM//2
    xe=q[:,:half]; xo=q[:,half:]
    o=torch.empty_like(q)
    o[:,:half]=xe*cosv-xo*sinv
    o[:,half:]=xo*cosv+xe*sinv
    return o

def main():
    from qwen_asr import Qwen3ASRModel
    m=Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    txt=m.model.thinker.model; layer=txt.layers[0]
    emb=txt.embed_tokens.weight.detach().float()
    inln=layer.input_layernorm.weight.detach().float()
    qp=layer.self_attn.q_proj.weight.detach().float()
    kp=layer.self_attn.k_proj.weight.detach().float()
    vp=layer.self_attn.v_proj.weight.detach().float()
    op=layer.self_attn.o_proj.weight.detach().float()
    qnw=layer.self_attn.q_norm.weight.detach().float()
    knw=layer.self_attn.k_norm.weight.detach().float()
    postln=layer.post_attention_layernorm.weight.detach().float()
    gate=layer.mlp.gate_proj.weight.detach().float()
    up=layer.mlp.up_proj.weight.detach().float()
    down=layer.mlp.down_proj.weight.detach().float()

    # 我的 ref：单 token
    x=emb[TOK].clone()
    h=rmsnorm(x,inln)
    q=(h@qp.t()).reshape(NHEAD,HEAD_DIM)
    k=(h@kp.t()).reshape(NKV,HEAD_DIM)
    v=(h@vp.t()).reshape(NKV,HEAD_DIM)
    q=head_rms(q,qnw); k=head_rms(k,knw)
    q=rope(q,0); k=rope(k,0)
    # Ln=1，attn = v[0]（唯一 kv head）
    attn=torch.zeros(NHEAD,HEAD_DIM)
    for hh in range(NHEAD):
        kvh=hh//NREP
        attn[hh]=v[kvh]  # 单 key，softmax=1
    ao=attn.reshape(ATTN_FLAT)@op.t()
    x=x+ao
    h2=rmsnorm(x,postln)
    mlp=(torch.nn.functional.silu(h2@gate.t())*(h2@up.t()))@down.t()
    myx=(x+mlp).detach().numpy().astype("float32")

    # HF 单 token
    with torch.no_grad():
        o=txt(input_ids=torch.tensor([[TOK]],dtype=torch.long), output_hidden_states=True)
    hfx=o.hidden_states[1][0,-1].float().numpy()
    print("my single-token layer0 norm", np.linalg.norm(myx), "hf norm", np.linalg.norm(hfx))
    print("cosine", float(np.dot(myx,hfx)/(np.linalg.norm(myx)*np.linalg.norm(hfx)+1e-12)))
    print("my[:8]", np.round(myx[:8],4))
    print("hf[:8]", np.round(hfx[:8],4))

if __name__=="__main__":
    main()
