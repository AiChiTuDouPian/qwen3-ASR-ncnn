#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
算法级金标准验证（纯 PyTorch，不依赖 ncnn）：
用「手写 GQA 注意力 + interleaved RoPE + 残差」复现 Qwen3-ASR 的 decode 逻辑，
与官方 Qwen3ASRModel 对同一段音频输出的 token 串对比，
确认我们的拆分算法（与 C++ 将实现的一致）与官方一致。

若 token 串前缀高度吻合（前 N 个 token 一致），则证明 C++ 只需忠实翻译本脚本逻辑即可对齐。
"""
import sys, os, json
import torch

MODEL_DIR = "F:/Qwen-ASR/modle"
AUDIO = r"F:/Qwen-ASR/music/小皖 - 洛神赋-曹植_L (clip).mp3"

HIDDEN = 1024
NHEAD = 16
NKV = 8
HEAD_DIM = 128
NLAYERS = 28
INTER = 3072
VOCAB = 151936
EPS = 1e-6
ROPE_THETA = 1_000_000.0

from qwen_asr import Qwen3ASRModel
m = Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
root = m.model
thinker = root.thinker
txt = thinker.model
lm_w = thinker.lm_head.weight.data.float()  # [V,H]
emb_w = txt.embed_tokens.weight.data.float()

device = "cuda" if torch.cuda.is_available() else "cpu"
# 取层权重到 fp32 cpu
layers_w = []
for L in txt.layers:
    d = L.self_attn
    layers_w.append({
        "in_w": L.input_layernorm.weight.data.float(),
        "post_w": L.post_attention_layernorm.weight.data.float(),
        "q": d.q_proj.weight.data.float(),   # [H*128, H]
        "k": d.k_proj.weight.data.float(),   # [KV*128, H]
        "v": d.v_proj.weight.data.float(),
        "o": d.o_proj.weight.data.float(),   # [H, H*128]
        "gate": L.mlp.gate_proj.weight.data.float(),
        "up": L.mlp.up_proj.weight.data.float(),
        "down": L.mlp.down_proj.weight.data.float(),
    })
norm_w = txt.norm.weight.data.float()
eos_ids = set([151645])  # 简化：以 im_end 为停止


def rmsnorm(x, w):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + EPS) * w


def rope_interleaved(t, cos, sin):
    # t:[...,D]  D even
    te = t[..., 0::2]; to = t[..., 1::2]
    out = torch.empty_like(t)
    out[..., 0::2] = te * cos - to * sin
    out[..., 1::2] = to * cos + te * sin
    return out


def build_inv():
    return 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))


inv = build_inv()


def rope_for_pos(pos):
    t = pos * inv  # [D/2]
    return torch.cos(t), torch.sin(t)


@torch.no_grad()
def greedy_decode(token_ids, max_new=200):
    # token_ids: list[int] (prefill)
    seq = torch.tensor(token_ids, dtype=torch.long)
    # 缓存每层的 k/v: [npos, nkv, hd]
    kc = [torch.zeros(0, NKV, HEAD_DIM) for _ in range(NLAYERS)]
    vc = [torch.zeros(0, NKV, HEAD_DIM) for _ in range(NLAYERS)]
    npos = 0
    # prefill
    for i, tid in enumerate(seq.tolist()):
        x = emb_w[tid].clone()  # [H]
        cos, sin = rope_for_pos(i)
        for li in range(NLAYERS):
            w = layers_w[li]
            h = rmsnorm(x.unsqueeze(0), w["in_w"]).squeeze(0)  # [H]
            q = (h @ w["q"].t()).reshape(NHEAD, HEAD_DIM)       # [Hq,D]
            k = (h @ w["k"].t()).reshape(NKV, HEAD_DIM)
            v = (h @ w["v"].t()).reshape(NKV, HEAD_DIM)
            # rope on q/k (per head, interleaved, same cos/sin)
            q = rope_interleaved(q, cos, sin)
            k = rope_interleaved(k, cos, sin)
            # append cache
            kc[li] = torch.cat([kc[li], k.unsqueeze(0)], 0)  # [n+1, NKV, D]
            vc[li] = torch.cat([vc[li], v.unsqueeze(0)], 0)
            # attention (causal, full up to current)
            Kc = kc[li]; Vc = vc[li]  # [L,NKV,D]
            out_heads = []
            for hh in range(NHEAD):
                kvh = hh // (NHEAD // NKV)
                qh = q[hh:hh+1]          # [1,D]
                Kh = Kc[:, kvh:kvh+1, :]  # [L,1,D]
                Vh = Vc[:, kvh:kvh+1, :]
                scores = (qh.unsqueeze(1) @ Kh.transpose(1, 2)).squeeze() / (HEAD_DIM ** 0.5)  # [L]
                w_ = torch.softmax(scores, -1)
                o = (w_.unsqueeze(-1) * Vh.squeeze(1)).sum(0)  # [D]
                out_heads.append(o)
            attn = torch.cat(out_heads, -1)  # [H*128]
            ao = attn @ w["o"].t()           # [H]
            x = x + ao
            h2 = rmsnorm(x.unsqueeze(0), w["post_w"]).squeeze(0)
            g = h2 @ w["gate"].t(); u = h2 @ w["up"].t()
            dh = torch.nn.functional.silu(g) * u
            x = x + dh @ w["down"].t()
        npos += 1
    # last hidden -> norm -> lm_head
    x = rmsnorm(x.unsqueeze(0), norm_w).squeeze(0)
    logits = x @ lm_w.t()
    nxt = int(logits.argmax())
    gen = []
    for step in range(max_new):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        x = emb_w[nxt].clone()
        cos, sin = rope_for_pos(npos)
        for li in range(NLAYERS):
            w = layers_w[li]
            h = rmsnorm(x.unsqueeze(0), w["in_w"]).squeeze(0)
            q = (h @ w["q"].t()).reshape(NHEAD, HEAD_DIM)
            k = (h @ w["k"].t()).reshape(NKV, HEAD_DIM)
            v = (h @ w["v"].t()).reshape(NKV, HEAD_DIM)
            q = rope_interleaved(q, cos, sin); k = rope_interleaved(k, cos, sin)
            kc[li] = torch.cat([kc[li], k.unsqueeze(0)], 0)
            vc[li] = torch.cat([vc[li], v.unsqueeze(0)], 0)
            Kc = kc[li]; Vc = vc[li]
            out_heads = []
            for hh in range(NHEAD):
                kvh = hh // (NHEAD // NKV)
                qh = q[hh:hh+1]
                Kh = Kc[:, kvh:kvh+1, :]; Vh = Vc[:, kvh:kvh+1, :]
                scores = (qh.unsqueeze(1) @ Kh.transpose(1, 2)).squeeze() / (HEAD_DIM ** 0.5)
                w_ = torch.softmax(scores, -1)
                o = (w_.unsqueeze(-1) * Vh.squeeze(1)).sum(0)
                out_heads.append(o)
            attn = torch.cat(out_heads, -1)
            ao = attn @ w["o"].t()
            x = x + ao
            h2 = rmsnorm(x.unsqueeze(0), w["post_w"]).squeeze(0)
            g = h2 @ w["gate"].t(); u = h2 @ w["up"].t()
            dh = torch.nn.functional.silu(g) * u
            x = x + dh @ w["down"].t()
        npos += 1
        x = rmsnorm(x.unsqueeze(0), norm_w).squeeze(0)
        logits = x @ lm_w.t()
        nxt = int(logits.argmax())
    return gen


# ---- 官方输出 ----
print("== 官方 Qwen3ASRModel 输出 ==")
pcm = None
try:
    import librosa
    y, sr = librosa.load(AUDIO, sr=16000)
    pcm = y.astype("float32")
except Exception as e:
    print("librosa load fail:", e)
    sys.exit(1)
from qwen_asr import Qwen3ASRProcessor
proc = Qwen3ASRProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
# 取官方转写 token 串
with torch.no_grad():
    out_ids = m._infer_asr_transformers  # 内部
# 简化：直接用官方 transcribe 拿文本，再用我们的 tokenizer 反推
official_text = m.transcribe(pcm, max_new_tokens=200)
print("official text:", official_text)

# 我们手写 decode 需要与官方同样的 prompt 模板（audio_start/audio_pad/audio_end 等）
# 这里先验证「算法结构」：用一段固定 prompt（不含音频）测贪心 decode 是否能复现官方续写
# 用官方 tokenize 一个系统 prompt，跑我们 decode，对比官方对该 prompt 的续写前若干 token
from transformers import AutoTokenizer
# 用 processor 的 tokenizer
tok = proc.tokenizer if hasattr(proc, "tokenizer") else None
print("processor tokenizer:", type(tok))
