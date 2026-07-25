#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export_qwen3_asr.py  —  将本地 Qwen/Qwen3-ASR (F:/Qwen-ASR/modle) 转换为 ncnn 子图。

设计原则（参考 Youtu-VL 已验证范式 + ncnn_llm 结构）：
  * 线性层（proj / embed / lm_head / conv / ffn）导出为 ncnn 子图（pnnx）。
  * 注意力 / RoPE / KV-cache / 残差 / RMSNorm 在 C++ 端以 fp32 精确复现，
    保证与 PyTorch 原版逐位一致，且跨平台编译稳定。
  * 音频塔用 HF 同款 chunk(100 帧) + window(≈104 token) 局部注意力，支持任意长度音频。
  * 全程 fp32（optlevel 2->1->0，fp16=0），不涉及 ncnn 实验性 kvcache 特性。

本脚本先实现【文本侧】：
  text_embed.ncnn        token id -> hidden
  decoder_{NN}_pre.ncnn  RMSNorm + q/k/v 投影 (S=1)
  decoder_{NN}_o.ncnn    o_proj
  decoder_{NN}_mlp.ncnn  RMSNorm + SwiGLU MLP
  lm_head.ncnn           hidden -> logits (与 embed 共享权重)
  model.json / vocab.txt / merges.txt

音频侧（audio_conv / audio_encoder）在 export_audio.py 中补齐。
"""

import os, sys, json, subprocess, math
import torch
import torch.nn as nn

MODEL_DIR = "F:/Qwen-ASR/modle"
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
PNNX = r"C:/Users/15327/miniconda3/envs/cuda_env/Lib/site-packages/pnnx/pnnx.exe"

HIDDEN = 1024
NLAYERS = 28
NHEAD = 16
NKV = 8
HEAD_DIM = 128
INTER = 3072
VOCAB = 151936
EPS = 1e-6
ROPE_THETA = 1_000_000.0

os.makedirs(OUT, exist_ok=True)


# ---------- 加载模型（本地，不下载） ----------
def load_model():
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    return m.model  # Qwen3ASRForConditionalGeneration


# ---------- pnnx 调用（直接调 pnnx.exe，optlevel 降级链 + ASLR 重试） ----------
import time
def pnnx_one(pt, param, binf, shapes, fp16=False, optlevels=(2, 1, 0)):
    shapes_str = ",".join(shapes)
    for lvl in optlevels:
        for f in (param, binf):
            try:
                os.remove(f)
            except FileNotFoundError:
                pass
        # ASLR 偶发栈溢出（0xC0000409 / 3221226505），重试直到成功
        for attempt in range(1, 31):
            cmd = [PNNX, pt, f"inputshape={shapes_str}",
                   f"ncnnparam={param}", f"ncnnbin={binf}", f"optlevel={lvl}"]
            if fp16:
                cmd.append("fp16=1")
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            produced = os.path.exists(binf) and os.path.getsize(binf) > 0
            if produced:
                print(f"  [pnnx ok] {os.path.basename(param)} optlevel={lvl} attempt={attempt}", flush=True)
                return True
            rc = r.returncode
            if rc not in (0, 3221226505, -999):
                print(f"  [pnnx ERR] {os.path.basename(param)} rc={rc}\n{r.stderr[-2000:]}", flush=True)
                if attempt >= 2:
                    return False
        print(f"  [pnnx FAIL] {os.path.basename(param)} optlevel={lvl} exhausted", flush=True)
        return False


# ---------- RMSNorm（用标准 torch op 表达，pnnx 可转 ncnn） ----------
class RMSNormWrap(nn.Module):
    def __init__(self, w, eps=EPS):
        super().__init__()
        self.register_buffer("w", w.clone().detach())
        self.eps = eps
    def forward(self, x):
        # x: [B,S,H]
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * self.w


# ---------- decoder pre: RMSNorm + q/k/v 投影 ----------
class DecoderPre(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.norm = RMSNormWrap(layer.input_layernorm.weight.data.float(), EPS)
        d = layer.self_attn
        self.q = nn.Linear(HIDDEN, NHEAD * HEAD_DIM, bias=False)
        self.k = nn.Linear(HIDDEN, NKV * HEAD_DIM, bias=False)
        self.v = nn.Linear(HIDDEN, NKV * HEAD_DIM, bias=False)
        self.q.weight.data.copy_(d.q_proj.weight.data.float())
        self.k.weight.data.copy_(d.k_proj.weight.data.float())
        self.v.weight.data.copy_(d.v_proj.weight.data.float())
    def forward(self, x):  # x:[1,1,H]
        h = self.norm(x)
        q = self.q(h).reshape(1, 1, NHEAD, HEAD_DIM).permute(0, 2, 1, 3)  # [1,H,1,128]
        k = self.k(h).reshape(1, 1, NKV, HEAD_DIM).permute(0, 2, 1, 3)
        v = self.v(h).reshape(1, 1, NKV, HEAD_DIM).permute(0, 2, 1, 3)
        return q, k, v


class DecoderO(nn.Module):
    def __init__(self, layer):
        super().__init__()
        d = layer.self_attn
        self.o = nn.Linear(NHEAD * HEAD_DIM, HIDDEN, bias=False)
        self.o.weight.data.copy_(d.o_proj.weight.data.float())
    def forward(self, attn):  # attn:[1,1,H*128]
        return self.o(attn)


class DecoderMLP(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.norm = RMSNormWrap(layer.post_attention_layernorm.weight.data.float(), EPS)
        m = layer.mlp
        self.gate = nn.Linear(HIDDEN, INTER, bias=False)
        self.up = nn.Linear(HIDDEN, INTER, bias=False)
        self.down = nn.Linear(INTER, HIDDEN, bias=False)
        self.gate.weight.data.copy_(m.gate_proj.weight.data.float())
        self.up.weight.data.copy_(m.up_proj.weight.data.float())
        self.down.weight.data.copy_(m.down_proj.weight.data.float())
    def forward(self, x):  # x:[1,1,H]
        h = self.norm(x)
        return self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))


def export_text(model):
    thinker = model.thinker
    txt = thinker.model           # Qwen3ASRThinkerTextModel
    lm_head = thinker.lm_head

    # 1) embed
    emb_w = txt.embed_tokens.weight.data.float().detach().clone()
    class EmbWrap(nn.Module):
        def forward(self, ids):  # ids:[S] long
            return torch.nn.functional.embedding(ids, emb_w)
    e = EmbWrap()
    traced = torch.jit.trace(e, (torch.randint(0, 1000, (1,), dtype=torch.long),), strict=False)
    pt = os.path.join(OUT, "text_embed.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "text_embed.ncnn.param"), os.path.join(OUT, "text_embed.ncnn.bin"),
             ["[1]i64"], fp16=False)
    del traced, e

    # 2) lm_head (tie embed)
    class LmWrap(nn.Module):
        def forward(self, h):  # h:[1,1,H]
            return (h.float() @ emb_w.t())
    lw = LmWrap()
    traced = torch.jit.trace(lw, (torch.randn(1, 1, HIDDEN, dtype=torch.float32),), strict=False)
    pt = os.path.join(OUT, "lm_head.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "lm_head.ncnn.param"), os.path.join(OUT, "lm_head.ncnn.bin"),
             ["[1,1,1024]f32"], fp16=False)
    del traced, lw

    # 3) per-layer decoder
    for i, layer in enumerate(txt.layers):
        tag = f"{i:02d}"
        # pre
        pre = DecoderPre(layer)
        traced = torch.jit.trace(pre, (torch.randn(1, 1, HIDDEN, dtype=torch.float32),), strict=False, check_trace=False)
        pt = os.path.join(OUT, f"decoder_{tag}_pre.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"decoder_{tag}_pre.ncnn.param"), os.path.join(OUT, f"decoder_{tag}_pre.ncnn.bin"),
                 ["[1,1,1024]f32"], fp16=False)
        del traced, pre
        # o (attn_flat = NHEAD*HEAD_DIM = 16*128 = 2048)
        oo = DecoderO(layer)
        traced = torch.jit.trace(oo, (torch.randn(1, 1, NHEAD * HEAD_DIM, dtype=torch.float32),), strict=False)
        pt = os.path.join(OUT, f"decoder_{tag}_o.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"decoder_{tag}_o.ncnn.param"), os.path.join(OUT, f"decoder_{tag}_o.ncnn.bin"),
                 ["[1,1,2048]f32"], fp16=False)
        del traced, oo
        # mlp
        mlp = DecoderMLP(layer)
        traced = torch.jit.trace(mlp, (torch.randn(1, 1, HIDDEN, dtype=torch.float32),), strict=False)
        pt = os.path.join(OUT, f"decoder_{tag}_mlp.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"decoder_{tag}_mlp.ncnn.param"), os.path.join(OUT, f"decoder_{tag}_mlp.ncnn.bin"),
                 ["[1,1,1024]f32"], fp16=False)
        del traced, mlp
        # q_norm / k_norm（Qwen3 在 RoPE 前对 q/k 每个 head 做 RMSNorm，eps=1e-6）
        qnw = layer.self_attn.q_norm.weight.data.float().cpu().contiguous().numpy().astype("float32")
        knw = layer.self_attn.k_norm.weight.data.float().cpu().contiguous().numpy().astype("float32")
        qnw.tofile(os.path.join(OUT, f"decoder_{tag}_qnorm.bin"))
        knw.tofile(os.path.join(OUT, f"decoder_{tag}_knorm.bin"))
        print(f"  [layer {tag}] exported")

    # 4) final norm (导出为小图，C++ 也可做；这里导出 RMSNorm 图)
    norm = txt.norm
    class NormWrap(nn.Module):
        def forward(self, x):
            return RMSNormWrap(norm.weight.data.float(), EPS)(x)
    nw = NormWrap()
    traced = torch.jit.trace(nw, (torch.randn(1, 1, HIDDEN, dtype=torch.float32),), strict=False)
    pt = os.path.join(OUT, "decoder_norm.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "decoder_norm.ncnn.param"), os.path.join(OUT, "decoder_norm.ncnn.bin"),
             ["[1,1,1024]f32"], fp16=False)

    # 5) 直接落盘 embed.bin / norm.bin（C++ 持有权重做 lm_head tie + final norm）
    emb_w = txt.embed_tokens.weight.data.float().cpu().contiguous()
    emb_w.numpy().astype("float32").tofile(os.path.join(OUT, "embed.bin"))
    norm.weight.data.float().cpu().contiguous().numpy().astype("float32").tofile(os.path.join(OUT, "norm.bin"))
    print("  [text] embed.bin / norm.bin written")
    print("  [text] all subgraphs exported ->", OUT)


if __name__ == "__main__":
    print("== loading model ==")
    model = load_model()
    print("== exporting text side ==")
    export_text(model)
    print("== done ==")
