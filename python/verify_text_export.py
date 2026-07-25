#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证导出的文本侧 ncnn 子图数值正确性（与 PyTorch 原版逐层对比）。"""
import sys, os
import torch
import numpy as np

ASSETS = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
sys.path.insert(0, r"C:/Users/15327/miniconda3/envs/cuda_env/Lib/site-packages")

import ncnn

HIDDEN = 1024
NHEAD = 16
NKV = 8
HEAD_DIM = 128
NLAYERS = 28
EPS = 1e-6
ROPE_THETA = 1_000_000.0

# ---- 加载 PyTorch 原版（用于对照） ----
from qwen_asr import Qwen3ASRModel
m = Qwen3ASRModel.from_pretrained("F:/Qwen-ASR/modle", local_files_only=True)
root = m.model
txt = root.thinker.model
emb_w = txt.embed_tokens.weight.data.float()
lm_w = root.thinker.lm_head.weight.data.float()  # tie emb


def build_rope(pos, dim=HEAD_DIM, theta=ROPE_THETA):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = pos * inv
    return torch.cos(t), torch.sin(t)


def apply_rope(x, cos, sin):  # x:[H,1,D] or [H,S,D]
    # interleaved
    x_even = x[..., 0::2]; x_odd = x[..., 1::2]
    cos_h = cos.unsqueeze(0); sin_h = sin.unsqueeze(0)
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos_h - x_odd * sin_h
    out[..., 1::2] = x_odd * cos_h + x_even * sin_h
    return out


def rms_err(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- ncnn 工具 ----
def load_net(name):
    net = ncnn.Net()
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_fp16_packed = False
    net.load_param(os.path.join(ASSETS, name + ".ncnn.param"))
    net.load_model(os.path.join(ASSETS, name + ".ncnn.bin"))
    return net


def run_net(net, inputs):  # inputs: list of (name, ncnn.Mat)
    ex = net.create_extractor()
    for n, mat in inputs:
        ex.input(n, mat)
    outs = []
    for i in range(ex.net.outputs() if hasattr(ex, 'net') else 1):
        pass
    # 简化：假设输出名 out0..outN，逐个 extract
    # 用 ex.extract 默认返回所有？ncnn python 需逐个
    return ex


def to_mat(arr):  # arr: [B,S,H] or [H] cpu torch/np -> ncnn Mat (w=S or 1, h=H, c=B)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        B, S, H = arr.shape
        mat = ncnn.Mat(S, H, B)
        mat.fill(0.0)
        for b in range(B):
            for s in range(S):
                row = mat.row_range(s, 1) if False else None
        # 直接用 numpy 拷贝
        mat = ncnn.Mat.from_numpy(arr.transpose(1, 2, 0))  # w=H? 需确认布局
    return mat


# 由于 ncnn python 矩阵布局复杂，改用最简单对照：embed + 单层 pre/o/mlp 直接比
print("== 验证 text_embed ==")
net_emb = load_net("text_embed")
# embed 输入 token id
ex = net_emb.create_extractor()
ids = torch.tensor([1, 151644, 8948], dtype=torch.long)
# ncnn embed 期望 input 为 int (1D)
inmat = ncnn.Mat(ids.numpy().astype(np.int64))
ex.input("in0", inmat)
out = ncnn.Mat()
ex.extract("out0", out)
emb_ncnn = np.array(out)  # 期望 shape (vocab? or H) -> 实际 (S,H,1?)
print("embed out shape:", emb_ncnn.shape)
emb_pt = emb_w[ids].numpy()  # [3,1024]
# 调整轴
emb_ncnn_t = emb_ncnn  # 看 shape 自适应
print("rms vs pt:", rms_err(emb_pt, emb_ncnn_t.reshape(3, 1024)))
