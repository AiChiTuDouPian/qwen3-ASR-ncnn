#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export_audio.py — 导出 Qwen3-ASR 音频塔到 ncnn 子图 + 权重 bin。

音频塔结构（与 HF Qwen3ASRAudioEncoder 对齐）：
  input : mel [B,1,128,T]  (128 mel bins, T frames)
  conv2d1/2/3 : Conv2d(480,1/480,3,stride=2,pad=1) + GELU   -> [B,480,16,T']
  conv_out    : Linear(480*16=7680, 896)
  + SinusoidsPositionEmbedding(896)  (现算，不需权重)
  ln_post(896,LayerNorm) -> proj1(896,gelu) -> proj2(896->1024)
  18 × encoder layer:
     self_attn_layer_norm(896,LayerNorm) -> q/k/v proj(896->896, bias) -> window-attn(14 heads, head_dim=64, MHA, scale=1/8) -> out_proj(896->896,bias)
     residual + ; final_layer_norm(896,LayerNorm) -> fc1(896->3584) -> gelu -> fc2(3584->896); residual +
  输出 : [T', 1024]  audio embeddings（注入文本 decoder 的 audio_pad 位置）

导出（与文本侧同范式：线性层走 ncnn，注意力/RoPE/残差在 C++ 复现）：
  audio_conv.ncnn        conv2d1+gelu+conv2d2+gelu+conv2d3+gelu  输入 [1,1,128,T] 输出 [1,480,16,T']
  audio_post.ncnn        ln_post + proj1 + gelu + proj2          输入 [1,1,896] 输出 [1,1,1024]
  audio_{NN}_pre.ncnn    self_attn_layer_norm + q/k/v proj      输入 [1,1,896] 输出 q[896]/k[896]/v[896]
  audio_{NN}_o.ncnn      out_proj                                输入 [1,1,896] 输出 [1,1,896]
  audio_{NN}_mlp.ncnn    final_layer_norm + fc1 + gelu + fc2     输入 [1,1,896] 输出 [1,1,896]

需在 cuda_env 运行（qwen_asr + pnnx 在此环境）。
"""
import os, sys, json, subprocess
import torch
import torch.nn as nn
import numpy as np

MODEL_DIR = "F:/Qwen-ASR/modle"
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
PNNX = r"C:/Users/15327/miniconda3/envs/cuda_env/Lib/site-packages/pnnx/pnnx.exe"

A_DMODEL = 896
A_HEADS = 14
A_FFN = 3584
A_LAYERS = 18
A_OUT = 1024   # proj2 输出 -> 文本 hidden
MEL = 128

os.makedirs(OUT, exist_ok=True)


def load_model():
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(MODEL_DIR, dtype=torch.float32, local_files_only=True)
    return m.model  # Qwen3ASRForConditionalGeneration


def pnnx_one(pt, param, binf, shapes, fp16=False, optlevels=(0, 1, 2)):
    shapes_str = ",".join(shapes)
    for lvl in optlevels:
        for f in (param, binf):
            try: os.remove(f)
            except FileNotFoundError: pass
        for attempt in range(1, 31):
            cmd = [PNNX, pt, f"inputshape={shapes_str}",
                   f"ncnnparam={param}", f"ncnnbin={binf}", f"optlevel={lvl}"]
            if fp16: cmd.append("fp16=1")
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            produced = os.path.exists(binf) and os.path.getsize(binf) > 0
            if produced:
                print(f"  [pnnx ok] {os.path.basename(param)} optlevel={lvl} attempt={attempt}", flush=True)
                return True
            rc = r.returncode
            if rc not in (0, 3221226505, -999):
                print(f"  [pnnx ERR] {os.path.basename(param)} rc={rc}\n{r.stderr[-2000:]}", flush=True)
                if attempt >= 2: return False
    print(f"  [pnnx FAIL] {os.path.basename(param)} exhausted", flush=True)
    return False


class LayerNormWrap(nn.Module):
    def __init__(self, w, b, eps=1e-5):
        super().__init__()
        self.register_buffer("w", w.clone().detach().float())
        self.register_buffer("b", b.clone().detach().float())
        self.eps = eps
    def forward(self, x):  # [B,S,D]
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.w + self.b


def export_conv(name, conv_module, inshape):
    # 导出单个 Conv2d 为纯 ncnn 图（GELU 由 C++ 在层间做）
    traced = torch.jit.trace(conv_module, (torch.randn(*inshape, dtype=torch.float32),), strict=False, check_trace=False)
    pt = os.path.join(OUT, name + ".pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, name + ".ncnn.param"), os.path.join(OUT, name + ".ncnn.bin"),
             ["[" + ",".join(str(s) for s in inshape) + "]f32"], fp16=False, optlevels=(2,))
    del traced


class AudioPost(nn.Module):
    def __init__(self, at):
        super().__init__()
        self.ln = LayerNormWrap(at.ln_post.weight.data, at.ln_post.bias.data)
        self.p1 = nn.Linear(A_DMODEL, A_DMODEL, bias=True); self.p1.weight.data.copy_(at.proj1.weight.data.float()); self.p1.bias.data.copy_(at.proj1.bias.data.float())
        self.p2 = nn.Linear(A_DMODEL, A_OUT, bias=True); self.p2.weight.data.copy_(at.proj2.weight.data.float()); self.p2.bias.data.copy_(at.proj2.bias.data.float())
    def forward(self, x):  # [1,1,896]
        x = self.ln(x)
        x = self.p1(x); x = torch.nn.functional.gelu(x); x = self.p2(x)
        return x


class AudioConvOut(nn.Module):
    def __init__(self, at):
        super().__init__()
        # conv_out: Linear(480*16=7680 -> 896)，无 bias
        self.fc = nn.Linear(480 * 16, A_DMODEL, bias=False)
        self.fc.weight.data.copy_(at.conv_out.weight.data.float())
    def forward(self, x):  # x: [1,1,7680]
        return self.fc(x)


class AudioPre(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.ln = LayerNormWrap(layer.self_attn_layer_norm.weight.data, layer.self_attn_layer_norm.bias.data)
        d = layer.self_attn
        self.q = nn.Linear(A_DMODEL, A_DMODEL, bias=True); self.q.weight.data.copy_(d.q_proj.weight.data.float()); self.q.bias.data.copy_(d.q_proj.bias.data.float())
        self.k = nn.Linear(A_DMODEL, A_DMODEL, bias=True); self.k.weight.data.copy_(d.k_proj.weight.data.float()); self.k.bias.data.copy_(d.k_proj.bias.data.float())
        self.v = nn.Linear(A_DMODEL, A_DMODEL, bias=True); self.v.weight.data.copy_(d.v_proj.weight.data.float()); self.v.bias.data.copy_(d.v_proj.bias.data.float())
    def forward(self, x):  # [1,1,896]
        h = self.ln(x)
        q = self.q(h); k = self.k(h); v = self.v(h)
        # 拼接为单输出，避免多输出 blob 在部分 optlevel 下无法 extract 的问题
        return torch.cat([q, k, v], dim=-1)  # [1,1, 3*896]


class AudioO(nn.Module):
    def __init__(self, layer):
        super().__init__()
        d = layer.self_attn
        self.o = nn.Linear(A_DMODEL, A_DMODEL, bias=True); self.o.weight.data.copy_(d.out_proj.weight.data.float()); self.o.bias.data.copy_(d.out_proj.bias.data.float())
    def forward(self, a):  # [1,1,896]
        return self.o(a)


class AudioMLP(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.ln = LayerNormWrap(layer.final_layer_norm.weight.data, layer.final_layer_norm.bias.data)
        m = layer
        self.fc1 = nn.Linear(A_DMODEL, A_FFN, bias=True); self.fc1.weight.data.copy_(m.fc1.weight.data.float()); self.fc1.bias.data.copy_(m.fc1.bias.data.float())
        self.fc2 = nn.Linear(A_FFN, A_DMODEL, bias=True); self.fc2.weight.data.copy_(m.fc2.weight.data.float()); self.fc2.bias.data.copy_(m.fc2.bias.data.float())
    def forward(self, x):  # [1,1,896]
        h = self.ln(x)
        return self.fc2(torch.nn.functional.gelu(self.fc1(h)))


def export_audio(model):
    at = model.thinker.audio_tower
    txt = model.thinker.model
    # 1) conv
    conv = AudioConv(at)
    traced = torch.jit.trace(conv, (torch.randn(1, 1, MEL, 300, dtype=torch.float32),), strict=False, check_trace=False)
    pt = os.path.join(OUT, "audio_conv.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "audio_conv.ncnn.param"), os.path.join(OUT, "audio_conv.ncnn.bin"), ["[1,1,128,300]f32"], fp16=False)
    del traced, conv

    # 1.5) conv_out: Linear(7680 -> 896)
    convout = AudioConvOut(at)
    traced = torch.jit.trace(convout, (torch.randn(1, 1, 480 * 16, dtype=torch.float32),), strict=False, check_trace=False)
    pt = os.path.join(OUT, "audio_conv_out.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "audio_conv_out.ncnn.param"), os.path.join(OUT, "audio_conv_out.ncnn.bin"), ["[1,1,7680]f32"], fp16=False)
    del traced, convout

    # 2) post
    post = AudioPost(at)
    traced = torch.jit.trace(post, (torch.randn(1, 1, A_DMODEL, dtype=torch.float32),), strict=False, check_trace=False)
    pt = os.path.join(OUT, "audio_post.pt"); traced.save(pt)
    pnnx_one(pt, os.path.join(OUT, "audio_post.ncnn.param"), os.path.join(OUT, "audio_post.ncnn.bin"), ["[1,1,896]f32"], fp16=False)
    del traced, post

    # 3) per-layer encoder
    for i, layer in enumerate(at.layers):
        tag = f"{i:02d}"
        pre = AudioPre(layer)
        traced = torch.jit.trace(pre, (torch.randn(1, 1, A_DMODEL, dtype=torch.float32),), strict=False, check_trace=False)
        pt = os.path.join(OUT, f"audio_{tag}_pre.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"audio_{tag}_pre.ncnn.param"), os.path.join(OUT, f"audio_{tag}_pre.ncnn.bin"), ["[1,1,896]f32"], fp16=False)
        del traced, pre
        oo = AudioO(layer)
        traced = torch.jit.trace(oo, (torch.randn(1, 1, A_DMODEL, dtype=torch.float32),), strict=False)
        pt = os.path.join(OUT, f"audio_{tag}_o.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"audio_{tag}_o.ncnn.param"), os.path.join(OUT, f"audio_{tag}_o.ncnn.bin"), ["[1,1,896]f32"], fp16=False)
        del traced, oo
        mlp = AudioMLP(layer)
        traced = torch.jit.trace(mlp, (torch.randn(1, 1, A_DMODEL, dtype=torch.float32),), strict=False, check_trace=False)
        pt = os.path.join(OUT, f"audio_{tag}_mlp.pt"); traced.save(pt)
        pnnx_one(pt, os.path.join(OUT, f"audio_{tag}_mlp.ncnn.param"), os.path.join(OUT, f"audio_{tag}_mlp.ncnn.bin"), ["[1,1,896]f32"], fp16=False)
        del traced, mlp
        print(f"  [audio layer {tag}] exported")
    print("  [audio] all subgraphs exported ->", OUT)


if __name__ == "__main__":
    print("== loading model (float32) ==")
    model = load_model()
    print("== exporting 3 conv layers (GELU done in C++) ==")
    at = model.thinker.audio_tower
    c1 = nn.Conv2d(1, 480, 3, 2, padding=1, bias=True)
    c1.weight.data.copy_(at.conv2d1.weight.data.float()); c1.bias.data.copy_(at.conv2d1.bias.data.float())
    c2 = nn.Conv2d(480, 480, 3, 2, padding=1, bias=True)
    c2.weight.data.copy_(at.conv2d2.weight.data.float()); c2.bias.data.copy_(at.conv2d2.bias.data.float())
    c3 = nn.Conv2d(480, 480, 3, 2, padding=1, bias=True)
    c3.weight.data.copy_(at.conv2d3.weight.data.float()); c3.bias.data.copy_(at.conv2d3.bias.data.float())
    # conv1 [1,1,128,T]->[1,480,64,T']；conv2 [1,480,64,T']->[1,480,32,T'']；conv3 [1,480,32,T'']->[1,480,16,T''']
    export_conv("audio_conv1", c1, [1, 1, 128, 300])
    export_conv("audio_conv2", c2, [1, 480, 64, 300])
    export_conv("audio_conv3", c3, [1, 480, 32, 150])
    # 清理 pnnx/pt 中间产物，仅保留 .ncnn.bin / .ncnn.param
    import glob
    for ext in ("*.pnnx.bin", "*.pnnx.onnx", "*.pnnx.param", "*.pt", "*_pnnx.py", "*_ncnn.py"):
        for f in glob.glob(os.path.join(OUT, ext)):
            try: os.remove(f)
            except OSError: pass
    print("== done ==")
