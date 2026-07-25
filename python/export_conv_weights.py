# 导出 Qwen3-ASR 音频塔 3 个卷积层权重为纯 fp32 .bin（绕过 pnnx，规避其导出损坏问题）。
# 每个文件格式：weight [out_c, in_c, 3, 3] 行主序 (fp32) + bias [out_c] (fp32)。
# 直接对齐 HF Conv2d：out[b,oc,h,w] = bias[oc] + sum_{ic,ky,kx} W[oc,ic,ky,kx]*in[b,ic, h*s+ky-p, w*s+kx-p]
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower

specs = [("audio_conv1_w.bin", at.conv2d1, 1, 480),
         ("audio_conv2_w.bin", at.conv2d2, 480, 480),
         ("audio_conv3_w.bin", at.conv2d3, 480, 480)]
for fname, mod, in_c, out_c in specs:
    w = mod.weight.detach().cpu().numpy().astype(np.float32).reshape(out_c, in_c, 3, 3)
    b = mod.bias.detach().cpu().numpy().astype(np.float32)
    assert w.shape == (out_c, in_c, 3, 3), w.shape
    assert b.shape == (out_c,), b.shape
    blob = np.concatenate([w.ravel(), b.ravel()]).astype(np.float32)
    blob.tofile(os.path.join(OUT, fname))
    print(f"[ok] {fname}: weight {w.shape} bias {b.shape}  -> {blob.size} floats")
print("done")
