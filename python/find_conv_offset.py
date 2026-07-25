# 在 ncnn conv .bin 中定位 HF 卷积权重的真实偏移（处理可能的 header / fp16）。
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower

def try_match(bin_bytes, hf_w, hf_b, as_fp16=False, skip_bytes=0):
    if as_fp16:
        arr = np.frombuffer(bin_bytes[skip_bytes:], dtype=np.float16).astype(np.float32)
    else:
        arr = np.frombuffer(bin_bytes[skip_bytes:], dtype=np.float32)
    need = hf_w.size + (hf_b.size if hf_b is not None else 0)
    if arr.size < need: return None, arr.size
    w = arr[:hf_w.size].reshape(hf_w.shape)
    b = arr[hf_w.size:hf_w.size+hf_b.size] if hf_b is not None else None
    cosw = float(np.dot(w.ravel(), hf_w.ravel())/(np.linalg.norm(w.ravel())*np.linalg.norm(hf_w.ravel())+1e-12))
    return (cosw, np.abs(w-hf_w).max()), arr.size

for fname, hf_mod, in_c, out_c, kh, kw in [
    ("audio_conv1.ncnn.bin", at.conv2d1, 1, 480, 3, 3),
    ("audio_conv2.ncnn.bin", at.conv2d2, 480, 480, 3, 3),
    ("audio_conv3.ncnn.bin", at.conv2d3, 480, 480, 3, 3)]:
    b = open(os.path.join(OUT, fname), "rb").read()
    hw = hf_mod.weight.detach().cpu().numpy().astype(np.float32)  # [out,in,kh,kw]
    hb = hf_mod.bias.detach().cpu().numpy().astype(np.float32)
    print(f"=== {fname}  filesize={len(b)}  hf_weight={hw.size} bias={hb.size} need_total={hw.size+hb.size} floats=={ (hw.size+hb.size)*4 }bytes")
    for as_fp16 in (False, True):
        for skip in (0, 241*4, 482*2, 8, 12, 16, 964):
            r, nsz = try_match(b, hw, hb, as_fp16, skip)
            if r is not None and r[0] > 0.99:
                print(f"   MATCH as_fp16={as_fp16} skip={skip}B  cos_w={r[0]:.5f} maxabs_w={r[1]:.4e}")
    print(f"   (no match found for {fname})")
