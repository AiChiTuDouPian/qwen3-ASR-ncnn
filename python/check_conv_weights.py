# 校验 ncnn 卷积图权重是否与 HF state_dict 一致。
# ncnn .bin 顺序：每个带权重的层，先 weight [out_c, in_c, kh, kw] 再 bias [out_c]（若 bias_term=1）。
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower

def read_ncnn_conv(binpath, in_c, out_c, kh, kw, has_bias):
    data = np.fromfile(binpath, np.float32)
    wlen = out_c * in_c * kh * kw
    w = data[:wlen].reshape(out_c, in_c, kh, kw)
    b = data[wlen:wlen+out_c] if has_bias else None
    return w, b

layers = [("audio_conv1.ncnn.bin", at.conv2d1, 1, 480, 3, 3, True),
          ("audio_conv2.ncnn.bin", at.conv2d2, 480, 480, 3, 3, True),
          ("audio_conv3.ncnn.bin", at.conv2d3, 480, 480, 3, 3, True)]

for fname, hf_mod, in_c, out_c, kh, kw, has_bias in layers:
    w, b = read_ncnn_conv(os.path.join(OUT, fname), in_c, out_c, kh, kw, has_bias)
    hw = hf_mod.weight.detach().cpu().numpy()  # [out_c, in_c, kh, kw]
    hb = hf_mod.bias.detach().cpu().numpy() if has_bias else None
    print(f"=== {fname} ===")
    print(f"  ncnn_w shape={w.shape} hf_w shape={hw.shape}")
    print(f"  weight maxabs diff = {np.abs(w-hw).max():.4e}   cos={np.dot(w.ravel(),hw.ravel())/(np.linalg.norm(w.ravel())*np.linalg.norm(hw.ravel())+1e-12):.6f}")
    if has_bias:
        print(f"  bias   maxabs diff = {np.abs(b-hb).max():.4e}   cos={np.dot(b.ravel(),hb.ravel())/(np.linalg.norm(b.ravel())*np.linalg.norm(hb.ravel())+1e-12):.6f}")
