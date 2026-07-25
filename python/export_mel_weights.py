# 从 HF WhisperFeatureExtractor 精确导出 C++ 需要的权重：
#  - hann_window.bin : torch.hann_window(400)  (400 float32, periodic=True, 与模型 STFT 同一窗)
#  - mel_filters.bin : extractor.mel_filters   (128 x 201 float32, slaney norm/mel)
import os, numpy as np, torch
from transformers import WhisperFeatureExtractor

MODEL = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

fe = WhisperFeatureExtractor.from_pretrained(MODEL)
print("type:", type(fe).__name__)
print("mel_filters shape:", tuple(fe.mel_filters.shape), "n_fft", fe.n_fft, "hop", fe.hop_length,
      "sr", fe.sampling_rate, "n_mels", fe.mel_filters.shape[0])

# Hann 窗（与 torch.stft 默认一致：periodic=True）
hann = torch.hann_window(fe.n_fft)  # [400]
print("hann[0..3]:", hann[:4].tolist(), "hann[399]:", hann[-1].item())

os.makedirs(OUT, exist_ok=True)
hann.cpu().numpy().astype(np.float32).tofile(os.path.join(OUT, "hann_window.bin"))
# C++ 需要 mel×freq 行主序 [128, 201]，导出转置
mel_t = fe.mel_filters.T.astype(np.float32)   # [128, 201]
mel_t.tofile(os.path.join(OUT, "mel_filters.bin"))

print("wrote hann_window.bin (", hann.numel()*4, "bytes ) and mel_filters.bin (", mel_t.size*4, "bytes )")
print("mel_filters.T shape:", tuple(mel_t.shape))
