# 生成合成测试音频 + 提取 mel + 调官方 audio_tower 拿 golden audio embeddings
# 运行环境：cuda_env（可 import qwen_asr）；CPU 即可跑 audio_tower（很小）
import sys, os
import numpy as np
import torch

MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT_DIR   = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

sr = 16000
duration = 5.0
t = np.arange(int(sr*duration)) / sr
# 多频率正弦 + 轻微噪声（非真实语音，仅用于数值验证音频塔）
wav = (0.3*np.sin(2*np.pi*200*t) + 0.2*np.sin(2*np.pi*440*t)
       + 0.15*np.sin(2*np.pi*800*t) + 0.05*np.random.randn(len(t))).astype(np.float32)

try:
    import soundfile as sf
    sf.write(os.path.join(OUT_DIR, "_test.wav"), wav, sr)
except Exception as e:
    print("soundfile write failed:", e)

from transformers import WhisperFeatureExtractor
fe = WhisperFeatureExtractor.from_pretrained(MODEL_DIR)
mel = fe(wav, sampling_rate=sr, return_tensors="pt").input_features[0]  # [128, T]
T = mel.shape[-1]
print("mel shape", tuple(mel.shape), "T", T)

from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
print("loading model (cpu)...")
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32)
model = model.to("cpu")
model.eval()
at = model.thinker.audio_tower
at = at.to("cpu")
at.eval()

with torch.no_grad():
    # 官方 get_audio_features：input_features=[B,128,T], feature_attention_mask=[B,T]（1=有效）
    feat_mask = torch.ones((1, T), dtype=torch.long)
    audio_features = model.thinker.get_audio_features(
        mel[:, :T].unsqueeze(0).float(),
        feature_attention_mask=feat_mask,
    )
# 注意：get_audio_features 返回的是逐帧序列 [T_aftercnn, 1024]（每个 audio_pad token 对应一帧），
# 需要保存完整序列，不能用 [0]（那只取了第一帧）。
emb = audio_features.cpu().numpy().astype(np.float32)  # [T_aftercnn, 1024]
print("audio_emb shape", emb.shape, "norm mean", float(np.linalg.norm(emb, axis=-1).mean()))
emb.tofile(os.path.join(OUT_DIR, "_golden_audio_emb.bin"))
print("saved _golden_audio_emb.bin", emb.shape)
# 同时保存 mel 供 C++ 使用（转置为 [T, 128] 行主序）
mel_np = mel.cpu().numpy().astype(np.float32).T  # [T, 128]
mel_np.tofile(os.path.join(OUT_DIR, "_test_mel.bin"))
print("saved _test_mel.bin", mel_np.shape, "T_aftercnn should be",
      (((T-1)//2+1 - 1)//2+1 - 1)//2+1)
