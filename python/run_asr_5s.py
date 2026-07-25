import torch, numpy as np, soundfile as sf
import qwen_asr.core.transformers_backend.modeling_qwen3_asr as M
from transformers import AutoProcessor

MODEL = r"F:/Qwen-ASR/modle"
WAV  = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_test.wav"
OUT  = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

# 1) 检查 wav 能量
wav, sr = sf.read(WAV)
if wav.ndim > 1: wav = wav[:, 0]
wav = wav.astype(np.float32)
rms = float(np.sqrt(np.mean(wav ** 2)))
print(f"[wav] sr={sr} samples={len(wav)} dur={len(wav)/sr:.2f}s rms={rms:.4f} max={np.abs(wav).max():.4f}")

# 2) 加载 model + processor
proc = AutoProcessor.from_pretrained(MODEL, fix_mistral_regex=True)
model = M.Qwen3ASRForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32).to("cpu").eval()

# 3) 提取 mel（与 processor 内部一致），保存为 [T,128] 行主序 bin
feats = proc.feature_extractor(wav, sampling_rate=sr, return_tensors="pt")
ft = feats.input_features[0].detach().cpu().numpy()
print("[feat] shape", ft.shape)
if ft.shape[0] == 128 and ft.ndim == 2:
    ft = ft.T  # -> [T,128]
assert ft.shape[1] == 128, ft.shape
np.ascontiguousarray(ft.astype(np.float32)).tofile(OUT + "/mel_5s.bin")
print(f"[saved] mel_5s.bin  T={ft.shape[0]}  ({ft.shape[0]*128*4} bytes)")

# 4) 标准 chat 推理
msgs = [{"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
inputs = proc(text=[text], audio=[wav], return_tensors="pt", sampling_rate=sr)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256)
gen = out.sequences[0][inputs["input_ids"].shape[1]:]
print("[standard] GEN IDS:", gen.tolist()[:50])
print("[standard] TEXT:", repr(proc.decode(gen, skip_special_tokens=False)))

# 5) 带 language=Chinese 提示
text2 = text + "language Chinese<asr_text>"
inputs2 = proc(text=[text2], audio=[wav], return_tensors="pt", sampling_rate=sr)
with torch.no_grad():
    out2 = model.generate(**inputs2, max_new_tokens=256)
gen2 = out2.sequences[0][inputs2["input_ids"].shape[1]:]
print("[zh] GEN IDS:", gen2.tolist()[:50])
print("[zh] TEXT:", repr(proc.decode(gen2, skip_special_tokens=False)))
