# 用 F:/Qwen-ASR/music/test1.mp3 做端到端对照：
#  1) librosa 读 mp3 -> 16k 单声道波形
#  2) 用官方 AutoProcessor 构造输入（内含 WhisperFeatureExtractor，提取 mel = 模型音频塔真实输入）
#  3) 把该 mel 转置为 [T,128] 存成 bin，供 C++ asr_main 直接消费（保证与 PyTorch 同一份 mel）
#  4) 跑 PyTorch 官方 generate 得到参考文本
import sys, numpy as np, librosa, torch
import qwen_asr.core.transformers_backend.modeling_qwen3_asr as M
from transformers import AutoProcessor

MODEL = r"F:/Qwen-ASR/modle"
MP3   = r"F:/Qwen-ASR/music/test1.mp3"
OUT   = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
MEL_BIN = OUT + r"\test1_mel.bin"

print("loading model ...")
model = M.Qwen3ASRForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).to("cpu").eval()
proc = AutoProcessor.from_pretrained(MODEL, fix_mistral_regex=True)
print("model loaded.")

# 1) 读音频
wav, sr = librosa.load(MP3, sr=16000, mono=True)
wav = wav.astype(np.float32)
print("wav", wav.shape, "sr", sr, "dur", round(len(wav)/sr, 3), "s")

# 2) 构造模型输入（processor 内部做 mel 提取 + 组装 audio_pad 提示）
msgs = [{"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
inputs = proc(text=[text], audio=[wav], return_tensors="pt", sampling_rate=sr)
input_features = inputs["input_features"][0]   # [128, T] 模型音频塔的真实输入
T = input_features.shape[-1]
print("input_features [128, T], T =", T, " (=%.2f s)" % (T/100.0))
print("input_ids", tuple(inputs["input_ids"].shape), "audio_pad count =",
      int((inputs["input_ids"] == 151676).sum()))

# 3) 存 mel bin：转置为 [T,128] 行主序 float32（与 asr_main 读入格式一致）
mel_np = input_features.cpu().numpy().astype(np.float32).T   # [T,128]
assert mel_np.shape[1] == 128, mel_np.shape
mel_np.tofile(MEL_BIN)
print("saved mel bin ->", MEL_BIN, mel_np.shape, "bytes", mel_np.size*4)

# 4) PyTorch 参考文本
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256)
gen = out.sequences[0][inputs["input_ids"].shape[1]:]
print("RAW GEN IDS:", gen.tolist()[:60])
ref_text = proc.decode(gen, skip_special_tokens=True)
print("PT REFERENCE TEXT:", repr(ref_text))
with open(OUT + r"\test1_pt_ref.txt", "w", encoding="utf-8") as f:
    f.write(ref_text)
print("done.")
