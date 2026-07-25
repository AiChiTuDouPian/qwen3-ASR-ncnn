import torch, numpy as np, soundfile as sf
import qwen_asr.core.transformers_backend.modeling_qwen3_asr as M
from transformers import AutoProcessor

MODEL = r"F:/Qwen-ASR/modle"
WAV = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_test.wav"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

print("loading model ...")
model = M.Qwen3ASRForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).to("cpu").eval()
proc = AutoProcessor.from_pretrained(MODEL, fix_mistral_regex=True)
print("model loaded.")

wav, sr = sf.read(WAV)
if wav.ndim > 1:
    wav = wav[:, 0]
print("wav", wav.shape, "sr", sr, "dur", len(wav) / sr)

msgs = [{"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
print("PROMPT:", repr(text))

inputs = proc(text=[text], audio=[wav], return_tensors="pt", sampling_rate=sr)
print("input_ids", inputs["input_ids"].shape, "audio_pad count =",
      int((inputs["input_ids"] == 151676).sum()))

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256)
gen = out.sequences[0][inputs["input_ids"].shape[1]:]
print("RAW GEN IDS:", gen.tolist()[:50])
print("TEXT (skip_special):", proc.decode(gen, skip_special_tokens=True))
print("TEXT (raw):", repr(proc.decode(gen, skip_special_tokens=False)))
