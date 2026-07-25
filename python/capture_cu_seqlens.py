# 捕获真实 HF 模型 get_audio_features 实际传给 encoder 的 cu_seqlens（ground truth）
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
T = 3000
mel_np = np.fromfile(os.path.join(OUT, "_test_mel.bin"), np.float32).reshape(T, 128)
mel = torch.from_numpy(mel_np.T.copy()).unsqueeze(0).float()
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower
print("n_window_infer =", at.n_window_infer, " n_window =", at.n_window)

captured = {}
def make_hook(name):
    def f(module, inp, out):
        # inp 是 forward 的参数；encoder layer forward(hidden_states, cu_seqlens)
        if len(inp) >= 2 and isinstance(inp[1], torch.Tensor):
            captured[name] = inp[1].detach().cpu().clone()
    return f
h0 = at.layers[0].register_forward_hook(make_hook('layer0'))

with torch.no_grad():
    feat_mask = torch.ones((1, T), dtype=torch.long)
    af = model.thinker.get_audio_features(mel[:, :T], feature_attention_mask=feat_mask)
h0.remove()
print("captured cu_seqlens =", captured.get('layer0'))
if 'layer0' in captured:
    cs = captured['layer0'].tolist()
    print("blocks (frames):", [cs[i+1]-cs[i] for i in range(len(cs)-1)])
    print("total frames =", cs[-1])
