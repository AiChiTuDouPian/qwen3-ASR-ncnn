# 用真实 HF 模型 hook 出 conv1/conv2/conv3 原始输出（per chunk），与 C++ 逐层对齐。
# 同时用 hook 重建 preconvout / convout，和 golden_detail.py 的产物交叉验证。
import os, numpy as np, torch, torch.nn.functional as F
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
T = 3000
mel_np = np.fromfile(os.path.join(OUT, "_test_mel.bin"), np.float32).reshape(T, 128)
mel = torch.from_numpy(mel_np.T.copy()).unsqueeze(0).float()  # [1,128,T]
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower

captured = {}
def make_hook(name):
    def f(module, inp, out):
        captured[name] = out.detach().cpu().clone()
    return f
h1 = at.conv2d1.register_forward_hook(make_hook('c1'))
h2 = at.conv2d2.register_forward_hook(make_hook('c2'))
h3 = at.conv2d3.register_forward_hook(make_hook('c3'))
with torch.no_grad():
    feat_mask = torch.ones((1, T), dtype=torch.long)
    af = model.thinker.get_audio_features(mel[:, :T], feature_attention_mask=feat_mask)
h1.remove(); h2.remove(); h3.remove()

c1 = captured['c1']; c2 = captured['c2']; c3 = captured['c3']
print("c1", tuple(c1.shape), "c2", tuple(c2.shape), "c3", tuple(c3.shape))
# 逐 chunk dump（chunk0 / chunk6）
for ci, name in [(0, "0"), (6, "6")]:
    c1[ci].numpy().astype(np.float32).tofile(os.path.join(OUT, f"golden_c1_chunk{name}.bin"))
    c2[ci].numpy().astype(np.float32).tofile(os.path.join(OUT, f"golden_c2_chunk{name}.bin"))
    c3[ci].numpy().astype(np.float32).tofile(os.path.join(OUT, f"golden_c3_chunk{name}.bin"))

# 从 hook 重建 preconvout / convout（与 HF forward 完全一致）
with torch.no_grad():
    e1 = F.gelu(c1)
    e2 = F.gelu(at.conv2d2(e1))
    e3 = F.gelu(at.conv2d3(e2))
    pc = e3.permute(0, 3, 1, 2).contiguous().view(c1.shape[0], 13, 480*16)  # [30,13,7680]
    pc_full = pc.reshape(-1, 480*16)
    pc_full.numpy().astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_preconvout2.bin"))
    conv_out = at.conv_out(pc)  # [30,13,896]
    conv_out.reshape(-1, 896).numpy().astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_convout2.bin"))

# 完整音频塔 golden：get_audio_features 返回的 af 就是 18 层 encoder + post 的最终输出
af_full = af.reshape(-1, 1024).detach().cpu().numpy().astype(np.float32)
af_full.tofile(os.path.join(OUT, "_golden_audio_emb.bin"))
print("golden emb saved:", af_full.shape, "maxabs vs convout-based check skip")

# 交叉验证：和 golden_detail.py 产物比较
g_pc = np.fromfile(os.path.join(OUT, "_golden_audio_preconvout.bin"), np.float32)
g_co = np.fromfile(os.path.join(OUT, "_golden_audio_convout.bin"), np.float32)
print("preconvout hook-vs-golden_detail: maxabs=%.3e" % float(np.abs(pc_full.numpy().ravel() - g_pc).max()))
print("convout   hook-vs-golden_detail: maxabs=%.3e" % float(np.abs(conv_out.reshape(-1).numpy().ravel() - g_co).max()))
print("real model emb", tuple(af.shape))
