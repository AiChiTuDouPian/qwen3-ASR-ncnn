# 用官方 audio_tower 的 forward hook 抓取中间阶段输出，与 C++ 逐阶段对齐。
# 注意：必须复用 _test_mel.bin（与 C++ test_audio 同一段输入），否则 mel 不匹配。
# 需 cuda_env
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
T = 3000
mel_np = np.fromfile(os.path.join(OUT, "_test_mel.bin"), np.float32).reshape(T, 128)
mel = torch.from_numpy(mel_np.T.copy()).unsqueeze(0).float()  # [1, 128, T]
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
import torch.nn.functional as F
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower
captured = {}
def make_hook(name):
    def f(module, inp, out):
        captured[name] = inp[0].detach().cpu().numpy().reshape(-1, 896)
    return f
h0 = at.layers[0].register_forward_hook(make_hook('enc_in'))     # 第一个 encoder layer 的输入 = conv+pos+mask 后
hl = at.layers[-1].register_forward_hook(make_hook('enc_out'))   # 最后一个 encoder layer 的输出 = ln_post 前
with torch.no_grad():
    feat_mask = torch.ones((1, T), dtype=torch.long)
    af = model.thinker.get_audio_features(mel[:, :T], feature_attention_mask=feat_mask)
h0.remove(); hl.remove()
captured['enc_in'].astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_encin.bin"))
captured['enc_out'].astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_encout.bin"))
af.cpu().numpy().astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_emb.bin"))
# 纯 conv 输出（不含位置编码），手动复现（整除、无 padding）
# mel_np 是 [T,128]（time 行、mel 列）。一个 chunk = 连续 100 个 time 帧、全部 128 个 mel bin。
# 取 mel_np[i*100:(i+1)*100, :] -> [100,128]，转置成 [128,100]，补 batch -> [1,1,128,100]（H=128 mel, W=100 time），
# 与 HF 输入 [B,1,n_mels,T] 及 C++ f2mat(w=chunk_len,h=128) 一致。
chunks = [torch.from_numpy(mel_np[i*100:(i+1)*100, :].T.copy()).unsqueeze(0).unsqueeze(0).float() for i in range(T//100)]
embeds = []
preconv = []
with torch.no_grad():
    for x in chunks:  # x: [1,1,128,100]
        e = F.gelu(at.conv2d1(x))
        e = F.gelu(at.conv2d2(e))
        e = F.gelu(at.conv2d3(e))
        pc = e.permute(0, 3, 1, 2).contiguous().view(1, 13, 480*16)  # [1,13,7680] 卷积后、conv_out 前
        preconv.append(pc)
        e = at.conv_out(pc)  # [1,13,896]
        embeds.append(e)
conv_out = torch.cat(embeds, dim=0).reshape(-1, 896)
conv_out.numpy().astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_convout.bin"))
torch.cat(preconv, dim=0).reshape(-1, 480*16).numpy().astype(np.float32).tofile(os.path.join(OUT, "_golden_audio_preconvout.bin"))
print("enc_in", captured['enc_in'].shape, "enc_out", captured['enc_out'].shape, "emb", tuple(af.shape), "conv_out", tuple(conv_out.shape))
