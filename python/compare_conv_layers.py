# 三方对比：C++ 逐层原始 conv 输出 vs HF hook 输出 vs torch 手算（用真实权重）
# 目标：定位 chunk0 卷积偏差最早出现在哪一层，并判断是"C++ 输入/图"还是"HF 分块理解"问题。
import os, numpy as np, torch, torch.nn.functional as F
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
T = 3000
mel_np = np.fromfile(os.path.join(OUT, "_test_mel.bin"), np.float32).reshape(T, 128)

from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
at = model.thinker.audio_tower

def cosine(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a-a.mean(), b-b.mean()) / (np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-12))

# C++ 原始 conv 输出（新实现）已是 [channel, mel, time] = [c, H, W] 行主序，与 HF 直接对齐
def cpp_to_hf(cpp_flat, w, h, c):
    return cpp_flat.reshape(c, h, w)      # [channel, mel, time]

# torch 手算某 chunk 的逐层 conv 输出（C++ 取向：输入 [1,1,128(mel),100(time)]）
def torch_ref(chunk_mel):  # chunk_mel: [100,128] (time, mel)
    x = torch.from_numpy(chunk_mel.T.copy()).unsqueeze(0).unsqueeze(0).float()  # [1,1,128,100]
    with torch.no_grad():
        e1 = at.conv2d1(x)                       # [1,480,64,50]
        g1 = F.gelu(e1)
        e2 = at.conv2d2(g1)                      # [1,480,32,25]
        g2 = F.gelu(e2)
        e3 = at.conv2d3(g2)                      # [1,480,16,13]
    return e1[0].numpy(), e2[0].numpy(), e3[0].numpy()  # [480,64,50] etc

for ci, name in [(0, "0"), (6, "6")]:
    chunk_mel = mel_np[ci*100:(ci+1)*100, :]   # [100,128]
    ref_c1, ref_c2, ref_c3 = torch_ref(chunk_mel)
    # HF hook 逐层
    g_c1 = np.fromfile(os.path.join(OUT, f"golden_c1_chunk{name}.bin"), np.float32).reshape(480,64,50)
    g_c2 = np.fromfile(os.path.join(OUT, f"golden_c2_chunk{name}.bin"), np.float32).reshape(480,32,25)
    g_c3 = np.fromfile(os.path.join(OUT, f"golden_c3_chunk{name}.bin"), np.float32).reshape(480,16,13)
    # C++ 逐层原始
    c_c1 = cpp_to_hf(np.fromfile(os.path.join(OUT, f"cpp_chunk{name}_o1.bin"), np.float32), 50,64,480)
    c_c2 = cpp_to_hf(np.fromfile(os.path.join(OUT, f"cpp_chunk{name}_o2.bin"), np.float32), 25,32,480)
    c_c3 = cpp_to_hf(np.fromfile(os.path.join(OUT, f"cpp_chunk{name}_o3.bin"), np.float32), 13,16,480)
    # 注意：C++ 的 cpp_chunk*_o*.bin 是 GELU 之后的卷积输出；torch_ref 与 HFhook 抓的是 GELU 之前。
    # 为公平三方对比，对 torch_ref 与 HFhook 都施加 GELU 再比（C++ 已含 GELU）。
    rg1, rg2, rg3 = F.gelu(torch.from_numpy(ref_c1)), F.gelu(torch.from_numpy(ref_c2)), F.gelu(torch.from_numpy(ref_c3))
    gg1, gg2, gg3 = F.gelu(torch.from_numpy(g_c1)), F.gelu(torch.from_numpy(g_c2)), F.gelu(torch.from_numpy(g_c3))
    print(f"=== chunk {name} (mel frames {ci*100}-{ci*100+99}) ===")
    print(f"  conv1: torch_ref vs HFhook cos={cosine(rg1.numpy(),gg1.numpy()):.6f}  | torch_ref vs C++ cos={cosine(rg1.numpy(),c_c1):.6f}  | HFhook vs C++ cos={cosine(gg1.numpy(),c_c1):.6f}")
    print(f"  conv2: torch_ref vs HFhook cos={cosine(rg2.numpy(),gg2.numpy()):.6f}  | torch_ref vs C++ cos={cosine(rg2.numpy(),c_c2):.6f}  | HFhook vs C++ cos={cosine(gg2.numpy(),c_c2):.6f}")
    print(f"  conv3: torch_ref vs HFhook cos={cosine(rg3.numpy(),gg3.numpy()):.6f}  | torch_ref vs C++ cos={cosine(rg3.numpy(),c_c3):.6f}  | HFhook vs C++ cos={cosine(gg3.numpy(),c_c3):.6f}")
    # 也打印逐元素 max abs
    print(f"  maxabs: c1 C++-vs-HF={np.abs(c_c1-g_c1).max():.3e}  c2={np.abs(c_c2-g_c2).max():.3e}  c3={np.abs(c_c3-g_c3).max():.3e}")
