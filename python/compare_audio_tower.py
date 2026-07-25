# 完整音频塔数值验证：C++ run_audio_tower 输出 vs HF get_audio_features 真实输出
#   - cpp_audio_convout.bin [390,896] 对比 _golden_audio_convout2.bin（conv_out 后、encoder 前，不含位置编码）
#   - cpp_audio_emb.bin     [390,1024] 对比 _golden_audio_emb.bin     （18 层 encoder + post 后最终输出）
# 预期：两者 cos 均 ~1.0（纯 float32 舍入误差）
import os, numpy as np
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

def cosine(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a-a.mean(), b-b.mean()) / (np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-12))

# --- conv_out 阶段（encoder 前）---
gc = np.fromfile(os.path.join(OUT, "_golden_audio_convout2.bin"), np.float32)
cc = np.fromfile(os.path.join(OUT, "cpp_audio_convout.bin"), np.float32)
n = gc.size // 896
gc = gc.reshape(n, 896); cc = cc.reshape(n, 896)
print(f"[conv_out / encoder前] frames={n}  cos={cosine(gc, cc):.6f}  maxabs={np.abs(gc-cc).max():.3e}")

# --- 完整音频塔最终输出 ---
ge = np.fromfile(os.path.join(OUT, "_golden_audio_emb.bin"), np.float32)
ce = np.fromfile(os.path.join(OUT, "cpp_audio_emb.bin"), np.float32)
ne = ge.size // 1024
ge = ge.reshape(ne, 1024); ce = ce.reshape(ne, 1024)
print(f"[audio_emb / 最终]     frames={ne} cos={cosine(ge, ce):.6f}  maxabs={np.abs(ge-ce).max():.3e}")

# 逐 chunk 报告 cos（每 13 帧一块），方便定位偏差
print("\n逐 chunk cos (audio_emb):")
for k in range(0, ne, 13):
    end = min(k+13, ne)
    c = cosine(ge[k:end], ce[k:end])
    flag = "" if c > 0.999 else "  <-- 偏低"
    print(f"  chunk {k//13:2d} (帧 {k}-{end-1}): cos={c:.6f}{flag}")
