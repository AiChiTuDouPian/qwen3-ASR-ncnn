# 用真实 HF torch 模型，从 cpp convout + 重建位置编码 出发，跑完整 18 层 encoder + post
# 用真实 cu_seqlens=[0,104,208,312,390]，对比 golden emb。
# 目的：隔离「块对角注意力实现」——若 torch(块对角)=golden，则 numpy/C++ 块实现有 bug。
import os, numpy as np, torch
MODEL_DIR = r"F:/Qwen-ASR/modle"
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
A_DMODEL=896; A_HEADS=14; A_HEAD_DIM=64; A_INTER=3584; A_OUT=1024

at = __import__("qwen_asr.core.transformers_backend.modeling_qwen3_asr", fromlist=["Qwen3ASRForConditionalGeneration"])
model = at.Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32).to("cpu").eval()
atw = model.thinker.audio_tower

conv = np.fromfile(os.path.join(OUT,"cpp_audio_convout.bin"), np.float32).reshape(-1, A_DMODEL)
total = conv.shape[0]; nchunk = total//13
half = A_DMODEL//2
inv = np.exp(-2*np.log(10000.0)/A_DMODEL * np.arange(half))
pos = np.zeros((total, A_DMODEL), np.float32)
for ck in range(nchunk):
    for t in range(13):
        idx=ck*13+t
        if idx>=total: break
        v=t*inv; pos[idx,:half]=np.sin(v); pos[idx,half:]=np.cos(v)
x = torch.tensor(conv.astype(np.float64)+pos.astype(np.float64), dtype=torch.float32)

cu = torch.tensor([0,104,208,312,390], dtype=torch.int32)
with torch.no_grad():
    for L in range(18):
        x = atw.layers[L](x, cu)[0] if isinstance(atw.layers[L](x, cu), tuple) else atw.layers[L](x, cu)
    x = atw.ln_post(x)
    x = atw.proj1(x)
    x = atw.act(x)
    x = atw.proj2(x)
ce = x.detach().cpu().numpy().astype(np.float32).reshape(-1,1024)
ge = np.fromfile(os.path.join(OUT,"_golden_audio_emb.bin"), np.float32).reshape(-1,1024)
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel()
    return float(np.dot(a-a.mean(),b-b.mean())/(np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-12))
print(f"[torch real HF encoder, cu_seqlens=block] total cos={cos(ge,ce):.6f} maxabs={np.abs(ge-ce).max():.3e}")
