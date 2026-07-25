# torch 逐层 dump：从 cpp convout + 重建位置编码出发，跑 18 层 encoder（块对角 cu_seqlens），
# 每层后 dump 到 torch_layer{LL}.bin，供与 C++ cpp_layer{LL}.bin 逐层对比。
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
x = torch.tensor(conv.astype(np.float32)+pos.astype(np.float32), dtype=torch.float32)
# dump 输入（layer -1 等价）
x.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(OUT,"torch_layer_in.bin"))
cu = torch.tensor([0,104,208,312,390], dtype=torch.int32)
with torch.no_grad():
    for L in range(18):
        out = atw.layers[L](x, cu)
        if isinstance(out, tuple): out = out[0]
        x = out
        x.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(OUT, f"torch_layer{L:02d}.bin"))
print("torch layers dumped: 0..17 (each 390x896)")
