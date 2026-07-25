# numpy 精确复现 C++ run_audio_tower 的 encoder 阶段（104 窗口双向注意力 + 18 层 + post）
# 输入用已 1.0 对齐的 cpp convout（不含位置编码），位置编码用 HF 标准公式（分母 dim/2=448）
# 分别试 erf GELU 与 gelu_new（tanh 近似），看哪个对齐 golden emb。
import os, math, numpy as np
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
D = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"

A_DMODEL=896; A_LAYERS=18; A_HEADS=14; A_HEAD_DIM=64; A_INTER=3584; A_OUT=1024
PRE_LAYER = A_DMODEL*2 + A_DMODEL*A_DMODEL*3 + A_DMODEL*3
MLP_LAYER = A_DMODEL*2 + A_INTER*A_DMODEL + A_INTER + A_DMODEL*A_INTER + A_DMODEL
POST_LAYER = A_DMODEL*2 + A_DMODEL*A_DMODEL + A_DMODEL + A_OUT*A_DMODEL + A_OUT
SCALING = 1.0/np.sqrt(A_HEAD_DIM)

def f32(p): return np.fromfile(os.path.join(D,p), np.float32)
pre = f32("audio_pre.bin").reshape(A_LAYERS, PRE_LAYER)
mlp = f32("audio_mlp.bin").reshape(A_LAYERS, MLP_LAYER)
post = f32("audio_post.bin").reshape(1, POST_LAYER)
ao_all = f32("audio_o.bin")
ao_w = ao_all[:A_LAYERS*A_DMODEL*A_DMODEL].reshape(A_LAYERS, A_DMODEL, A_DMODEL)
ao_b = ao_all[A_LAYERS*A_DMODEL*A_DMODEL:].reshape(A_LAYERS, A_DMODEL)

# 输入：cpp convout（390×896，不含位置编码，已 1.0 对齐 golden conv_out）
conv = f32("cpp_audio_convout.bin").reshape(-1, A_DMODEL)
total = conv.shape[0]
nchunk = total // 13

# 位置编码：per-chunk 重置，HF 标准（分母 dim/2=448）
half = A_DMODEL//2
inv = np.exp(-2*np.log(10000.0)/A_DMODEL * np.arange(half))  # = exp(-log(10000)*c/448)
pos = np.zeros((total, A_DMODEL), np.float32)
for ck in range(nchunk):
    for t in range(13):
        idx = ck*13 + t
        if idx >= total: break
        v = t * inv
        pos[idx, :half] = np.sin(v)
        pos[idx, half:] = np.cos(v)
x = conv.astype(np.float64) + pos.astype(np.float64)

def layernorm(a, w, b):
    mu = a.mean(-1, keepdims=True); std = a.std(-1, keepdims=True)
    return (a-mu)/(std+1e-5) * w + b

def gelu_erf(a): return 0.5*a*(1.0+np.vectorize(lambda v: math.erf(v))(a/np.sqrt(2.0)))
def gelu_new(a): return 0.5*a*(1.0+np.tanh(np.sqrt(2.0/np.pi)*(a+0.044715*a**3)))

def run(gelu, window):
    xx = x.copy()
    windows = []
    i=0
    while i < total:
        windows.append((i, min(i+window, total))); i += window
    for L in range(A_LAYERS):
        p = pre[L]
        qw=p[1792:1792+896*896].reshape(896,896); qb=p[1792+896*896:1792+896*896+896]
        kw=p[1792+896*896+896:1792+896*896+896+896*896].reshape(896,896); kb=p[1792+896*896+896+896*896:1792+896*896+896+896*896+896]
        vw=p[1792+896*896+896+896*896+896:1792+896*896+896+896*896+896+896*896].reshape(896,896); vb=p[-896:]
        res=xx
        h=layernorm(xx, p[:896], p[896:2*896])
        Q=(h@qw.T+qb).reshape(total,A_HEADS,A_HEAD_DIM)
        K=(h@kw.T+kb).reshape(total,A_HEADS,A_HEAD_DIM)
        V=(h@vw.T+vb).reshape(total,A_HEADS,A_HEAD_DIM)
        out=np.zeros((total,A_DMODEL))
        for (bs,be) in windows:
            for t in range(bs,be):
                for hh in range(A_HEADS):
                    sc=(Q[t,hh]*(K[bs:be,hh])).sum(-1)*SCALING
                    sc=sc-sc.max(); e=np.exp(sc); e/=e.sum()
                    out[t, hh*A_HEAD_DIM:(hh+1)*A_HEAD_DIM]=(e[:,None]*V[bs:be,hh]).sum(0)
        out=out@ao_w[L].T+ao_b[L]
        xx=res+out
        pm=mlp[L]; f1w=pm[1792:1792+A_INTER*A_DMODEL].reshape(A_INTER,A_DMODEL); f1b=pm[1792+A_INTER*A_DMODEL:1792+A_INTER*A_DMODEL+A_INTER]
        f2w=pm[1792+A_INTER*A_DMODEL+A_INTER:1792+A_INTER*A_DMODEL+A_INTER+A_DMODEL*A_INTER].reshape(A_DMODEL,A_INTER); f2b=pm[1792+A_INTER*A_DMODEL+A_INTER+A_DMODEL*A_INTER:]
        res=xx
        h=layernorm(xx, pm[:896], pm[896:2*896])
        h2=h@f1w.T+f1b; h2=gelu(h2); h2=h2@f2w.T+f2b
        xx=res+h2
    pp=post[0]
    p1w=pp[1792:1792+896*896].reshape(896,896); p1b=pp[1792+896*896:1792+896*896+896]
    p2w=pp[1792+896*896+896:1792+896*896+896+1024*896].reshape(1024,896); p2b=pp[1792+896*896+896+1024*896:]
    h=layernorm(xx, pp[:896], pp[896:2*896])
    h=h@p1w.T+p1b; h=gelu(h); h=h@p2w.T+p2b
    return h

ge = f32("_golden_audio_emb.bin").reshape(-1,1024)
def cos(a,b):
    a=a.astype(np.float64).ravel(); b=b.astype(np.float64).ravel()
    return float(np.dot(a-a.mean(),b-b.mean())/(np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())+1e-12))

print("scan window size (erf GELU, HF-standard pos emb):")
for window in [13,26,39,52,65,78,91,104,130,156,208,390]:
    ce = run(gelu_erf, window)
    print(f"  window={window:4d}  total cos={cos(ge,ce):.6f}  maxabs={np.abs(ge-ce).max():.3e}")
