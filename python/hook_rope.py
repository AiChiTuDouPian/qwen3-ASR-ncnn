#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""hook_rope.py v2 — 抓取 q_proj 输出 / q_norm 输出 / cos,sin，逐项复现。"""
import torch, numpy as np
MODEL_DIR="F:/Qwen-ASR/modle"
PROMPT=[151644,8948,198,151645,198,151644,872,198,151669,151670,151645,198,151644,77091,198]
HIDDEN=1024;NHEAD=16;NKV=8;HEAD_DIM=128

cap={}
orig_apply=None
def wrapped_apply(q,k,cos,sin,position_ids=None,unsqueeze_dim=1):
    out=orig_apply(q,k,cos,sin,position_ids,unsqueeze_dim)
    if not cap.get("done"):
        cap["cos"]=cos.detach().clone()
        cap["sin"]=sin.detach().clone()
        cap["q_rope"]=out[0].detach().clone()
        cap["k_rope"]=out[1].detach().clone()
    return out

captured={}
def hook_mod(name):
    def h(mod,inp,out):
        captured[name]=out.detach().clone()
    return h

def main():
    import qwen_asr.core.transformers_backend.modeling_qwen3_asr as am
    global orig_apply
    orig_apply=am.apply_rotary_pos_emb
    am.apply_rotary_pos_emb=wrapped_apply

    from qwen_asr import Qwen3ASRModel
    m=Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    txt=m.model.thinker.model
    layer=txt.layers[0]
    hq=layer.self_attn.q_proj.register_forward_hook(hook_mod("qproj"))
    hn=layer.self_attn.q_norm.register_forward_hook(hook_mod("qnorm"))
    with torch.no_grad():
        ids=torch.tensor([PROMPT],dtype=torch.long)
        o=txt(input_ids=ids, output_hidden_states=True)
    cap["done"]=True
    hq.remove(); hn.remove()

    # 取最后 token（index 14）的 q
    qproj=captured["qproj"][0,-1].float().numpy()      # [1024]
    qnorm_t=captured["qnorm"][0,-1].float().numpy()     # [16,128]
    cos=cap["cos"][0].float().numpy()                 # [?,?] 看形状
    sin=cap["sin"][0].float().numpy()
    print("qproj(last) norm", np.linalg.norm(qproj))
    print("qnorm_t(last) norm", np.linalg.norm(qnorm_t))
    print("cos shape", cos.shape, "sin shape", sin.shape)
    print("cos[last token[:8]]", np.round(cos[-1,:8],5))
    print("cos[0][:8] (should be ~1 if pos0):", np.round(cos[0,:8],5))
    # 抓 position_ids：hook 一层 attention 的 forward 拿 position_embeddings 不易，改为直接计算
    # 这里用 m 的 get_rope_index（若存在）或打印 config 的 mrope_section
    cfg=m.model.thinker.model.config
    print("mrope_section:", getattr(cfg,"mrope_section",None), "rope_theta:", getattr(cfg,"rope_theta",None))
    # 保存
    qproj.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_qproj.bin")
    qnorm_t.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_qnorm.bin")
    np.save("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_cos.npy", cos)
    np.save("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_sin.npy", sin)

    # 复现：q_norm 是否等于 rms(qproj, qnorm_w)（按每个 head 128 维做）？
    qnorm_w=layer.self_attn.q_norm.weight.detach().float().numpy()  # (128,)
    def rms_perhead(x,w,eps=1e-6):
        x=x.reshape(NHEAD,HEAD_DIM)
        out=x*((x*x).mean(-1,keepdims=True)+eps)**-0.5*w
        return out.reshape(-1)
    my_qnorm=rms_perhead(qproj,qnorm_w).reshape(NHEAD,HEAD_DIM)
    print("qnorm_t(last) norm", np.linalg.norm(qnorm_t))
    print("my qnorm vs hf qnorm cosine", float(np.dot(my_qnorm.ravel(),qnorm_t.ravel())/(np.linalg.norm(my_qnorm)*np.linalg.norm(qnorm_t)+1e-12)))

    # 用 HF 的 cos/sin（最后 token）做 rotate_half，对比 HF q_rope
    cos_l=cos[-1]; sin_l=sin[-1]  # [128]
    def rh(x):
        xe=x[:64]; xo=x[64:]
        o=np.empty_like(x)
        o[:64]=xe*cos_l[:64]-xo*sin_l[:64]
        o[64:]=xo*cos_l[64:]+xe*sin_l[64:]
        return o
    my_qrope=rms_perhead(qproj,qnorm_w).reshape(NHEAD,HEAD_DIM)
    # 对每 head 做 rotate_half（cos/sin 跨 head 相同）
    for hh in range(NHEAD):
        my_qrope[hh]=rh(my_qrope[hh])
    my_qrope=my_qrope.reshape(-1)
    # 仅用 captured 数据验证：q_rope(actual) 是否等于 qnorm * cos[14] + rotate_half(qnorm)*sin[14]
    q_rope=cap.get("q_rope")
    hf_qr=q_rope[0,:,-1].float().numpy().reshape(NHEAD,HEAD_DIM)  # [16,128] 最后 token
    qn=qnorm_t.reshape(NHEAD,HEAD_DIM)                           # 最后 token
    c=cos[-1]; s=sin[-1]                                          # [128] 位置14
    pred=np.empty((NHEAD,HEAD_DIM))
    for hh in range(NHEAD):
        for d in range(128):
            if d<64: pred[hh,d]=qn[hh,d]*c[d]-qn[hh,d+64]*s[d]
            else:    pred[hh,d]=qn[hh,d]*c[d]+qn[hh,d-64]*s[d]
    print("formula(qnorm,pos14) vs actual q_rope max abs err:", float(np.abs(pred-hf_qr).max()))
    print("my rh vs actual q_rope cosine:", float(np.dot(my_qrope, hf_qr.ravel())/(np.linalg.norm(my_qrope)*np.linalg.norm(hf_qr)+1e-12)))
    # 暴力：试所有位置 p，找哪个 cos[p] 让公式匹配 q_rope
    best=None;bestp=-1
    for p in range(cos.shape[0]):
        cp=cos[p]; sp=sin[p]
        pr=np.empty((NHEAD,HEAD_DIM))
        for hh in range(NHEAD):
            for d in range(128):
                if d<64: pr[hh,d]=qn[hh,d]*cp[d]-qn[hh,d+64]*sp[d]
                else:    pr[hh,d]=qn[hh,d]*cp[d]+qn[hh,d-64]*sp[d]
        err=np.abs(pr-hf_qr).max()
        if best is None or err<best:
            best=err;bestp=p
    print("best matching position p =", bestp, "err =", float(best))
    # 干净直接测试：用 captured qnorm(最后token) + 仅 pos14 的 cos/sin 调 HF apply
    qn_last = torch.from_numpy(qn).unsqueeze(0).unsqueeze(2)  # [1,16,1,128] (B,nhead,seq=1,head_dim)
    cos14 = torch.from_numpy(cos[14:15]).unsqueeze(1)         # [1,1,1,128]
    sin14 = torch.from_numpy(sin[14:15]).unsqueeze(1)
    applied = am.apply_rotary_pos_emb(qn_last, torch.zeros_like(qn_last), cos14, sin14)[0]
    applied = applied[0,:,0].numpy()  # [16,128] 最后token
    print("HF-apply(pos14) vs captured q_rope(last) max abs err:",
          float(np.abs(applied - hf_qr).max()))
    print("HF-apply(pos14) vs my rh cosine:",
          float(np.dot(applied.ravel(), my_qrope)/(np.linalg.norm(applied)*np.linalg.norm(my_qrope)+1e-12)))

if __name__=="__main__":
    main()
