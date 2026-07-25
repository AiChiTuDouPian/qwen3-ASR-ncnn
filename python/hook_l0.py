#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""hook_l0.py — 用 forward hook 抓取 HF 真实 layer0 的 q/k/v/attn 中间量，
与 layer0_ref.py 的复现对比，定位算法偏差。"""
import torch, numpy as np
MODEL_DIR="F:/Qwen-ASR/modle"
PROMPT=[151644,8948,198,151645,198,151644,872,198,151669,151670,151645,198,151644,77091,198]
HIDDEN=1024;NHEAD=16;NKV=8;HEAD_DIM=128;NREP=2;ATTN_FLAT=2048

captured={}
def make_hook(name):
    def hook(mod, inp, out):
        captured[name]=out
    return hook

def main():
    from qwen_asr import Qwen3ASRModel
    m=Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    txt=m.model.thinker.model
    layer=txt.layers[0]
    # hook q_proj/k_proj/v_proj 输出
    hq=layer.self_attn.q_proj.register_forward_hook(make_hook("q"))
    hk=layer.self_attn.k_proj.register_forward_hook(make_hook("k"))
    hv=layer.self_attn.v_proj.register_forward_hook(make_hook("v"))
    # hook o_proj 输入？o_proj 在 attention 内部。改为 hook self_attn 输出
    ho=layer.self_attn.register_forward_hook(make_hook("attn_out"))
    with torch.no_grad():
        ids=torch.tensor([PROMPT],dtype=torch.long)
        o=txt(input_ids=ids, output_hidden_states=True)
    hq.remove();hk.remove();hv.remove();ho.remove()
    # q/k/v 是某个 token 还是整序列？forward 全序列，取最后一个 token 位置
    q=captured["q"][0,-1].float().numpy()  # [hidden]
    k=captured["k"][0,-1].float().numpy()
    v=captured["v"][0,-1].float().numpy()
    ao_raw=captured["attn_out"]
    if isinstance(ao_raw, tuple): ao_raw=ao_raw[0]
    attn_out=ao_raw[0,-1].float().numpy()  # o_proj 输出 [hidden]
    print("HF q norm",np.linalg.norm(q),"k norm",np.linalg.norm(k),"v norm",np.linalg.norm(v))
    print("HF attn_out(o_proj) norm",np.linalg.norm(attn_out))
    q.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_q.bin")
    k.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_k.bin")
    v.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_v.bin")
    attn_out.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_attn_out.bin")
    # 抓 attn_weights（softmax 后）
    aw = captured["attn_out"][1] if isinstance(captured["attn_out"], tuple) else None
    if aw is not None:
        aw = aw[0, :, -1, :].float().numpy()  # [16, 15] 最后 token 对所有 key 的权重
        aw.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_hf_attn_w.bin")
        print("HF attn_w(last) shape", aw.shape, "norm", np.linalg.norm(aw))
    # hidden after layer0
    h0=o.hidden_states[1][0,-1].float().numpy()
    print("HF layer0 hidden norm", np.linalg.norm(h0))
    # 对比我的 ref 的 q/k/v
    # 重新算 ref 的 q/k/v（只 last token 的 q_proj 输出，未 rope）
    emb=txt.embed_tokens.weight.detach().float()
    inln=layer.input_layernorm.weight.detach().float()
    from layer0_ref import rmsnorm
    x_last=emb[PROMPT[-1]]
    h=rmsnorm(x_last, inln)
    qp=layer.self_attn.q_proj.weight.detach().float()
    kp=layer.self_attn.k_proj.weight.detach().float()
    vp=layer.self_attn.v_proj.weight.detach().float()
    myq=(h@qp.t()).numpy(); myk=(h@kp.t()).numpy(); myv=(h@vp.t()).numpy()
    print("my q vs hf q cosine", np.dot(myq,q)/(np.linalg.norm(myq)*np.linalg.norm(q)+1e-12))
    print("my k vs hf k cosine", np.dot(myk,k)/(np.linalg.norm(myk)*np.linalg.norm(k)+1e-12))
    print("my v vs hf v cosine", np.dot(myv,v)/(np.linalg.norm(myv)*np.linalg.norm(v)+1e-12))

if __name__=="__main__":
    main()
