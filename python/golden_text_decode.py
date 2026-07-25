#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
golden_text_decode.py — PyTorch 纯文本解码器黄金参考。

目的：把 HF 的 thinker.model（文本解码器）单独拿出来，用与 C++ 完全相同的
贪心策略（prefill prompt[:-1]，再逐 token 解码）跑一遍，输出 token 序列，
用来与 C++ test_text_decode 的输出逐位对比，验证 C++ 解码器数值正确性。

不加载音频塔，只验证文本侧。
"""
import os, sys, torch

MODEL_DIR = "F:/Qwen-ASR/modle"
PROMPT = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669, 151670, 151645, 198, 151644, 77091, 198]
MAX_NEW = 64
IM_END = 151645

def main():
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
    txt = m.model.thinker.model  # Qwen3ASRThinkerTextModel
    lm_head = m.model.thinker.lm_head  # 与 embed 共享权重的 Linear
    txt.eval(); lm_head.eval()
    device = "cpu"
    txt.to(device); lm_head.to(device)

    def logits_of(ids):
        with torch.no_grad():
            o = txt(input_ids=ids)
            h = o.last_hidden_state  # [B,S,H]
            # 最后一层 RMSNorm（txt.norm）
            hn = txt.norm(h)
            return lm_head(hn)[0, -1]  # [vocab]

    with torch.no_grad():
        # prefill prompt[:-1]，取最后一个位置 logits 生成第一个 token
        ids = torch.tensor([PROMPT[:-1]], dtype=torch.long, device=device)
        logits = logits_of(ids)
        # 打印首个解码步 top-10 logits，便于与 C++ 对比
        topk = torch.topk(logits, 10)
        print("GOLDEN first-step top10:")
        for v, i in zip(topk.values.tolist(), topk.indices.tolist()):
            print("   tok=%d logit=%.4f" % (i, v))
        tok = int(torch.argmax(logits).item())
        gen = []
        for st in range(MAX_NEW):
            if tok == IM_END:
                break
            gen.append(tok)
            ids = torch.tensor([[tok]], dtype=torch.long, device=device)
            logits = logits_of(ids)
            tok = int(torch.argmax(logits).item())
    print("GOLDEN prompt len=%d generated=%d" % (len(PROMPT), len(gen)))
    print("GOLDEN tokens:", " ".join(str(t) for t in gen))

    # 额外：把完整 prompt 的最后位置 hidden 导出，与 C++ debug_dump_hidden 对比
    with torch.no_grad():
        full = torch.tensor([PROMPT], dtype=torch.long, device=device)
        o = txt(input_ids=full, output_hidden_states=True)
        hs = o.hidden_states  # (embed, after_l0, ..., after_l27)
        hl = o.last_hidden_state[0, -1].float().cpu().numpy().astype("float32")
        hl.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_golden_hidden.bin")
        print("GOLDEN hidden norm=%.4f" % float((hl*hl).sum()**0.5))
        h0 = hs[1][0, -1].float().cpu().numpy().astype("float32")
        h0.tofile("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/_golden_hidden_l0.bin")
        print("GOLDEN layer0 hidden norm=%.4f" % float((h0*h0).sum()**0.5))

if __name__ == "__main__":
    main()
