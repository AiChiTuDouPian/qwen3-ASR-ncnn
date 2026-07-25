#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export_audio_linear.py — 导出音频塔中所有“纯权重”层为 bin，供 C++ 直接持有做矩阵乘 + LayerNorm。

原因：pnnx 在 optlevel=2 对音频塔(896 维)的 Linear 生成非法 Gemm(10=4) 字段，
回退低 optlevel 又残留 torch.var / prim::Constant（ncnn 无对应 pnnx 算子），
导致所有音频 ncnn 子图加载失败。
改为 C++ 直接持有权重（与文本侧 embed/lm_head 同范式），彻底规避该坑。
conv2d 仍走 ncnn 图（audio_conv.ncnn，纯 Convolution，GELU 在 C++ 做）。

输出（写入 assets/qwen3_asr_0.6b/）：
  audio_conv_out.bin : [A_DMODEL, 480*16] = [896, 7680]        conv_out(无 bias)
  audio_o.bin        : [A_LAYERS*A_DMODEL*A_DMODEL](weight) 拼接 [A_LAYERS*A_DMODEL](bias)
                       out_proj.weight [896,896] 行主序，按层拼接，后接各层 bias[896]
  audio_pre.bin      : 每层 [ln_w(896)+ln_b(896)+q_w(896*896)+q_b(896)+k_w+k_b+v_w+v_b]
  audio_mlp.bin      : 每层 [ln_w(896)+ln_b(896)+fc1_w(3584*896)+fc1_b(3584)+fc2_w(896*3584)+fc2_b(896)]
  audio_post.bin     : [ln_w(896)+ln_b(896)+p1_w(896*896)+p1_b(896)+p2_w(1024*896)+p2_b(1024)]
所有权重布局均为 [out, in] 行主序。
"""
import os
import numpy as np
from safetensors import safe_open

MODEL_DIR = "F:/Qwen-ASR/modle"
OUT = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
ST = os.path.join(MODEL_DIR, "model.safetensors")
A_LAYERS = 18
A_DMODEL = 896
A_FFN = 3584
A_OUT = 1024
IN = 480 * 16  # conv_out 输入维度 = 7680


def get(f, k):
    return np.ascontiguousarray(f.get_tensor(k).float().numpy(), dtype=np.float32)


def save(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(OUT, name))
    print(f"[ok] {name}  shape={arr.shape}  ({arr.nbytes/1e6:.1f} MB)")


def main():
    with safe_open(ST, framework="pt") as f:
        # conv_out: Linear(7680 -> 896, 无 bias)
        save("audio_conv_out.bin", get(f, "thinker.audio_tower.conv_out.weight"))

        # out_proj per layer: Linear(896 -> 896, 有 bias)
        all_w, all_b = [], []
        for i in range(A_LAYERS):
            all_w.append(get(f, f"thinker.audio_tower.layers.{i}.self_attn.out_proj.weight").reshape(-1))
            all_b.append(get(f, f"thinker.audio_tower.layers.{i}.self_attn.out_proj.bias").reshape(-1))
        save("audio_o.bin", np.concatenate([np.concatenate(all_w), np.concatenate(all_b)]))

        # pre per layer: ln_w,ln_b, q_w,q_b,k_w,k_b,v_w,v_b
        pre = []
        for i in range(A_LAYERS):
            base = f"thinker.audio_tower.layers.{i}"
            pre.append(get(f, f"{base}.self_attn_layer_norm.weight").reshape(-1))
            pre.append(get(f, f"{base}.self_attn_layer_norm.bias").reshape(-1))
            for nm in ("q_proj", "k_proj", "v_proj"):
                pre.append(get(f, f"{base}.self_attn.{nm}.weight").reshape(-1))
                pre.append(get(f, f"{base}.self_attn.{nm}.bias").reshape(-1))
        save("audio_pre.bin", np.concatenate(pre))

        # mlp per layer: ln_w,ln_b, fc1_w,fc1_b, fc2_w,fc2_b
        mlp = []
        for i in range(A_LAYERS):
            p = f"thinker.audio_tower.layers.{i}"
            mlp.append(get(f, f"{p}.final_layer_norm.weight").reshape(-1))
            mlp.append(get(f, f"{p}.final_layer_norm.bias").reshape(-1))
            mlp.append(get(f, f"{p}.fc1.weight").reshape(-1))
            mlp.append(get(f, f"{p}.fc1.bias").reshape(-1))
            mlp.append(get(f, f"{p}.fc2.weight").reshape(-1))
            mlp.append(get(f, f"{p}.fc2.bias").reshape(-1))
        save("audio_mlp.bin", np.concatenate(mlp))

        # post: ln_w,ln_b, p1_w,p1_b, p2_w,p2_b
        post = []
        post.append(get(f, "thinker.audio_tower.ln_post.weight").reshape(-1))
        post.append(get(f, "thinker.audio_tower.ln_post.bias").reshape(-1))
        post.append(get(f, "thinker.audio_tower.proj1.weight").reshape(-1))
        post.append(get(f, "thinker.audio_tower.proj1.bias").reshape(-1))
        post.append(get(f, "thinker.audio_tower.proj2.weight").reshape(-1))
        post.append(get(f, "thinker.audio_tower.proj2.bias").reshape(-1))
        save("audio_post.bin", np.concatenate(post))
    print("== done ==")


if __name__ == "__main__":
    main()
