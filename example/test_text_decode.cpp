// 纯文本续写测试：验证 Qwen3-ASR 文本解码器（C++ 手写 GQA + RoPE）数值正确。
// 用法：test_text_decode <model_dir> <prompt_text>
// 模型目录需含 text_embed/lm_head/decoder_*/decoder_norm ncnn + embed.bin + norm.bin + tokenizer 文件
#include <cstdio>
#include <string>
#include <vector>
#include "../src/asr_model.h"
#include "../src/tokenizer.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> <prompt>\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string prompt_text = argv[2];

    qasr::AsrModel model;
    if (!model.load(dir)) { fprintf(stderr, "load model failed\n"); return 1; }
    qasr::Tokenizer tok;
    if (!tok.load(dir)) { fprintf(stderr, "load tokenizer failed\n"); return 1; }

    // 用 tokenizer 把 prompt 文本编码成 ids（简单做法：逐字符不可行，需 BPE encode）
    // 这里用官方 tokenizer 预先编码好的固定 prompt 测试更稳妥：
    // 但为自包含，我们用一个已知 token 序列（system prompt 前缀）做续写验证 decoder 结构。
    // 真实 audio 场景由 asr_main 构造 prefix/suffix。
    // 本测试直接喂一个简单 token 序列（例如 [IM_START, 8948, 198, IM_END, ...] 模拟前缀），
    // 验证 decode 不崩溃且能输出 token。
    std::vector<int> prompt = {
        qasr::IM_START_ID, 8948, 198, qasr::IM_END_ID, 198,
        qasr::IM_START_ID, 872, 198, qasr::AUDIO_START_ID,
        qasr::AUDIO_END_ID, qasr::IM_END_ID, 198,
        qasr::IM_START_ID, 77091, 198
    };
    // 注意：未插入 audio_pad（此处仅验证 decoder 数值通路）

    model.debug_topk(prompt, 10);
    model.debug_dump_q_roped(prompt, std::string(dir) + "/_cpp_q_roped.bin");
    model.debug_dump_upto_layer(prompt, 0, std::string(dir) + "/_cpp_hidden_l0.bin");
    model.debug_dump_layers(prompt, std::string(dir));
    model.debug_dump_hidden(prompt, std::string(dir) + "/_cpp_hidden.bin");
    std::vector<int> gen = model.generate(prompt, 64);
    std::string text = tok.decode(gen, true);
    printf("prompt len=%zu generated=%zu\n", prompt.size(), gen.size());
    printf("generated tokens: ");
    for (int t : gen) printf("%d ", t);
    printf("\n--- text ---\n%s\n", text.c_str());
    return 0;
}
