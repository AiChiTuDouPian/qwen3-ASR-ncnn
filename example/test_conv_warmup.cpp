// 验证 conv 子图是否存在"前几次调用结果异常"的 warm-up/状态问题：
// 反复对同一个 100 帧 mel chunk 跑 run_audio_tower，dump 每次的 convout 第一帧，比较是否逐次变化。
#include "asr_model.h"
#include <cstdio>
#include <vector>
#include <string>
#include <cstring>

static bool read_bin(const std::string& path, std::vector<float>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[err] cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    out.resize((size_t)sz / sizeof(float));
    fread(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    return true;
}

int main(int argc, char** argv) {
    const char* dir = (argc > 1) ? argv[1] : "assets/qwen3_asr_0.6b";
    std::string mel_path = std::string(dir) + "/_test_mel.bin";
    std::vector<float> full;
    if (!read_bin(mel_path, full)) return 1;
    int T = (int)full.size() / 128;
    // 取 chunk 0 的 100 帧 mel
    std::vector<float> mel(full.begin(), full.begin() + 100 * 128);

    qasr::AsrModel model;
    if (!model.load(dir)) { fprintf(stderr, "load failed\n"); return 1; }

    for (int it = 0; it < 10; ++it) {
        std::vector<float> enc_in, convout;
        std::vector<float> emb = model.run_audio_tower(mel, 100, &enc_in, &convout);
        // convout: [13, 896]，存第一帧
        std::string p = std::string(dir) + "/warmup_convout_" + std::to_string(it) + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        fwrite(convout.data(), sizeof(float), 896, f);
        fclose(f);
        fprintf(stderr, "[warmup] iter %d done (convout frame0 saved)\n", it);
    }
    return 0;
}
