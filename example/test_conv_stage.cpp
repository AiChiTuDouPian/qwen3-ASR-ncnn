// 仅跑卷积阶段（跳过 18 层 encoder），dump 逐层原始输出 + 完整 preconvout，用于隔离 conv 偏差。
#include "asr_model.h"
#include <cstdio>
#include <vector>
#include <string>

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
    std::vector<float> mel;
    if (!read_bin(mel_path, mel)) return 1;
    int T = (int)mel.size() / 128;
    fprintf(stderr, "[test_conv_stage] mel T=%d\n", T);

    qasr::AsrModel model;
    if (!model.load(dir)) { fprintf(stderr, "load failed\n"); return 1; }

    std::vector<float> all_pre;
    model.debug_conv_stage(mel, T, &all_pre);
    fprintf(stderr, "[test_conv_stage] done. all_preconv frames=%zu (expect %d)\n", all_pre.size() / (480*16), T / 100 * 13);
    return 0;
}
