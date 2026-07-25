// 音频塔数值验证：读 _test_mel.bin [T,128]，跑 run_audio_tower，存 cpp_audio_emb.bin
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
    fprintf(stderr, "[test_audio] mel T=%d (%zu floats)\n", T, mel.size());

    qasr::AsrModel model;
    if (!model.load(dir)) { fprintf(stderr, "load failed\n"); return 1; }

    std::vector<float> enc_in, convout;
    std::vector<float> emb = model.run_audio_tower(mel, T, &enc_in, &convout);
    int n = (int)emb.size() / 1024;
    fprintf(stderr, "[test_audio] emb frames=%d (%zu floats)\n", n, emb.size());

    std::string out_path = std::string(dir) + "/cpp_audio_emb.bin";
    FILE* f = fopen(out_path.c_str(), "wb");
    fwrite(emb.data(), sizeof(float), emb.size(), f);
    fclose(f);
    fprintf(stderr, "[test_audio] saved %s\n", out_path.c_str());

    std::string enc_path = std::string(dir) + "/cpp_audio_encin.bin";
    FILE* fe = fopen(enc_path.c_str(), "wb");
    fwrite(enc_in.data(), sizeof(float), enc_in.size(), f);
    fclose(fe);
    fprintf(stderr, "[test_audio] saved %s (%zu floats)\n", enc_path.c_str(), enc_in.size());

    std::string cout_path = std::string(dir) + "/cpp_audio_convout.bin";
    FILE* fc = fopen(cout_path.c_str(), "wb");
    fwrite(convout.data(), sizeof(float), convout.size(), fc);
    fclose(fc);
    fprintf(stderr, "[test_audio] saved %s (%zu floats)\n", cout_path.c_str(), convout.size());
    return 0;
}
