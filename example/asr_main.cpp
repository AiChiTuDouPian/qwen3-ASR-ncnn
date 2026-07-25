// Qwen3-ASR 端到端推理主程序（纯 C++ 自包含）
// 流程：
//   - 输入为 .bin（预提取 mel）：直接读 [T,128] 特征
//   - 输入为音频文件(.wav/.mp3/...)：C++ 音频前端解码+重采样+Whisper mel 提取
// 之后统一：run_audio_tower -> generate_asr(注入 audio_pad)
//          -> 收集 <asr_text>..<im_end> 文本 -> tokenizer decode 输出。
#include "asr_model.h"
#include "audio_frontend.h"
#include "tokenizer.h"
#include <cstdio>
#include <vector>
#include <string>
#include <cstring>

// Windows 下把控制台输出设为 UTF-8，避免中文被当成 GBK 解释成乱码。
// 注意：旧版 conhost 还需配合支持 CJK 的字体（推荐用 Windows Terminal）。
#ifdef _WIN32
#include <windows.h>
static void enable_utf8_console() {
    SetConsoleOutputCP(CP_UTF8);
    // 同时让 stdin/stdout/stderr 以 UTF-8 文本模式处理（MinGW/MSVC 均支持）
    fflush(stdout);
}
#else
static void enable_utf8_console() {}
#endif

static bool read_bin(const std::string& path, std::vector<float>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[err] cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    out.resize((size_t)sz / sizeof(float));
    if (!out.empty()) fread(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    return true;
}

static bool is_mel_bin(const std::string& path) {
    if (path.size() >= 4) {
        std::string ext = path.substr(path.size() - 4);
        if (ext == ".bin") return true;
    }
    return false;
}

int main(int argc, char** argv) {
    enable_utf8_console();  // Windows: 控制台按 UTF-8 解释输出，中文不乱码
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> <audio_file|mel_bin> [max_new=256]\n", argv[0]);
        fprintf(stderr, "  audio_file: .wav/.mp3/.flac/.ogg/.m4a ... (自动 C++ 解码->mel)\n");
        fprintf(stderr, "  mel_bin   : 预提取的 [T,128] float32 特征文件(.bin)\n");
        return 1;
    }
    const char* dir = argv[1];
    const char* in_path = argv[2];
    int max_new = (argc > 3) ? atoi(argv[3]) : 256;

    std::vector<float> mel;
    int T = 0;

    if (is_mel_bin(in_path)) {
        if (!read_bin(in_path, mel)) return 1;
        T = (int)mel.size() / 128;
        if ((int)mel.size() % 128 != 0) { fprintf(stderr, "[err] mel size not multiple of 128\n"); return 1; }
        fprintf(stderr, "[asr_main] mel T=%d (from .bin)\n", T);
    } else {
        qasr::AudioFrontend fe;
        if (!fe.load(dir)) { fprintf(stderr, "[err] audio frontend load failed (need hann_window.bin/mel_filters.bin)\n"); return 1; }
        mel = fe.process(in_path, T);
        if (T <= 0) { fprintf(stderr, "[err] audio decode/mel failed\n"); return 1; }
        fprintf(stderr, "[asr_main] mel T=%d (from audio)\n", T);
    }

    // 调试：导出 mel 供数值比对（环境变量 QASR_DUMP_MEL 指定路径）
    if (const char* dp = getenv("QASR_DUMP_MEL")) {
        FILE* df = fopen(dp, "wb");
        if (df) { fwrite(mel.data(), sizeof(float), mel.size(), df); fclose(df);
                  fprintf(stderr, "[asr_main] dumped mel -> %s\n", dp); }
    }

    qasr::AsrModel model;
    if (!model.load(dir)) { fprintf(stderr, "[err] model load failed\n"); return 1; }

    std::vector<float> audio_emb = model.run_audio_tower(mel, T);
    int L = (int)audio_emb.size() / 1024;
    fprintf(stderr, "[asr_main] audio frames L=%d\n", L);

    qasr::Tokenizer tok;
    tok.load(dir);  // 加载 tokenizer.json（与模型同目录）

    std::vector<int> out_toks = model.generate_asr(audio_emb, L, max_new
#ifdef ASR_PRINT_TOKENS
        , &tok
#endif
    );
    fprintf(stderr, "[asr_main] generated %zu tokens\n", out_toks.size());

    // 统一解码成正确 UTF-8 文本，并额外写一份带 BOM 的文件（记事本/VS Code 均直接显示正确中文）
    std::string text = tok.decode(out_toks);
#ifndef ASR_PRINT_TOKENS
    printf("%s\n", text.c_str());
#endif
    {
        FILE* rf = fopen("asr_result.txt", "wb");
        if (rf) {
            const unsigned char bom[3] = {0xEF, 0xBB, 0xBF};
            fwrite(bom, 1, 3, rf);
            fwrite(text.data(), 1, text.size(), rf);
            fclose(rf);
            fprintf(stderr, "[asr_main] result -> asr_result.txt (UTF-8)\n");
        }
    }
    return 0;
}
