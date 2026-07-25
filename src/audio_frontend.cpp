// Qwen3-ASR 音频前端实现（见 audio_frontend.h）
#include "audio_frontend.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---- 单文件 MP3 解码（公有领域，mackron/dr_libs）----
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"

namespace qasr {

static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 50; ++k) {
        term *= (x * x) / (4.0 * k * k);
        sum += term;
        if (term < 1e-12) break;
    }
    return sum;
}

bool AudioFrontend::load(const std::string& dir) {
    // hann_window.bin: [400] float32
    FILE* f = fopen((dir + "/hann_window.bin").c_str(), "rb");
    if (!f) { fprintf(stderr, "[audio] cannot open hann_window.bin\n"); return false; }
    hann_.resize(400);
    if (fread(hann_.data(), sizeof(float), 400, f) != 400) { fclose(f); return false; }
    fclose(f);

    // mel_filters.bin: [128*201] float32 行主序(mel, freq)
    f = fopen((dir + "/mel_filters.bin").c_str(), "rb");
    if (!f) { fprintf(stderr, "[audio] cannot open mel_filters.bin\n"); return false; }
    mel_filters_.resize(128 * 201);
    if (fread(mel_filters_.data(), sizeof(float), 128 * 201, f) != (size_t)(128 * 201)) { fclose(f); return false; }
    fclose(f);

    // 预计算 DFT 旋转因子 cos/sin(2π k n / 400), k=0..200, n=0..399
    cosT_.resize(201 * 400);
    sinT_.resize(201 * 400);
    for (int k = 0; k <= 200; ++k) {
        for (int n = 0; n < 400; ++n) {
            double ang = -2.0 * M_PI * k * n / 400.0;
            cosT_[k * 400 + n] = (float)cos(ang);
            sinT_[k * 400 + n] = (float)sin(ang);
        }
    }
    return true;
}

// reflect 填充读取（对齐 torch.stft center=True, pad_mode='reflect'）
static inline float get_reflect(const std::vector<float>& x, int idx) {
    int N = (int)x.size();
    if (idx >= 0 && idx < N) return x[idx];
    int i = idx;
    if (i < 0) i = -i;
    while (i >= N) i = 2 * (N - 1) - i;
    return x[i];
}

std::vector<float> AudioFrontend::resample(const std::vector<float>& x, int sr_in) {
    const int sr_out = 16000;
    if (sr_in == sr_out || x.empty()) return x;
    double ratio = (double)sr_out / sr_in;
    size_t Nout = (size_t)std::llround((double)x.size() * ratio);
    if (Nout < 1) Nout = 1;
    std::vector<float> y(Nout, 0.f);
    double cu = std::min(0.5, 0.5 * ratio);  // 截止（输入 Nyquist 比例）
    const int L = 64;
    const double beta = 12.0;
    double i0b = bessel_i0(beta);
    #pragma omp parallel for
    for (size_t m = 0; m < Nout; ++m) {
        double center = (m + 0.5) / ratio - 0.5;
        double acc = 0.0, wsum = 0.0;
        int n0 = (int)floor(center) - L;
        int n1 = (int)ceil(center) + L;
        for (int n = n0; n <= n1; ++n) {
            double xv = (n >= 0 && n < (int)x.size()) ? x[n] : 0.0;
            double t = center - n;
            double s;
            if (t == 0.0) s = 2.0 * cu;
            else { double u = 2.0 * cu * t; s = 2.0 * cu * sin(M_PI * u) / (M_PI * u); }
            double w = bessel_i0(beta * sqrt(std::max(0.0, 1.0 - (t / L) * (t / L)))) / i0b;
            double g = s * w;
            acc += xv * g;
            wsum += g;
        }
        y[m] = (wsum != 0.0) ? (float)(acc / wsum) : 0.f;
    }
    return y;
}

bool AudioFrontend::decode_mp3(const std::string& path, std::vector<float>& pcm_mono, int& sr) {
    drmp3 mp3;
    if (!drmp3_init_file(&mp3, path.c_str(), NULL)) {
        fprintf(stderr, "[audio] drmp3_init_file failed: %s\n", path.c_str());
        return false;
    }
    drmp3_uint64 frames = drmp3_get_pcm_frame_count(&mp3);
    if (frames == 0) { drmp3_uninit(&mp3); return false; }
    std::vector<float> pcm(frames * mp3.channels);
    drmp3_uint64 got = drmp3_read_pcm_frames_f32(&mp3, frames, pcm.data());
    sr = (int)mp3.sampleRate;
    int ch = (int)mp3.channels;
    drmp3_uninit(&mp3);
    if (got == 0) return false;
    pcm_mono.resize(got);
    if (ch == 1) {
        pcm_mono.assign(pcm.begin(), pcm.begin() + got);
    } else {
        for (drmp3_uint64 i = 0; i < got; ++i) {
            double s = 0.0;
            for (int c = 0; c < ch; ++c) s += pcm[i * ch + c];
            pcm_mono[i] = (float)(s / ch);
        }
    }
    return true;
}

static bool read_u32(FILE* f, uint32_t& v) {
    return fread(&v, 1, 4, f) == 4;
}
static bool read_u16(FILE* f, uint16_t& v) {
    return fread(&v, 1, 2, f) == 2;
}

bool AudioFrontend::decode_wav(const std::string& path, std::vector<float>& pcm_mono, int& sr) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[audio] cannot open wav: %s\n", path.c_str()); return false; }
    char riff[4], wave[4];
    if (fread(riff, 1, 4, f) != 4 || fread(wave, 1, 4, f) != 4) { fclose(f); return false; }
    if (memcmp(riff, "RIFF", 4) != 0 || memcmp(wave, "WAVE", 4) != 0) { fclose(f); return false; }

    uint16_t audioFormat = 0, numChannels = 0, bits = 0, blockAlign = 0;
    uint32_t sampleRate = 0, byteRate = 0;
    std::vector<uint8_t> data;
    bool have_fmt = false, have_data = false;

    while (!feof(f)) {
        char id[4];
        uint32_t sz = 0;
        if (fread(id, 1, 4, f) != 4) break;
        if (!read_u32(f, sz)) break;
        if (memcmp(id, "fmt ", 4) == 0) {
            if (!read_u16(f, audioFormat)) break;
            if (!read_u16(f, numChannels)) break;
            if (!read_u32(f, sampleRate)) break;
            if (!read_u32(f, byteRate)) break;
            if (!read_u16(f, blockAlign)) break;
            if (!read_u16(f, bits)) break;
            have_fmt = true;
            // fmt 块可能有扩展 size
            if (sz > 16) fseek(f, sz - 16, SEEK_CUR);
        } else if (memcmp(id, "data", 4) == 0) {
            data.resize(sz);
            if (sz > 0 && fread(data.data(), 1, sz, f) != sz) { /* 尝试读剩余 */ }
            have_data = true;
            break;  // 不再需要其它块
        } else {
            fseek(f, sz + (sz & 1), SEEK_CUR);  // 跳过（奇数补齐）
        }
    }
    fclose(f);
    if (!have_fmt || !have_data || numChannels == 0 || bits == 0) return false;
    sr = (int)sampleRate;
    int ch = (int)numChannels;
    size_t bytesPerSample = bits / 8;
    size_t nSamples = data.size() / (bytesPerSample * ch);
    pcm_mono.resize(nSamples);
    const uint8_t* p = data.data();
    for (size_t i = 0; i < nSamples; ++i) {
        double s = 0.0;
        for (int c = 0; c < ch; ++c) {
            const uint8_t* b = p + (i * ch + c) * bytesPerSample;
            double v = 0.0;
            if (audioFormat == 3) {  // IEEE float
                if (bits == 32) v = *(const float*)b;
                else if (bits == 64) v = *(const double*)b;
            } else {  // PCM
                if (bits == 8) v = (b[0] - 128) / 128.0;
                else if (bits == 16) { int16_t x; memcpy(&x, b, 2); v = x / 32768.0; }
                else if (bits == 24) {
                    int32_t x = (int32_t)((int8_t)b[2] << 16) | (b[1] << 8) | b[0];
                    v = x / 8388608.0;
                } else if (bits == 32) { int32_t x; memcpy(&x, b, 4); v = x / 2147483648.0; }
            }
            s += v;
        }
        pcm_mono[i] = (float)(s / ch);
    }
    return true;
}

bool AudioFrontend::decode_audio(const std::string& path, std::vector<float>& pcm_mono, int& sr) {
    // 按扩展名选择解码器
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if (lower.size() >= 4) {
        std::string ext = lower.substr(lower.size() - 4);
        if (ext == ".wav" || ext == ".wave") return decode_wav(path, pcm_mono, sr);
        if (ext == ".mp3") return decode_mp3(path, pcm_mono, sr);
    }
    // 未知扩展名：先试 WAV，再试 MP3
    if (decode_wav(path, pcm_mono, sr)) return true;
    return decode_mp3(path, pcm_mono, sr);
}

std::vector<float> AudioFrontend::compute_mel(const std::vector<float>& wav16k, int& T) {
    int N = (int)wav16k.size();
    if (N < 400) {
        // 过短：中心补零到 400
        std::vector<float> pad(400, 0.f);
        for (int i = 0; i < N; ++i) pad[200 + i] = wav16k[i];
        return compute_mel(pad, T);
    }
    int F = 1 + N / 160;  // center=True: pad ±200 -> 1 + N/hop 帧
    int Fm1 = F - 1;      // 丢弃最后一帧（与 HF stft[..., :-1] 一致）

    // 功率谱 mag[freq*F + frame], freq=0..200
    std::vector<float> mag((size_t)201 * F, 0.f);
    #pragma omp parallel for
    for (int fr = 0; fr < F; ++fr) {
        std::vector<float> seg(400);
        int start = fr * 160 - 200;  // 中心帧起点（reflect 填充）
        for (int n = 0; n < 400; ++n) seg[n] = get_reflect(wav16k, start + n) * hann_[n];
        for (int k = 0; k <= 200; ++k) {
            float re = 0.f, im = 0.f;
            const float* ct = &cosT_[k * 400];
            const float* st = &sinT_[k * 400];
            for (int n = 0; n < 400; ++n) { re += seg[n] * ct[n]; im += seg[n] * st[n]; }
            mag[(size_t)k * F + fr] = re * re + im * im;
        }
    }

    // mel = mel_filters[128,201] @ mag[201, Fm1]
    T = Fm1;
    std::vector<float> mel((size_t)128 * Fm1, 0.f);
    #pragma omp parallel for
    for (int m = 0; m < 128; ++m) {
        const float* filt = &mel_filters_[(size_t)m * 201];
        for (int t = 0; t < Fm1; ++t) {
            float acc = 0.f;
            for (int fq = 0; fq < 201; ++fq) acc += filt[fq] * mag[(size_t)fq * F + t];
            mel[(size_t)m * Fm1 + t] = acc;
        }
    }

    // log10(clamp 1e-10) -> clamp(global_max - 8) -> (x+4)/4
    float gmax = -1e30f;
    for (float v : mel) if (v > gmax) gmax = v;
    float logmax = (float)log10((double)std::max(gmax, 1e-10f));
    float floorv = logmax - 8.0f;
    std::vector<float> out((size_t)128 * Fm1);
    #pragma omp parallel for
    for (int m = 0; m < 128; ++m) {
        for (int t = 0; t < Fm1; ++t) {
            float v = mel[(size_t)m * Fm1 + t];
            v = (float)log10((double)std::max(v, 1e-10f));
            if (v < floorv) v = floorv;
            v = (v + 4.0f) / 4.0f;
            out[(size_t)m * Fm1 + t] = v;
        }
    }
    // 转置为 [T, 128] 行主序（与 run_audio_tower 输入一致）
    std::vector<float> melT((size_t)Fm1 * 128);
    #pragma omp parallel for
    for (int t = 0; t < Fm1; ++t)
        for (int m = 0; m < 128; ++m)
            melT[(size_t)t * 128 + m] = out[(size_t)m * Fm1 + t];
    return melT;
}

std::vector<float> AudioFrontend::process(const std::string& audio_path, int& T) {
    std::vector<float> pcm;
    int sr = 0;
    if (!decode_audio(audio_path, pcm, sr)) {
        fprintf(stderr, "[audio] decode failed: %s\n", audio_path.c_str());
        T = 0;
        return {};
    }
    fprintf(stderr, "[audio] decoded sr=%d samples=%zu (%.2fs)\n", sr, pcm.size(),
            sr ? (double)pcm.size() / sr : 0.0);
    std::vector<float> wav16k = resample(pcm, sr);
    fprintf(stderr, "[audio] resampled to 16k: %zu samples (%.2fs)\n", wav16k.size(),
            (double)wav16k.size() / 16000.0);
    return compute_mel(wav16k, T);
}

}  // namespace qasr
