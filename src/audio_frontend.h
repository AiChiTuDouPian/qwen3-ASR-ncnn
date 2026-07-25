// Qwen3-ASR 音频前端（纯 C++，无第三方库，仅依赖单文件 dr_mp3.h 解码 MP3）
// 功能：读入任意音频文件 -> 解码为单声道 float PCM -> 重采样到 16kHz
//       -> 计算 Whisper log-mel 特征 [T, 128]（与 HF WhisperFeatureExtractor 一致）
//         STFT: center=True(reflect 填充), n_fft=400, hop=160, Hann 窗, 功率谱
//         mel: mel_filters[128,201] @ 功率谱 -> log10(clamp 1e-10)
//              -> clamp(global_max - 8) -> (x + 4) / 4
#pragma once
#include <string>
#include <vector>

namespace qasr {

class AudioFrontend {
public:
    // dir: 模型目录（内含 hann_window.bin / mel_filters.bin）
    bool load(const std::string& dir);

    // 输入音频路径（.wav / .mp3 / .flac / .ogg / .m4a ...），输出 mel [T,128] 行主序
    // T 通过引用返回（mel 帧数）
    std::vector<float> process(const std::string& audio_path, int& T);

private:
    // 解码为单声道 float PCM（[-1,1]） + 原始采样率
    bool decode_audio(const std::string& path, std::vector<float>& pcm_mono, int& sr);
    bool decode_wav(const std::string& path, std::vector<float>& pcm_mono, int& sr);
    bool decode_mp3(const std::string& path, std::vector<float>& pcm_mono, int& sr);

    // 重采样到 16000
    std::vector<float> resample(const std::vector<float>& x, int sr_in);

    // 计算 log-mel
    std::vector<float> compute_mel(const std::vector<float>& wav16k, int& T);

    std::vector<float> hann_;       // [400]
    std::vector<float> mel_filters_; // [128*201] 行主序(mel, freq)
    // DFT 旋转因子：cosT_/sinT_[k*400 + n] = cos/sin(2π k n / 400), k=0..200, n=0..399
    std::vector<float> cosT_, sinT_;
};

}  // namespace qasr
