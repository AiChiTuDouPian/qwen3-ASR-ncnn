// Qwen3-ASR ncnn 文本解码器实现
#include "asr_model.h"
#include "tokenizer.h"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <chrono>

namespace qasr {

const float AsrModel::A_SCALING = 1.0f / std::sqrt((float)AsrModel::A_HEAD_DIM);
const int   AsrModel::A_CONV_CHUNK = 100;
const int   AsrModel::PRE_LAYER = AsrModel::A_DMODEL*2 + AsrModel::A_DMODEL*AsrModel::A_DMODEL*3 + AsrModel::A_DMODEL*3;
const int   AsrModel::MLP_LAYER = AsrModel::A_DMODEL*2 + AsrModel::A_INTER*AsrModel::A_DMODEL + AsrModel::A_INTER + AsrModel::A_DMODEL*AsrModel::A_INTER + AsrModel::A_DMODEL;
const int   AsrModel::POST_LAYER = AsrModel::A_DMODEL*2 + AsrModel::A_DMODEL*AsrModel::A_DMODEL + AsrModel::A_DMODEL + AsrModel::A_OUT*AsrModel::A_DMODEL + AsrModel::A_OUT;

const std::vector<int> PREFIX_IDS = {
    IM_START_ID, 8948, 198, IM_END_ID, 198, IM_START_ID, 872, 198, AUDIO_START_ID
};
// <|audio_end|> <|im_end|> \n <|im_start|> assistant \n
const std::vector<int> SUFFIX_IDS = {
    AUDIO_END_ID, IM_END_ID, 198, IM_START_ID, 77091, 198
};

// 音频塔纯权重层用的小工具（LayerNorm / 线性 / GELU；与文本侧 embed/lm_head 同范式）
static void layernorm(const float* x, int n, const float* w, const float* b, float* out) {
    double mu = 0; for (int i = 0; i < n; ++i) mu += x[i]; mu /= n;
    double v = 0; for (int i = 0; i < n; ++i) { double d = x[i] - mu; v += d * d; } v /= n;
    float r = 1.0f / (float)std::sqrt(v + 1e-5f);
    for (int i = 0; i < n; ++i) out[i] = (float)((x[i] - mu) * r) * w[i] + b[i];
}
static void linear(const float* x, const float* W, const float* B, int out, int in, float* y) {
    for (int o = 0; o < out; ++o) {
        const float* Wr = W + (size_t)o * in;
        float s = B ? B[o] : 0.0f;
        for (int i = 0; i < in; ++i) s += x[i] * Wr[i];
        y[o] = s;
    }
}
static inline float gelu_f(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678f)); }

static bool read_bin(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    size_t sz = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize(sz / sizeof(float));
    f.read((char*)out.data(), sz);
    return true;
}

static ncnn::Mat f2mat(const float* data, int w, int h) {
    ncnn::Mat m(w, h, 1);
    memcpy(m, data, (size_t)w * h * sizeof(float));
    return m;
}

bool AsrModel::load(const std::string& dir) {
    // 统一 ncnn 线程数 = 本机物理核数（10），避免 ncnn 默认开满逻辑核(20) 与外围纯 C++ 并行竞争，
    // 消除线程过订阅（否则 20 线程 × 多层调用会抢 10 个物理核，上下文切换反而变慢）。
    // 此处同时让 lm_head 子图、embed、各 decoder 子图都受同一线程数管控。
    const int NUM_THREADS = 10;
    auto setfp32 = [&](ncnn::Net& n) {
        n.opt.use_fp16_storage = false;
        n.opt.use_fp16_arithmetic = false;
        n.opt.use_fp16_packed = false;
        n.opt.use_bf16_storage = false;
        n.opt.num_threads = NUM_THREADS;
    };
    setfp32(net_embed_); setfp32(net_norm_);
    for (int i = 0; i < NLAYERS; ++i) { setfp32(net_pre_[i]); setfp32(net_o_[i]); setfp32(net_mlp_[i]); }

    auto P = [&](const char* name) { return dir + "/" + name; };
    net_embed_.load_param(P("text_embed.ncnn.param").c_str()); net_embed_.load_model(P("text_embed.ncnn.bin").c_str());
    net_norm_.load_param(P("decoder_norm.ncnn.param").c_str()); net_norm_.load_model(P("decoder_norm.ncnn.bin").c_str());
    // 注：lm_head.ncnn 子图导出时含 pnnx.Expression 节点（ncnn 不识别，"network graph not ready"），
    // 故此处不加载该子图；lm_head 改用 lm_head_gemv() 复用 embed_w_（tied）做并行 GEMV（见下方）。
    for (int i = 0; i < NLAYERS; ++i) {
        char b[64];
        snprintf(b, sizeof(b), "decoder_%02d_pre.ncnn.param", i);
        net_pre_[i].load_param(P(b).c_str()); snprintf(b, sizeof(b), "decoder_%02d_pre.ncnn.bin", i); net_pre_[i].load_model(P(b).c_str());
        snprintf(b, sizeof(b), "decoder_%02d_o.ncnn.param", i);
        net_o_[i].load_param(P(b).c_str());    snprintf(b, sizeof(b), "decoder_%02d_o.ncnn.bin", i);   net_o_[i].load_model(P(b).c_str());
        snprintf(b, sizeof(b), "decoder_%02d_mlp.ncnn.param", i);
        net_mlp_[i].load_param(P(b).c_str());  snprintf(b, sizeof(b), "decoder_%02d_mlp.ncnn.bin", i); net_mlp_[i].load_model(P(b).c_str());
        // q_norm / k_norm（Qwen3 RoPE 前对每个 head 做 RMSNorm）
        snprintf(b, sizeof(b), "decoder_%02d_qnorm.bin", i);
        read_bin(P(b).c_str(), qnorm_w_[i]);
        snprintf(b, sizeof(b), "decoder_%02d_knorm.bin", i);
        read_bin(P(b).c_str(), knorm_w_[i]);
    }
    if (!read_bin(P("embed.bin").c_str(), embed_w_))
        fprintf(stderr, "[warn] embed.bin missing (size check skipped)\n");
    if (embed_w_.size() != (size_t)VOCAB * HIDDEN)
        fprintf(stderr, "[warn] embed_w size=%zu expected=%d\n", embed_w_.size(), VOCAB * HIDDEN);
    read_bin(P("norm.bin").c_str(), norm_w_);
    if (norm_w_.size() != HIDDEN) fprintf(stderr, "[warn] norm_w size=%zu\n", norm_w_.size());
    if (qnorm_w_[0].size() != HEAD_DIM) fprintf(stderr, "[warn] qnorm_w size=%zu\n", qnorm_w_[0].size());
    kc_.resize(NLAYERS); vc_.resize(NLAYERS);
    reset_cache();

    // 音频塔卷积层权重加载（纯 C++ 卷积，权重来自 audio_conv{1,2,3}_w.bin）：
    // 每个文件 = weight [out_c*in_c*9] (fp32, 行主序 [oc,ic,ky,kx]) + bias [out_c] (fp32)。
    auto AL = [&](const char* name) { return dir + "/" + name; };
    const int conv_in[3]  = {1, 480, 480};
    const int conv_out[3] = {480, 480, 480};
    for (int k = 0; k < 3; ++k) {
        std::vector<float> blob;
        if (!read_bin(AL(k == 0 ? "audio_conv1_w.bin" : k == 1 ? "audio_conv2_w.bin" : "audio_conv3_w.bin"), blob)) {
            fprintf(stderr, "[load-err] audio_conv%d_w.bin missing\n", k + 1);
            continue;
        }
        int wlen = conv_out[k] * conv_in[k] * 9;
        int blen = conv_out[k];
        if ((int)blob.size() != wlen + blen)
            fprintf(stderr, "[load-err] audio_conv%d_w.bin size=%zu expected=%d\n", k + 1, blob.size(), wlen + blen);
        aconv_w_[k].assign(blob.begin(), blob.begin() + wlen);
        aconv_b_[k].assign(blob.begin() + wlen, blob.begin() + wlen + blen);
    }
    // 音频塔纯权重（C++ 直接持有，规避 pnnx 对孤立 Linear/LayerNorm 图的导出坑）
    if (!read_bin(AL("audio_pre.bin").c_str(), apre_w_))
        fprintf(stderr, "[warn] audio_pre.bin missing\n");
    else if (apre_w_.size() != (size_t)A_LAYERS * PRE_LAYER)
        fprintf(stderr, "[warn] audio_pre.bin size=%zu expected=%zu\n", apre_w_.size(), (size_t)A_LAYERS * PRE_LAYER);
    if (!read_bin(AL("audio_mlp.bin").c_str(), amlp_w_))
        fprintf(stderr, "[warn] audio_mlp.bin missing\n");
    else if (amlp_w_.size() != (size_t)A_LAYERS * MLP_LAYER)
        fprintf(stderr, "[warn] audio_mlp.bin size=%zu expected=%zu\n", amlp_w_.size(), (size_t)A_LAYERS * MLP_LAYER);
    if (!read_bin(AL("audio_post.bin").c_str(), apost_w_))
        fprintf(stderr, "[warn] audio_post.bin missing\n");
    else if (apost_w_.size() != (size_t)POST_LAYER)
        fprintf(stderr, "[warn] audio_post.bin size=%zu expected=%zu\n", apost_w_.size(), (size_t)POST_LAYER);
    // 音频塔纯 Linear 权重（C++ 直接持有，规避孤立单 Linear 图的 pnnx 导出坑）
    {
        std::vector<float> ao_all;
        if (!read_bin(AL("audio_o.bin").c_str(), ao_all))
            fprintf(stderr, "[warn] audio_o.bin missing\n");
        else {
            size_t wlen = (size_t)A_LAYERS * A_DMODEL * A_DMODEL;
            if (ao_all.size() != wlen + (size_t)A_LAYERS * A_DMODEL)
                fprintf(stderr, "[warn] audio_o.bin size=%zu expected=%zu\n", ao_all.size(), wlen + (size_t)A_LAYERS * A_DMODEL);
            ao_w_.assign(ao_all.begin(), ao_all.begin() + wlen);
            ao_b_.assign(ao_all.begin() + wlen, ao_all.end());
        }
        if (!read_bin(AL("audio_conv_out.bin").c_str(), aconv_out_w_))
            fprintf(stderr, "[warn] audio_conv_out.bin missing\n");
        else if (aconv_out_w_.size() != (size_t)A_DMODEL * (480 * 16))
            fprintf(stderr, "[warn] audio_conv_out.bin size=%zu\n", aconv_out_w_.size());
    }
    return true;
}

void AsrModel::reset_cache() {
    npos_ = 0;
    for (int i = 0; i < NLAYERS; ++i) { kc_[i].clear(); vc_[i].clear(); }
}

void AsrModel::rmsnorm(const float* x, int n, const float* w, float* out) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float r = (float)(1.0 / sqrt(ss / n + NORM_EPS));
    for (int i = 0; i < n; ++i) out[i] = x[i] * r * w[i];
}

void AsrModel::build_rope(int pos, float* cosv, float* sinv) {
    for (int i = 0; i < HEAD_DIM / 2; ++i) {
        float t = pos * (1.0f / powf(ROPE_THETA, (float)(2 * i) / HEAD_DIM));
        cosv[i] = cosf(t); sinv[i] = sinf(t);
    }
}

void AsrModel::head_rmsnorm(const float* x, int nhead, const float* w, float* out) {
    // x: [nhead, HEAD_DIM] 行主序；对每个 head 的 HEAD_DIM 维做 RMSNorm（eps=NORM_EPS）
    for (int h = 0; h < nhead; ++h) {
        const float* xp = x + (size_t)h * HEAD_DIM;
        float* op = out + (size_t)h * HEAD_DIM;
        double ss = 0;
        for (int d = 0; d < HEAD_DIM; ++d) ss += (double)xp[d] * xp[d];
        float r = (float)(1.0 / sqrt(ss / HEAD_DIM + NORM_EPS));
        for (int d = 0; d < HEAD_DIM; ++d) op[d] = xp[d] * r * w[d];
    }
}

void AsrModel::rope_rotate_half(const float* x, int dim, const float* cosv, const float* sinv, float* out) {
    // Qwen3/Llama RoPE：把 dim 维向量前后两半配对旋转。
    // 第 i 个分量（i < dim/2）与第 i+dim/2 个分量配对。
    int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        float xe = x[i], xo = x[i + half];
        out[i]        = xe * cosv[i] - xo * sinv[i];
        out[i + half] = xo * cosv[i] + xe * sinv[i];
    }
}

void AsrModel::token_embed(int tok, std::vector<float>& out) {
    out.assign(embed_w_.begin() + (size_t)tok * HIDDEN,
               embed_w_.begin() + (size_t)tok * HIDDEN + HIDDEN);
}

void AsrModel::run_pre(int layer, const float* x, float* q, float* k, float* v) {
    ncnn::Extractor ex = net_pre_[layer].create_extractor();
    ncnn::Mat in = f2mat(x, HIDDEN, 1);
    ex.input("in0", in);
    ncnn::Mat oq, ok, ov;
    ex.extract("out0", oq); ex.extract("out1", ok); ex.extract("out2", ov);
    memcpy(q, oq, (size_t)ATTN_FLAT * sizeof(float));
    memcpy(k, ok, (size_t)NKV * HEAD_DIM * sizeof(float));
    memcpy(v, ov, (size_t)NKV * HEAD_DIM * sizeof(float));
}

void AsrModel::run_o(int layer, const float* attn_flat, float* out) {
    ncnn::Extractor ex = net_o_[layer].create_extractor();
    ncnn::Mat in = f2mat(attn_flat, ATTN_FLAT, 1);
    ex.input("in0", in);
    ncnn::Mat o; ex.extract("out0", o);
    memcpy(out, o, (size_t)HIDDEN * sizeof(float));
}

void AsrModel::run_mlp(int layer, const float* x, float* out) {
    ncnn::Extractor ex = net_mlp_[layer].create_extractor();
    ncnn::Mat in = f2mat(x, HIDDEN, 1);
    ex.input("in0", in);
    ncnn::Mat o; ex.extract("out0", o);
    memcpy(out, o, (size_t)HIDDEN * sizeof(float));
}

int AsrModel::argmax_logits(const float* logits) {
    int best = 0; float bv = logits[0];
    for (int i = 1; i < VOCAB; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}

// lm_head：logits[v] = nrm · embed_w_[v]（与 embed 共享权重 tied）。
// 原实现是单线程三重标量循环（151936×1024≈1.56 亿次乘加，无 SIMD/并行，是解码阶段最大热点）。
// 这里改成语义完全等价的并行 GEMV：按词块 omp 并行（粗粒度，不与 ncnn 调用并发），
// 块内用 simd 向量化点积 + 双精度累加（与原实现 double 累加一致，零精度差异）。
void AsrModel::lm_head_gemv(const float* nrm, float* logits) {
    const int BLOCK = 512;  // 每个线程处理的词数（粗粒度，减少调度开销）
    #pragma omp parallel for schedule(static, 1)
    for (int b0 = 0; b0 < VOCAB; b0 += BLOCK) {
        int b1 = std::min(b0 + BLOCK, VOCAB);
        for (int v = b0; v < b1; ++v) {
            const float* e = embed_w_.data() + (size_t)v * HIDDEN;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int d = 0; d < HIDDEN; ++d) s += (double)nrm[d] * (double)e[d];
            logits[v] = (float)s;
        }
    }
}

// 处理一个 token（位置 npos_），更新 kv cache，返回 hidden；uptoL<0 表示全部 28 层
std::vector<float> AsrModel::process_one(const float* x_in, int uptoL) {
    std::vector<float> x(x_in, x_in + HIDDEN);
    std::vector<float> q(ATTN_FLAT), kbuf(NKV * HEAD_DIM), vbuf(NKV * HEAD_DIM);
    std::vector<float> attn(ATTN_FLAT), ao(HIDDEN), h2(HIDDEN), mlpout(HIDDEN);
    std::vector<float> cosv(HEAD_DIM / 2), sinv(HEAD_DIM / 2);
    std::vector<float> q_roped(ATTN_FLAT), k_roped(NKV * HEAD_DIM);

    build_rope(npos_, cosv.data(), sinv.data());

    int lastL = (uptoL < 0) ? (NLAYERS - 1) : std::min(uptoL, NLAYERS - 1);
    for (int L = 0; L <= lastL; ++L) {
        // pre 图内部已含 RMSNorm(input_layernorm) + q/k/v 投影；直接拿 q/k/v（未旋转）
        run_pre(L, x.data(), q.data(), kbuf.data(), vbuf.data());
        // Qwen3：对 q/k 每个 head 做 RMSNorm（q_norm/k_norm）后再 RoPE
        head_rmsnorm(q.data(), NHEAD, qnorm_w_[L].data(), q.data());
        head_rmsnorm(kbuf.data(), NKV, knorm_w_[L].data(), kbuf.data());
        // 旋转 q/k（rotate_half 配对）
        for (int h = 0; h < NHEAD; ++h)
            rope_rotate_half(q.data() + h * HEAD_DIM, HEAD_DIM, cosv.data(), sinv.data(), q_roped.data() + h * HEAD_DIM);
        for (int h = 0; h < NKV; ++h)
            rope_rotate_half(kbuf.data() + h * HEAD_DIM, HEAD_DIM, cosv.data(), sinv.data(), k_roped.data() + h * HEAD_DIM);
        // 追加 KV cache
        kc_[L].insert(kc_[L].end(), k_roped.begin(), k_roped.end());
        vc_[L].insert(vc_[L].end(), vbuf.begin(), vbuf.end());
        int Ln = (int)kc_[L].size() / (NKV * HEAD_DIM);  // 当前长度
        // GQA 注意力
        for (int h = 0; h < NHEAD; ++h) {
            int kvh = h / NREP;
            const float* qh = q_roped.data() + h * HEAD_DIM;
            // KV cache 每个 token 打包 NKV 个 head（共 NKV*HEAD_DIM 个 float）
            const float* Kh = kc_[L].data() + (size_t)kvh * HEAD_DIM;  // 基址：kv-head kvh
            const float* Vh = vc_[L].data() + (size_t)kvh * HEAD_DIM;
            std::vector<float> scores(Ln);
            float mx = -1e30f;
            for (int t = 0; t < Ln; ++t) {
                const float* kpos = Kh + (size_t)t * (NKV * HEAD_DIM);  // 时间步步长 = NKV*HEAD_DIM
                float s = 0;
                for (int d = 0; d < HEAD_DIM; ++d) s += qh[d] * kpos[d];
                s *= SCALING;
                scores[t] = s; if (s > mx) mx = s;
            }
            float sum = 0;
            for (int t = 0; t < Ln; ++t) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
            float inv = 1.0f / sum;
            float acc[HEAD_DIM] = {0};
            for (int t = 0; t < Ln; ++t) {
                const float* vpos = Vh + (size_t)t * (NKV * HEAD_DIM);
                float w = scores[t] * inv;
                for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * vpos[d];
            }
            memcpy(attn.data() + h * HEAD_DIM, acc, HEAD_DIM * sizeof(float));
        }
        // o_proj
        run_o(L, attn.data(), ao.data());
        for (int i = 0; i < HIDDEN; ++i) x[i] += ao[i];
        // RMSNorm(post) + MLP
        run_mlp(L, x.data(), mlpout.data());
        for (int i = 0; i < HIDDEN; ++i) x[i] += mlpout[i];
    }
    npos_++;
    return x;
}

int AsrModel::step(int tok, bool first) {
    if (first) reset_cache();
    std::vector<float> x;
    token_embed(tok, x);
    std::vector<float> h = process_one(x.data());
    // final norm
    std::vector<float> nrm(HIDDEN);
    rmsnorm(h.data(), HIDDEN, norm_w_.data(), nrm.data());
    // lm_head：复用 embed_w_（tied），并行 GEMV 替代原标量循环。
    std::vector<float> logits(VOCAB);
    lm_head_gemv(nrm.data(), logits.data());
    return argmax_logits(logits.data());
}

void AsrModel::debug_topk(const std::vector<int>& prompt, int k) {
    reset_cache();
    for (int i = 0; i + 1 < (int)prompt.size(); ++i) {
        std::vector<float> x; token_embed(prompt[i], x);
        process_one(x.data());
    }
    std::vector<float> x; token_embed(prompt.back(), x);
    std::vector<float> h = process_one(x.data());
    std::vector<float> nrm(HIDDEN);
    rmsnorm(h.data(), HIDDEN, norm_w_.data(), nrm.data());
    std::vector<float> logits(VOCAB);
    for (int v = 0; v < VOCAB; ++v) {
        const float* e = embed_w_.data() + (size_t)v * HIDDEN;
        float s = 0; for (int d = 0; d < HIDDEN; ++d) s += nrm[d] * e[d];
        logits[v] = s;
    }
    // top-k（简单选择）
    std::vector<int> idx(VOCAB);
    for (int i = 0; i < VOCAB; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return logits[a] > logits[b]; });
    printf("C++ first-step top%d:\n", k);
    for (int i = 0; i < k; ++i) printf("   tok=%d logit=%.4f\n", idx[i], logits[idx[i]]);
    reset_cache();
}

void AsrModel::debug_dump_upto_layer(const std::vector<int>& prompt, int L, const std::string& path) {
    reset_cache();
    for (int i = 0; i + 1 < (int)prompt.size(); ++i) {
        std::vector<float> x; token_embed(prompt[i], x);
        process_one(x.data());
    }
    std::vector<float> x; token_embed(prompt.back(), x);
    std::vector<float> h = process_one(x.data(), L);
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)h.data(), (size_t)HIDDEN * sizeof(float));
    fprintf(stderr, "[debug] dumped hidden upto L=%d norm=%.4f to %s\n", L,
            sqrtf(std::accumulate(h.begin(), h.end(), 0.0f, [](float a, float b){return a+b*b;})), path.c_str());
    reset_cache();
}

void AsrModel::debug_dump_hidden(const std::vector<int>& prompt, const std::string& path) {
    debug_dump_upto_layer(prompt, -1, path);
}

void AsrModel::debug_dump_q_roped(const std::vector<int>& prompt, const std::string& path) {
    reset_cache();
    for (int i = 0; i + 1 < (int)prompt.size(); ++i) {
        std::vector<float> x; token_embed(prompt[i], x);
        process_one(x.data());
    }
    std::vector<float> x; token_embed(prompt.back(), x);
    std::vector<float> q(ATTN_FLAT), kbuf(NKV * HEAD_DIM), vbuf(NKV * HEAD_DIM);
    std::vector<float> cosv(HEAD_DIM / 2), sinv(HEAD_DIM / 2);
    std::vector<float> q_roped(ATTN_FLAT), k_roped(NKV * HEAD_DIM);
    build_rope(npos_, cosv.data(), sinv.data());
    run_pre(0, x.data(), q.data(), kbuf.data(), vbuf.data());
    head_rmsnorm(q.data(), NHEAD, qnorm_w_[0].data(), q.data());
    head_rmsnorm(kbuf.data(), NKV, knorm_w_[0].data(), kbuf.data());
    for (int h = 0; h < NHEAD; ++h)
        rope_rotate_half(q.data() + h * HEAD_DIM, HEAD_DIM, cosv.data(), sinv.data(), q_roped.data() + h * HEAD_DIM);
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)q_roped.data(), (size_t)ATTN_FLAT * sizeof(float));
    fprintf(stderr, "[debug] dumped q_roped(%d)\n", ATTN_FLAT);
    reset_cache();
}

void AsrModel::debug_dump_layers(const std::vector<int>& prompt, const std::string& dir) {
    // 完整 prefill（prompt 前 n-1 个 token），再处理最后一个 token 时逐层 dump 隐藏态。
    // 与 debug_dump_upto_layer / golden 的设定一致（因果注意力看到所有前面 token）。
    reset_cache();
    for (int i = 0; i + 1 < (int)prompt.size(); ++i) {
        std::vector<float> x; token_embed(prompt[i], x);
        process_one(x.data());
    }
    std::vector<float> tok_x; token_embed(prompt.back(), tok_x);
    // 逐层处理最后一个 token（每次从 embedding 重跑 0..L，会重复叠加——不可用）。
    // 因此改用：先完整跑完（process_one 默认全层）拿到最终，再逐层单独跑会破坏 cache。
    // 正确做法：这里直接复刻"最后一个 token 经过 0..L 层"的精确过程，每次把上一层输出作为下一层输入。
    std::vector<float> cur(tok_x);
    std::vector<float> perlayer;
    for (int L = 0; L < NLAYERS; ++L) {
        // 注意：process_one 内部对每层做的是 x += ao; x += mlpout 的残差累加，
        // 且会把当前 token 的 k/v 追加进该层 cache。这里我们必须"逐层、在该 token 上"推进。
        // 但 process_one(x, uptoL) 会一直累加 npos，导致每个 L 调用都新增一个时间步。
        // 为避免污染，我们直接内联单层前向（与 process_one 完全一致），只在 cur 上推进一层。
        std::vector<float> q(ATTN_FLAT), kbuf(NKV * HEAD_DIM), vbuf(NKV * HEAD_DIM);
        std::vector<float> attn(ATTN_FLAT), ao(HIDDEN), mlpout(HIDDEN);
        std::vector<float> q_roped(ATTN_FLAT), k_roped(NKV * HEAD_DIM);
        std::vector<float> cosv(HEAD_DIM / 2), sinv(HEAD_DIM / 2);
        build_rope(npos_, cosv.data(), sinv.data());
        run_pre(L, cur.data(), q.data(), kbuf.data(), vbuf.data());
        head_rmsnorm(q.data(), NHEAD, qnorm_w_[L].data(), q.data());
        head_rmsnorm(kbuf.data(), NKV, knorm_w_[L].data(), kbuf.data());
        for (int h = 0; h < NHEAD; ++h)
            rope_rotate_half(q.data() + h * HEAD_DIM, HEAD_DIM, cosv.data(), sinv.data(), q_roped.data() + h * HEAD_DIM);
        for (int h = 0; h < NKV; ++h)
            rope_rotate_half(kbuf.data() + h * HEAD_DIM, HEAD_DIM, cosv.data(), sinv.data(), k_roped.data() + h * HEAD_DIM);
        kc_[L].insert(kc_[L].end(), k_roped.begin(), k_roped.end());
        vc_[L].insert(vc_[L].end(), vbuf.begin(), vbuf.end());
        int Ln = (int)kc_[L].size() / (NKV * HEAD_DIM);
        for (int h = 0; h < NHEAD; ++h) {
            int kvh = h / NREP;
            const float* qh = q_roped.data() + h * HEAD_DIM;
            const float* Kh = kc_[L].data() + (size_t)kvh * HEAD_DIM;
            const float* Vh = vc_[L].data() + (size_t)kvh * HEAD_DIM;
            std::vector<float> scores(Ln);
            float mx = -1e30f;
            for (int t = 0; t < Ln; ++t) {
                const float* kpos = Kh + (size_t)t * (NKV * HEAD_DIM);
                float s = 0; for (int d = 0; d < HEAD_DIM; ++d) s += qh[d] * kpos[d];
                s *= SCALING; scores[t] = s; if (s > mx) mx = s;
            }
            float sum = 0;
            for (int t = 0; t < Ln; ++t) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
            float inv = 1.0f / sum;
            float acc[HEAD_DIM] = {0};
            for (int t = 0; t < Ln; ++t) {
                const float* vpos = Vh + (size_t)t * (NKV * HEAD_DIM);
                float w = scores[t] * inv;
                for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * vpos[d];
            }
            memcpy(attn.data() + h * HEAD_DIM, acc, HEAD_DIM * sizeof(float));
        }
        run_o(L, attn.data(), ao.data());
        for (int i = 0; i < HIDDEN; ++i) cur[i] += ao[i];
        run_mlp(L, cur.data(), mlpout.data());
        for (int i = 0; i < HIDDEN; ++i) cur[i] += mlpout[i];
        perlayer.insert(perlayer.end(), cur.begin(), cur.end());
    }
    std::string path = dir + "/_cpp_layers.bin";
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)perlayer.data(), (size_t)perlayer.size() * sizeof(float));
    fprintf(stderr, "[debug] dumped per-layer hidden (%d layers x %d) to %s\n", NLAYERS, HIDDEN, path.c_str());
    reset_cache();
}

std::vector<int> AsrModel::generate(const std::vector<int>& prompt, int max_new, bool) {
    reset_cache();
    n_audio_pad_ = 0;
    // prefill 处理 prompt[0 .. n-2]，最后一个 token 交给 step 处理（避免重复）
    for (int i = 0; i + 1 < (int)prompt.size(); ++i) {
        std::vector<float> x; token_embed(prompt[i], x);
        process_one(x.data());
    }
    std::vector<int> gen;
    int tok = step(prompt.back(), false);  // 不 reset（cache 已 prefill 到 n-1）
    for (int st = 0; st < max_new; ++st) {
        if (tok == IM_END_ID) break;  // 简化停止
        gen.push_back(tok);
        tok = step(tok, false);
    }
    return gen;
}

// ==================== 音频塔实现 ====================

// Sinusoids 位置编码：dim=896，前 448 维 sin、后 448 维 cos
void AsrModel::build_sinusoids(int n, float* out) {
    // inv_timescales[c] = exp(-log(10000) * c / (channels//2 - 1)), c=0..447
    const int half = A_DMODEL / 2;  // 448
    std::vector<float> inv(half);
    for (int c = 0; c < half; ++c)
        inv[c] = expf(-logf(10000.0f) * (float)c / (float)(half - 1));
    for (int t = 0; t < n; ++t) {
        for (int c = 0; c < half; ++c) {
            float v = (float)t * inv[c];
            out[(size_t)t * A_DMODEL + c]          = sinf(v);  // 前 448: sin
            out[(size_t)t * A_DMODEL + half + c]   = cosf(v);  // 后 448: cos
        }
    }
}

// 调试：把 [c, H, W] 行主序的卷积输出 dump 成文件（c 外、H 中、W 内）
static void dump_cw_raw(const std::string& path, const float* y, int c, int H, int W) {
    FILE* fd = fopen(path.c_str(), "wb");
    if (fd) { fwrite(y, sizeof(float), (size_t)c * H * W, fd); fclose(fd); }
}

// 纯 C++ 2D 卷积（对齐 HF Conv2d 交叉相关语义）：
//   y[oc, ho, wo] = b[oc] + Σ_{ic,ky,kx} W[oc,ic,ky,kx] * x[ic, ho*s+ky-p, wo*s+kx-p]
// x: [in_c, H, W] 行主序（c 外、h 中、w 内）；W: [out_c, in_c, 3, 3]；y: [out_c, H', W']
// 此处 H=mel 维、W=time 维，pad=1, stride=2, kernel=3。
static void conv2d(const float* x, int in_c, int H, int W,
                   const float* Wt, const float* B, int out_c, float* y) {
    const int P = 1, S = 2, K = 3;
    int H_ = (H + 2 * P - K) / S + 1;
    int W_ = (W + 2 * P - K) / S + 1;
    for (int oc = 0; oc < out_c; ++oc) {
        for (int ho = 0; ho < H_; ++ho) {
            for (int wo = 0; wo < W_; ++wo) {
                double s = B[oc];
                for (int ic = 0; ic < in_c; ++ic) {
                    const float* xc = x + (size_t)ic * H * W;
                    const float* wc = Wt + ((size_t)oc * in_c + ic) * 9;
                    for (int ky = 0; ky < K; ++ky) {
                        int hi = ho * S + ky - P;
                        if (hi < 0 || hi >= H) continue;
                        const float* xr = xc + (size_t)hi * W;
                        const float* wr = wc + ky * 3;
                        for (int kx = 0; kx < K; ++kx) {
                            int wi = wo * S + kx - P;
                            if (wi < 0 || wi >= W) continue;
                            s += wr[kx] * xr[wi];
                        }
                    }
                }
                y[((size_t)oc * H_ + ho) * W_ + wo] = (float)s;
            }
        }
    }
}

std::vector<float> AsrModel::run_aconv(const float* mel_chunk, int chunk_len, int& t_after, const std::string& dbg) {
    // 三层 Conv2d(3x3,stride=2,pad=1)+GELU，纯 C++ 实现（权重见 aconv_w_/aconv_b_）。
    // HF 输入 [B,1,128(mel=H),T(time=W)]。C++ mel_chunk 是 [chunk_len,128]（t 快、mel 慢），
    // 需转置为 x0[c=1, H=128(mel), W=chunk_len(time)] = x0[mel*W + time] = mel_chunk[time*128 + mel]。
    const int W0 = chunk_len, H0 = A_MEL;            // W0=time, H0=mel
    std::vector<float> x0((size_t)1 * H0 * W0);
    for (int t = 0; t < W0; ++t)
        for (int m = 0; m < H0; ++m)
            x0[(size_t)m * W0 + t] = mel_chunk[(size_t)t * H0 + m];

    int H1 = (H0 + 2 - 3) / 2 + 1, W1 = (W0 + 2 - 3) / 2 + 1;
    std::vector<float> y1((size_t)480 * H1 * W1, 0.f);
    conv2d(x0.data(), 1, H0, W0, aconv_w_[0].data(), aconv_b_[0].data(), 480, y1.data());
    for (auto& v : y1) v = gelu_f(v);
    if (!dbg.empty()) dump_cw_raw(dbg + "_o1.bin", y1.data(), 480, H1, W1);

    int H2 = (H1 + 2 - 3) / 2 + 1, W2 = (W1 + 2 - 3) / 2 + 1;
    std::vector<float> y2((size_t)480 * H2 * W2, 0.f);
    conv2d(y1.data(), 480, H1, W1, aconv_w_[1].data(), aconv_b_[1].data(), 480, y2.data());
    for (auto& v : y2) v = gelu_f(v);
    if (!dbg.empty()) dump_cw_raw(dbg + "_o2.bin", y2.data(), 480, H2, W2);

    int H3 = (H2 + 2 - 3) / 2 + 1, W3 = (W2 + 2 - 3) / 2 + 1;
    std::vector<float> y3((size_t)480 * H3 * W3, 0.f);
    conv2d(y2.data(), 480, H2, W2, aconv_w_[2].data(), aconv_b_[2].data(), 480, y3.data());
    for (auto& v : y3) v = gelu_f(v);
    if (!dbg.empty()) dump_cw_raw(dbg + "_o3.bin", y3.data(), 480, H3, W3);

    t_after = W3;  // time 维 = 13（当 chunk_len=100）
    // y3 布局：[c=480, H3=16(mel), W3=13(time)] 行主序，即 y3[c*H3*W3 + f*W3 + t]。
    // PyTorch 把 conv 输出 [b, c=480, f=16, t] 经 permute(0,3,1,2).view 成 [b, t, 7680]，
    // 其中 7680 = (c=480) 外、(f=16) 内，feature 索引 = c*16 + f。
    // 重排为 [t_after][ c*16 + f ] 的连续布局，与 conv_out 权重输入顺序严格一致。
    std::vector<float> flat((size_t)t_after * 480 * 16);
    for (int t = 0; t < t_after; ++t)
        for (int c = 0; c < 480; ++c)
            for (int f = 0; f < 16; ++f)
                flat[(size_t)t * (480 * 16) + (size_t)c * 16 + f] = y3[((size_t)c * H3 + f) * W3 + t];
    return flat;  // [t_after, 7680]
}

void AsrModel::run_aconv_out(const float* x7680, float* out896) {
    // conv_out: Linear(7680 -> 896, 无 bias)，权重 [896, 7680] 行主序（C++ 直接持有）
    const int IN_DIM = 480 * 16;
    for (int o = 0; o < A_DMODEL; ++o) {
        const float* Wr = aconv_out_w_.data() + (size_t)o * IN_DIM;
        float s = 0;
        for (int i = 0; i < IN_DIM; ++i) s += x7680[i] * Wr[i];
        out896[o] = s;
    }
}

void AsrModel::run_apost(const float* x896, float* out1024) {
    // ln_post + proj1(GELU) + proj2；权重 C++ 直接持有（apost_w_），规避 pnnx 导出坑
    const float* p = apost_w_.data();
    const float* ln_w = p;
    const float* ln_b = p + A_DMODEL;
    const float* p1_w = p + A_DMODEL * 2;
    const float* p1_b = p1_w + (size_t)A_DMODEL * A_DMODEL;
    const float* p2_w = p1_b + A_DMODEL;
    const float* p2_b = p2_w + (size_t)A_OUT * A_DMODEL;
    float normed[A_DMODEL];
    layernorm(x896, A_DMODEL, ln_w, ln_b, normed);
    float h[A_DMODEL];
    linear(normed, p1_w, p1_b, A_DMODEL, A_DMODEL, h);
    for (int i = 0; i < A_DMODEL; ++i) h[i] = gelu_f(h[i]);
    linear(h, p2_w, p2_b, A_OUT, A_DMODEL, out1024);
}

void AsrModel::run_apre(int layer, const float* x, float* q, float* k, float* v) {
    // self_attn_layer_norm + q/k/v proj（含 bias）；权重 C++ 直接持有（apre_w_）
    const float* p = apre_w_.data() + (size_t)layer * PRE_LAYER;
    const float* ln_w = p;
    const float* ln_b = p + A_DMODEL;
    const float* q_w = p + A_DMODEL * 2;
    const float* q_b = q_w + (size_t)A_DMODEL * A_DMODEL;
    const float* k_w = q_b + A_DMODEL;
    const float* k_b = k_w + (size_t)A_DMODEL * A_DMODEL;
    const float* v_w = k_b + A_DMODEL;
    const float* v_b = v_w + (size_t)A_DMODEL * A_DMODEL;
    float normed[A_DMODEL];
    layernorm(x, A_DMODEL, ln_w, ln_b, normed);
    linear(normed, q_w, q_b, A_DMODEL, A_DMODEL, q);
    linear(normed, k_w, k_b, A_DMODEL, A_DMODEL, k);
    linear(normed, v_w, v_b, A_DMODEL, A_DMODEL, v);
}

void AsrModel::run_ao(int layer, const float* attn_flat, float* out) {
    // out_proj: Linear(896 -> 896, 有 bias)，权重 [896, 896] 行主序（C++ 直接持有）
    const float* W = ao_w_.data() + (size_t)layer * A_DMODEL * A_DMODEL;
    const float* B = ao_b_.data() + (size_t)layer * A_DMODEL;
    for (int o = 0; o < A_DMODEL; ++o) {
        const float* Wr = W + (size_t)o * A_DMODEL;
        float s = B[o];
        for (int i = 0; i < A_DMODEL; ++i) s += attn_flat[i] * Wr[i];
        out[o] = s;
    }
}

void AsrModel::run_amlp(int layer, const float* x, float* out) {
    // final_layer_norm + fc1(GELU) + fc2；权重 C++ 直接持有（amlp_w_）
    const float* p = amlp_w_.data() + (size_t)layer * MLP_LAYER;
    const float* ln_w = p;
    const float* ln_b = p + A_DMODEL;
    const float* fc1_w = p + A_DMODEL * 2;
    const float* fc1_b = fc1_w + (size_t)A_INTER * A_DMODEL;
    const float* fc2_w = fc1_b + A_INTER;
    const float* fc2_b = fc2_w + (size_t)A_DMODEL * A_INTER;
    float normed[A_DMODEL];
    layernorm(x, A_DMODEL, ln_w, ln_b, normed);
    std::vector<float> h(A_INTER);
    linear(normed, fc1_w, fc1_b, A_INTER, A_DMODEL, h.data());
    for (int i = 0; i < A_INTER; ++i) h[i] = gelu_f(h[i]);
    linear(h.data(), fc2_w, fc2_b, A_DMODEL, A_INTER, out);
}

std::vector<float> AsrModel::debug_conv_stage(const std::vector<float>& mel, int T, std::vector<float>* all_preconv) {
    std::vector<float> out;  // 占位（不跑 encoder）
    std::vector<float> all_pre;
    // 仅处理 chunk0(pos=0) 与 chunk6(pos=600) 做逐层定位（全 30 chunk 太慢），其余跳过。
    for (int pos : {0, 600}) {
        if (pos >= T) break;
        int clen = std::min(A_CONV_CHUNK, T - pos);
        int t_after = 0;
        std::vector<float> conv = run_aconv(mel.data() + (size_t)pos * A_MEL, clen, t_after,
                                            std::string("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/cpp_chunk")
                                                + (pos == 0 ? "0" : "6"));
        all_pre.insert(all_pre.end(), conv.begin(), conv.end());
    }
    if (all_preconv) *all_preconv = all_pre;
    // dump chunk0/6 的 preconvout（拼接，顺序 0 然后 6）
    {
        std::string dbg = std::string("F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b/cpp_preconvout_all.bin");
        FILE* fd = fopen(dbg.c_str(), "wb");
        if (fd) { fwrite(all_pre.data(), sizeof(float), all_pre.size(), fd); fclose(fd); }
    }
    return out;
}

// 音频塔前向：mel [T,128] -> embeddings [total_frames, 1024]
// 复现 HF audio_tower：
//   - chunked conv：每 A_CONV_CHUNK(=n_window*2=100) mel 帧一个 chunk，chunk 间独立处理
//   - conv_out：Linear(7680->896)，GELU 在 conv 图外做
//   - per-chunk Sinusoids 位置编码（每个 chunk 位置从 0 开始）
//   - 18 层 window-attention encoder：HF 用 cu_seqlens 把每个 chunk 划成独立窗口
//     （window_aftercnn = 50*8 = 400 > 单 chunk aftercnn 帧数），块内双向、跨 chunk 不互看
//   - ln_post + proj1(gelu) + proj2 -> 1024
// 由于每个 chunk 是独立窗口且位置编码 per-chunk 重置，逐 chunk 独立处理与 HF 数值等价，
// 同时天然支持任意音频长度（HF 也是按 chunk 处理）。
std::vector<float> AsrModel::run_audio_tower(const std::vector<float>& mel, int T, std::vector<float>* enc_in, std::vector<float>* convout) {
    const std::string ADIR = "F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b";
    // 复现 HF audio_tower（modeling_qwen3_asr.py 第 668-740 行）：
    //   1) chunked conv：每 A_CONV_CHUNK(=n_window*2=100) mel 帧一个 chunk，逐 chunk 独立卷积 + GELU
    //      + conv_out(7680->896) + per-chunk Sinusoids 位置编码（位置从 0 开始，逐 chunk 重置）
    //   2) 把所有 chunk 的帧按 chunk 顺序拼接成 total_seq [total, 896]
//   3) 18 层 encoder，全局双向注意力：
//      HF 源码虽构建了 cu_seqlens 块对角窗口（window_aftercnn=13*(800//100)=104 帧），
//      但 PyTorch 默认 attn_implementation="sdpa" 的 eager/sdpa 路径**不消费** cu_seq_lens
//      参数（仅 flash_attention_2 消费）。实测 layer0 在 cu=[0,104,208,312,390] 与
//      cu=[0,390] 下输出 cos=1.0，即实际为全局双向注意力。故此处用 window=total 严格对齐原版。
    //   4) ln_post + proj1(gelu) + proj2 -> 1024
    std::vector<float> total_seq;          // [total_frames, 896] 拼接后的完整序列（encoder 输入）
    std::vector<float> all_preconv;        // [total_frames, 7680] 调试
    int pos = 0;
    while (pos < T) {
        int clen = std::min(A_CONV_CHUNK, T - pos);  // 本 chunk 的 mel 帧数（最后可能 < 100）
        int t_after = 0;
        // 调试：dump 第 0 个与第 6 个 chunk 喂给 conv 的原始 mel（仅一次）
        if (pos == 0 || pos == 600) {
            std::string dbg = ADIR + "/cpp_mel_chunk" + (pos == 0 ? "0" : "6") + ".bin";
            FILE* fd = fopen(dbg.c_str(), "wb");
            if (fd) { fwrite(mel.data() + (size_t)pos * A_MEL, sizeof(float), (size_t)clen * A_MEL, fd); fclose(fd); }
        }
        std::vector<float> conv = run_aconv(mel.data() + (size_t)pos * A_MEL, clen, t_after,
                                            (pos == 0 || pos == 600) ? ADIR + "/cpp_chunk" + (pos == 0 ? "0" : "6") : std::string(""));
        // 调试：dump chunk0/chunk6 卷积后、conv_out 前的原始输出（[t_after, 7680]）
        if (pos == 0 || pos == 600) {
            std::string dbg = ADIR + "/cpp_preconvout_" + (pos == 0 ? "0" : "6") + ".bin";
            FILE* fd = fopen(dbg.c_str(), "wb");
            if (fd) { fwrite(conv.data(), sizeof(float), conv.size(), fd); fclose(fd); }
        }
        all_preconv.insert(all_preconv.end(), conv.begin(), conv.end());  // 收集完整 preconvout
        // conv: [t_after, 480*16=7680]（GELU 已在 run_aconv 各层后完成）-> conv_out -> + per-chunk 位置编码
        std::vector<float> seq((size_t)t_after * A_DMODEL);
        std::vector<float> posemb((size_t)t_after * A_DMODEL);
        build_sinusoids(t_after, posemb.data());  // 位置从 0 开始（per-chunk）
        for (int tt = 0; tt < t_after; ++tt) {
            float v7680[480 * 16];
            const float* cs = conv.data() + (size_t)tt * (480 * 16);
            for (int i = 0; i < 480 * 16; ++i) v7680[i] = cs[i];
            float v896[A_DMODEL];
            run_aconv_out(v7680, v896);
            if (convout) convout->insert(convout->end(), v896, v896 + A_DMODEL);
            for (int d = 0; d < A_DMODEL; ++d)
                seq[(size_t)tt * A_DMODEL + d] = v896[d] + posemb[(size_t)tt * A_DMODEL + d];
        }
        total_seq.insert(total_seq.end(), seq.begin(), seq.end());
        pos += clen;
    }
    int total = (int)total_seq.size() / A_DMODEL;
    if (enc_in) *enc_in = total_seq;  // encoder 前完整序列（调试）

    // 窗口大小（帧）：
    // PyTorch 默认 attn_implementation="sdpa"，其 eager/sdpa 路径**不消费** cu_seq_lens 参数
    // （只有 flash_attention_2 才消费），因此音频 encoder 实际退化成全局双向注意力。
    // 实测验证：cu=[0,104,208,312,390] 与 cu=[0,390] 下同一层输出 cos=1.0。
    // 为与 PyTorch 原版默认行为（及 golden）严格一致，此处用全局注意力（window=total）。
    int window = total;  // 全局双向注意力
    for (int L = 0; L < A_LAYERS; ++L) {
        if ((L % 3) == 0 || L == A_LAYERS - 1)
            fprintf(stderr, "[audio_tower] layer %d/%d\n", L + 1, A_LAYERS);
        // 1) 计算所有帧的 Q/K/V（逐帧独立）。
        // 注意：此处不使用 omp 并行。原因：run_apre 内部是每个 896 维小 GEMV，粒度太细，
        // omp 的 fork/join 调度开销反而大于收益；且会与 ncnn 默认线程（已统一设为物理核数）
        // 争抢核心。统一把并行交给 ncnn 网络内部的线程池管控更稳妥。
        std::vector<float> q_all((size_t)total * A_HEADS * A_HEAD_DIM);
        std::vector<float> k_all((size_t)total * A_HEADS * A_HEAD_DIM);
        std::vector<float> v_all((size_t)total * A_HEADS * A_HEAD_DIM);
        for (int t = 0; t < total; ++t)
            run_apre(L, total_seq.data() + (size_t)t * A_DMODEL,
                     q_all.data() + (size_t)t * (A_HEADS * A_HEAD_DIM),
                     k_all.data() + (size_t)t * (A_HEADS * A_HEAD_DIM),
                     v_all.data() + (size_t)t * (A_HEADS * A_HEAD_DIM));
        // 2) 全局双向 attention（window=total，与 PyTorch sdpa 默认行为一致；每帧与全部帧交互）
        //    每帧只写自己的 total_seq[t]（不跨帧写），共享只读 k_all/v_all。
        //    同样不在此处开 omp：注意力打分是标量点积，且每帧 thread-local 分配过重，串行即可。
        for (int t = 0; t < total; ++t) {
            std::vector<float> attn(A_HEADS * A_HEAD_DIM);
            std::vector<float> ao(A_DMODEL);
            int bstart = (t / window) * window;
            int bend = std::min(((t / window) + 1) * window, total);
            const float* qh_base = q_all.data() + (size_t)t * (A_HEADS * A_HEAD_DIM);
            for (int h = 0; h < A_HEADS; ++h) {
                const float* qh = qh_base + h * A_HEAD_DIM;
                float acc[A_HEAD_DIM] = {0};
                std::vector<float> scores(bend - bstart);
                float mx = -1e30f;
                for (int si = 0; si < bend - bstart; ++si) {
                    int s = bstart + si;
                    const float* kh = k_all.data() + ((size_t)s * A_HEADS + h) * A_HEAD_DIM;
                    float dot = 0; for (int d = 0; d < A_HEAD_DIM; ++d) dot += qh[d] * kh[d];
                    dot *= A_SCALING;
                    scores[si] = dot; if (dot > mx) mx = dot;
                }
                float sum = 0;
                for (int si = 0; si < bend - bstart; ++si) { scores[si] = expf(scores[si] - mx); sum += scores[si]; }
                float inv = 1.0f / sum;
                for (int si = 0; si < bend - bstart; ++si) {
                    int s = bstart + si;
                    const float* vh = v_all.data() + ((size_t)s * A_HEADS + h) * A_HEAD_DIM;
                    float w = scores[si] * inv;
                    for (int d = 0; d < A_HEAD_DIM; ++d) acc[d] += w * vh[d];
                }
                memcpy(attn.data() + h * A_HEAD_DIM, acc, A_HEAD_DIM * sizeof(float));
            }
            run_ao(L, attn.data(), ao.data());
            for (int i = 0; i < A_DMODEL; ++i) total_seq[(size_t)t * A_DMODEL + i] += ao[i];
        }
        // 3) MLP（每帧独立）。同样不使用 omp：run_amlp 内部是 896 维小 GEMV，粒度太细，
        // 且 run_apost 同理。统一交给 ncnn 内部线程池。
        for (int t = 0; t < total; ++t) {
            std::vector<float> mlpout(A_DMODEL);
            run_amlp(L, total_seq.data() + (size_t)t * A_DMODEL, mlpout.data());
            for (int i = 0; i < A_DMODEL; ++i) total_seq[(size_t)t * A_DMODEL + i] += mlpout[i];
        }
        // 调试：逐层 dump（每层 encoder 后）
        {
            char buf[64];
            snprintf(buf, sizeof(buf), "%s/cpp_layer%02d.bin", ADIR.c_str(), L);
            FILE* fd = fopen(buf, "wb");
            if (fd) { fwrite(total_seq.data(), sizeof(float), total_seq.size(), fd); fclose(fd); }
        }
    }
    // post: ln_post + proj1(gelu) + proj2 -> 1024
    // 不使用 omp：run_apost 是 896->1024 小 GEMV + 逐帧 LayerNorm，粒度细，交给 ncnn 内部线程池。
    std::vector<float> out((size_t)total * A_OUT);
    for (int t = 0; t < total; ++t)
        run_apost(total_seq.data() + (size_t)t * A_DMODEL, out.data() + (size_t)t * A_OUT);

    // 调试：dump 完整 preconvout（[total_frames, 7680]）
    {
        std::string dbg = ADIR + "/cpp_preconvout_all.bin";
        FILE* fd = fopen(dbg.c_str(), "wb");
        if (fd) { fwrite(all_preconv.data(), sizeof(float), all_preconv.size(), fd); fclose(fd); }
    }
    return out;  // [total_frames, 1024]
}

// 端到端 ASR：构造 prompt 并注入音频 embeddings 后解码
std::vector<int> AsrModel::generate_asr(const std::vector<float>& audio_emb, int L, int max_new,
                                      struct Tokenizer* ptok) {
    reset_cache();
    n_audio_pad_ = L;
    // 构造完整 prompt：PREFIX + L×audio_pad + SUFFIX
    std::vector<int> prompt = PREFIX_IDS;
    for (int i = 0; i < L; ++i) prompt.push_back(AUDIO_PAD_ID);
    for (int x : SUFFIX_IDS) prompt.push_back(x);
    int n = (int)prompt.size();
#ifdef ASR_PRINT_TOKENS
    auto t_pre0 = std::chrono::steady_clock::now();
#endif

    // prefill：处理 prompt[0 .. n-2]，audio_pad 位置用 audio_emb 注入
    int frame = 0;
    for (int i = 0; i + 1 < n; ++i) {
        int tok = prompt[i];
        if (tok == AUDIO_PAD_ID) {
            process_one(audio_emb.data() + (size_t)frame * A_OUT);
            ++frame;
        } else {
            std::vector<float> x; token_embed(tok, x);
            process_one(x.data());
        }
        if ((i & 255) == 0)
            fprintf(stderr, "[prefill] %d/%d\n", i, n);
    }
    // 最后一个 prompt token 交给 step 处理（避免重复 prefill）
    int last = prompt[n - 1];
    int tok;
    if (last == AUDIO_PAD_ID) {
        // 理论上最后一个不会是 audio_pad（SUFFIX 末尾是普通 token），但防御性处理
        std::vector<float> h = process_one(audio_emb.data() + (size_t)frame * A_OUT);
        // 用 h 算 logits 取 argmax（与 step 复用同一 lm_head_gemv，数值一致）
        std::vector<float> nrm(A_DMODEL);
        rmsnorm(h.data(), A_OUT, norm_w_.data(), nrm.data());
        std::vector<float> logits(VOCAB);
        lm_head_gemv(nrm.data(), logits.data());
        tok = argmax_logits(logits.data());
    } else {
        tok = step(last, false);  // 不 reset
    }
#ifdef ASR_PRINT_TOKENS
    auto t_pre1 = std::chrono::steady_clock::now();
    fprintf(stderr, "[prefill] done: %.0f ms (%d tokens)\n",
            std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count(), n);
#endif

    // 贪心 decode，收集 <asr_text> 之后到 <im_end> 之前的 token
    bool in_text = false;
    std::vector<int> gen;
#ifdef ASR_PRINT_TOKENS
    std::string streamed;  // 已打印的前缀，用于增量输出
#endif
    for (int st = 0; st < max_new; ++st) {
        if (tok == ASR_TEXT_ID) { in_text = true; tok = step(tok, false); continue; }
        if (tok == IM_END_ID) break;
        if (in_text) {
            gen.push_back(tok);
#ifdef ASR_PRINT_TOKENS
            // 每生成一个文本 token 即时增量解码并打印新增部分
            if (ptok) {
                std::string cur = ptok->decode(gen);
                if (cur.size() > streamed.size()) {
                    fwrite(cur.data() + streamed.size(), 1, cur.size() - streamed.size(), stdout);
                    fflush(stdout);
                }
                streamed = cur;
            }
#endif
        }
        // step()（生成下一个 token 的前向）才是真正的耗时所在，计时必须包含它
        auto t_s0 = std::chrono::steady_clock::now();
        tok = step(tok, false);
        auto t_s1 = std::chrono::steady_clock::now();
#ifdef ASR_PRINT_TOKENS
        fprintf(stderr, "  [step] +%.1f ms (next_tok=%d)\n",
                std::chrono::duration<double, std::milli>(t_s1 - t_s0).count(), tok);
        fflush(stderr);
#endif
    }
#ifdef ASR_PRINT_TOKENS
    if (ptok) { fputc('\n', stdout); fflush(stdout); }
#endif
    return gen;
}

}  // namespace qasr
