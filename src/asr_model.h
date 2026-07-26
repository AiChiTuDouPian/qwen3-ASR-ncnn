// Qwen3-ASR ncnn 推理核心头文件
// 文本解码器：embed / decoder_{NN}_pre|o|mlp / decoder_norm / lm_head
// 注意力(GQA) + interleaved RoPE + 残差 在 C++ 精确复现，保证与 PyTorch 原版一致。
#pragma once
#include <string>
#include <vector>
#include "net.h"

namespace qasr {

// ---- 模型常量（与 config.json 文本 decoder 一致）----
static const int HIDDEN    = 1024;
static const int NLAYERS   = 28;
static const int NHEAD     = 16;     // query heads
static const int NKV       = 8;      // kv heads (GQA)
static const int HEAD_DIM  = 128;
static const int NREP      = NHEAD / NKV;  // 2
static const int ATTN_FLAT = NHEAD * HEAD_DIM;  // 2048
static const int INTER     = 3072;
static const int VOCAB     = 151936;
static const float NORM_EPS   = 1e-6f;
static const float ROPE_THETA = 1000000.0f;
static const float SCALING    = 1.0f / std::sqrt((float)HEAD_DIM);

// 特殊 token（config + 官方 processor）
static const int AUDIO_START_ID = 151669;
static const int AUDIO_END_ID   = 151670;
static const int AUDIO_PAD_ID   = 151676;   // <|audio_pad|>
static const int ASR_TEXT_ID    = 151704;   // <asr_text>
static const int IM_START_ID    = 151644;
static const int IM_END_ID      = 151645;
static const int SPECIAL_BEGIN  = 151643;

// 默认 chat 模板（与官方 processor 对齐）：
// <|im_start|> system \n <|im_end|> \n <|im_start|> user \n <|audio_start|> {L × audio_pad} <|audio_end|> <|im_end|> \n <|im_start|> assistant \n
extern const std::vector<int> PREFIX_IDS;
extern const std::vector<int> SUFFIX_IDS;

// 简单 BPE（byte-level）tokenizer 接口（实现在 tokenizer.cpp）
struct Tokenizer;

// ---- 模型封装 ----
class AsrModel {
public:
    bool load(const std::string& dir);   // dir: 含 *.ncnn + model.json 的目录
    // 给定 prefill token 序列，返回贪心生成 token 列表（不含 prompt）
    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              bool use_cache = true);

    // 供音频前端使用：取某 token 的 embedding
    void token_embed(int tok, std::vector<float>& out);  // out[HIDDEN]
    // 逐 token decode 一步（缓存式），返回 next token
    int step(int tok, bool first);
    void reset_cache();

    int n_audio_pad_in_last() const { return n_audio_pad_; }

    // 调试：prefill prompt[:-1] 后，对首个解码步输出 top-k (token,logit)
    void debug_topk(const std::vector<int>& prompt, int k);
    // 调试：prefill prompt[:-1] 后，处理 prompt[-1]，把最后一层 hidden（1024）dump 到文件
    void debug_dump_hidden(const std::vector<int>& prompt, const std::string& path);
    // 调试：处理 prompt[-1] 到第 L 层（含）后 dump hidden；L<0 表示全部
    void debug_dump_upto_layer(const std::vector<int>& prompt, int L, const std::string& path);
    // 调试：处理 prompt[-1] 的 layer0，dump 旋转后的 q（ATTN_FLAT）到文件
    void debug_dump_q_roped(const std::vector<int>& prompt, const std::string& path);
    // 调试：逐层 dump hidden（prefill 到 prompt[-2]，处理 prompt[-1] 后取每层输出）。
    // 输出 dir/_cpp_layers.bin：[(L+1)*HIDDEN] 行主序，第 0 块=第0层后，...第 L 块=第 L 层后
    void debug_dump_layers(const std::vector<int>& prompt, const std::string& dir);

    // ---- 音频塔 ----
    // 输入 mel：[T, 128] 行主序（T = mel 帧数），返回 [T_after, A_DMODEL] 音频 embeddings
    std::vector<float> run_audio_tower(const std::vector<float>& mel, int T, std::vector<float>* enc_in = nullptr, std::vector<float>* convout = nullptr);

    // 调试：只跑卷积阶段（run_aconv 逐 chunk），跳过 18 层 encoder，收集完整 preconvout([T',7680])。
    // 比 run_audio_tower 快很多，用于隔离 conv 偏差。
    std::vector<float> debug_conv_stage(const std::vector<float>& mel, int T, std::vector<float>* all_preconv = nullptr);

    // 端到端 ASR：给定音频 embeddings（audio_emb: [L, 1024]）与帧数 L，
    // 构造 PREFIX + L×audio_pad + SUFFIX 的 prompt，注入音频后 prefill + 贪心 decode，
    // 收集 <asr_text>...<im_end> 之间的 token 返回（不含标记本身）。
    // ptok: 若非 nullptr 且定义了 ASR_PRINT_TOKENS，则每生成一个文本 token 即时增量解码并打印。
    std::vector<int> generate_asr(const std::vector<float>& audio_emb, int L, int max_new,
                                  struct Tokenizer* ptok = nullptr);

private:
    ncnn::Net net_embed_;
    ncnn::Net net_pre_[NLAYERS], net_o_[NLAYERS], net_mlp_[NLAYERS], net_norm_;
    std::vector<float> embed_w_;   // [VOCAB, HIDDEN] 行主序（C++ 直接持有，lm_head tie）
    std::vector<float> norm_w_;    // [HIDDEN]
    // Qwen3 q_norm / k_norm：每层一个 [HEAD_DIM] 向量，对每个 head 内 128 维做 RMSNorm
    std::vector<float> qnorm_w_[NLAYERS];
    std::vector<float> knorm_w_[NLAYERS];

    // KV cache: 每层 [npos, NKV, HEAD_DIM]
    std::vector<std::vector<float>> kc_, vc_;
    int npos_ = 0;
    int n_audio_pad_ = 0;

    // ---- 音频塔常量 ----
    static const int A_DMODEL = 896;
    static const int A_LAYERS = 18;
    static const int A_HEADS  = 14;
    static const int A_HEAD_DIM = 64;
    static const int A_INTER  = 3584;
    static const int A_OUT    = 1024;       // proj2 输出（注入文本 decoder 的维度）
    static const int A_CONV_CHUNK;          // n_window*2 = 50*2（在 .cpp 定义）
    static const int A_PER_CHUNK_AFTER = 13; // _get_feat_extract_output_lengths(100)：满 chunk 卷积后帧数
    static const int A_WINDOW_INFER = 800;
    static const int A_MEL = 128;
    static const float A_SCALING;           // 1/sqrt(A_HEAD_DIM)
    // 音频塔卷积层：3 个 Conv2d(3x3, stride=2, pad=1) + GELU，权重 C++ 直接持有（纯 fp32 .bin 导出，
    // 规避 pnnx 对卷积图的导出损坏）。aconv_w_[k]=[out_c,in_c,3,3] 行主序，aconv_b_[k]=[out_c]。
    std::vector<float> aconv_w_[3];
    std::vector<float> aconv_b_[3];
    // 音频塔纯权重（C++ 直接持有，规避 pnnx 对孤立 Linear/LayerNorm 图的导出坑）：
    //   pre : per-layer ln_w,ln_b, q_w,q_b,k_w,k_b,v_w,v_b
    //   mlp : per-layer ln_w,ln_b, fc1_w,fc1_b, fc2_w,fc2_b
    //   post: ln_w,ln_b, p1_w,p1_b, p2_w,p2_b
    //   o   : out_proj weight[896,896]+bias[896]（按层拼接）
    //   aconv_out: conv_out weight[896,7680]（无 bias）
    std::vector<float> apre_w_;        // [A_LAYERS * PRE_LAYER]
    std::vector<float> amlp_w_;        // [A_LAYERS * MLP_LAYER]
    std::vector<float> apost_w_;       // [POST_LAYER]
    std::vector<float> ao_w_;          // [A_LAYERS, A_DMODEL, A_DMODEL] 行主序
    std::vector<float> ao_b_;          // [A_LAYERS, A_DMODEL]
    std::vector<float> aconv_out_w_;   // [A_DMODEL, 480*16] 行主序（conv_out 无 bias）
    static const int PRE_LAYER;        // A_DMODEL*2 + A_DMODEL*A_DMODEL*3 + A_DMODEL*3
    static const int MLP_LAYER;        // A_DMODEL*2 + A_INTER*A_DMODEL + A_INTER + A_DMODEL*A_INTER + A_DMODEL
    static const int POST_LAYER;       // A_DMODEL*2 + A_DMODEL*A_DMODEL + A_DMODEL + A_OUT*A_DMODEL + A_OUT

    void run_pre(int layer, const float* x, float* q, float* k, float* v);   // q:[NHEAD*HD] k/v:[NKV*HD]
    void run_o(int layer, const float* attn_flat, float* out);  // attn_flat:[ATTN_FLAT] -> out[HIDDEN]
    void run_mlp(int layer, const float* x, float* out);        // x:[HIDDEN] -> out[HIDDEN]
    void rmsnorm(const float* x, int n, const float* w, float* out);
    // 对每个 head（HEAD_DIM 维）做 RMSNorm（Qwen3 q_norm/k_norm，eps=NORM_EPS）
    void head_rmsnorm(const float* x, int nhead, const float* w, float* out);
    // Qwen3/Llama 风格 rotate_half RoPE：dim=128，分前后两半 (x[i], x[i+64]) 配对旋转
    void rope_rotate_half(const float* x, int dim, const float* cosv, const float* sinv, float* out);
    void build_rope(int pos, float* cosv, float* sinv);  // cosv/sinv: [HEAD_DIM/2]
    int  argmax_logits(const float* logits);
    // lm_head：logits[v] = nrm · embed_w_[v]（与 embed 共享权重 tied）。V=151936 为粗粒度，
    // 用 omp 按词块并行 + simd 向量化点积，替换原单线程标量三重循环（约 1.56 亿次乘加）。
    void lm_head_gemv(const float* nrm, float* logits);
    // 处理单个 token（位置 npos_），更新 KV cache，返回 hidden；uptoL<0 表示全部层
    std::vector<float> process_one(const float* x_in, int uptoL = -1);

    // ---- 音频塔内部 ----
    // 运行 conv 子图：输入 mel_chunk [1,1,128,chunk_len]，输出 [T',480*16] 行主序
    std::vector<float> run_aconv(const float* mel_chunk, int chunk_len, int& t_after, const std::string& dbg = "");
    void run_aconv_out(const float* x7680, float* out896);          // [1,1,7680] -> [1,1,896]
    void run_apost(const float* x896, float* out1024);              // [1,1,896] -> [1,1,1024]
    void run_apre(int layer, const float* x, float* q, float* k, float* v); // [1,1,896] -> q/k/v
    void run_ao(int layer, const float* attn_flat, float* out);     // [A_HEADS*A_HEAD_DIM] -> [A_DMODEL]
    void run_amlp(int layer, const float* x, float* out);           // [1,1,896] -> [1,1,896]
    // 音频 Sinusoids 位置编码：position 0..n-1，输出 [n, 896]（前 448 sin，后 448 cos）
    void build_sinusoids(int n, float* out);
};

}  // namespace qasr
