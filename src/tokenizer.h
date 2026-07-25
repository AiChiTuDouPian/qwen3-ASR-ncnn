// 最小 byte-level BPE tokenizer（decode-only）
// 用于把生成 token 序列解码为可读文本（验证用）。
// 加载 vocab.txt（id->token）+ merges.txt（GPT-2 byte-level）。
#pragma once
#include <string>
#include <vector>
#include <unordered_map>

namespace qasr {

class Tokenizer {
public:
    bool load(const std::string& dir);
    // ids -> UTF-8 文本
    std::string decode(const std::vector<int>& ids, bool skip_special = true);
    const std::unordered_map<int, std::string>& vocab() const { return special_id_; }

private:
    std::vector<std::string> id2tok_;
    std::unordered_map<int, std::string> special_id_;
    // GPT-2 byte -> unicode 映射
    static const char* BYTE_ENCODER[256];
    std::string bytes_to_unicode(const std::string& raw_bytes);
};

}  // namespace qasr
