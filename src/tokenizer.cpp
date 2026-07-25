// 最小 byte-level BPE tokenizer 实现（decode-only）
#include "tokenizer.h"
#include <cstdio>
#include <fstream>
#include <sstream>

namespace qasr {

// GPT-2 byte-level 编码表（bytes_to_unicode）
const char* Tokenizer::BYTE_ENCODER[256] = {
    "\u0100","\u0101","\u0102","\u0103","\u0104","\u0105","\u0106","\u0107",
    "\u0108","\u0109","\u010A","\u010B","\u010C","\u010D","\u010E","\u010F",
    "\u0110","\u0111","\u0112","\u0113","\u0114","\u0115","\u0116","\u0117",
    "\u0118","\u0119","\u011A","\u011B","\u011C","\u011D","\u011E","\u011F",
    "\u0120","!","\"","#","$","%","&","'",
    "(",")","*","+",",","-",".","/",
    "0","1","2","3","4","5","6","7",
    "8","9",":",";","<","=",">","?",
    "@","A","B","C","D","E","F","G",
    "H","I","J","K","L","M","N","O",
    "P","Q","R","S","T","U","V","W",
    "X","Y","Z","[","\\","]","^","_",
    "`","a","b","c","d","e","f","g",
    "h","i","j","k","l","m","n","o",
    "p","q","r","s","t","u","v","w",
    "x","y","z","{","|","}","~","\u0121",
    "\u0122","\u0123","\u0124","\u0125","\u0126","\u0127","\u0128","\u0129",
    "\u012A","\u012B","\u012C","\u012D","\u012E","\u012F","\u0130","\u0131",
    "\u0132","\u0133","\u0134","\u0135","\u0136","\u0137","\u0138","\u0139",
    "\u013A","\u013B","\u013C","\u013D","\u013E","\u013F","\u0140","\u0141",
    "\u0142","\u00A1","\u00A2","\u00A3","\u00A4","\u00A5","\u00A6","\u00A7",
    "\u00A8","\u00A9","\u00AA","\u00AB","\u00AC","\u0143","\u00AE","\u00AF",
    "\u00B0","\u00B1","\u00B2","\u00B3","\u00B4","\u00B5","\u00B6","\u00B7",
    "\u00B8","\u00B9","\u00BA","\u00BB","\u00BC","\u00BD","\u00BE","\u00BF",
    "\u00C0","\u00C1","\u00C2","\u00C3","\u00C4","\u00C5","\u00C6","\u00C7",
    "\u00C8","\u00C9","\u00CA","\u00CB","\u00CC","\u00CD","\u00CE","\u00CF",
    "\u00D0","\u00D1","\u00D2","\u00D3","\u00D4","\u00D5","\u00D6","\u00D7",
    "\u00D8","\u00D9","\u00DA","\u00DB","\u00DC","\u00DD","\u00DE","\u00DF",
    "\u00E0","\u00E1","\u00E2","\u00E3","\u00E4","\u00E5","\u00E6","\u00E7",
    "\u00E8","\u00E9","\u00EA","\u00EB","\u00EC","\u00ED","\u00EE","\u00EF",
    "\u00F0","\u00F1","\u00F2","\u00F3","\u00F4","\u00F5","\u00F6","\u00F7",
    "\u00F8","\u00F9","\u00FA","\u00FB","\u00FC","\u00FD","\u00FE","\u00FF",
};
;

static std::string load_text(const std::string& p) {
    std::ifstream f(p);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

bool Tokenizer::load(const std::string& dir) {
    // vocab.txt: 每行一个 token（按 id 顺序）
    std::string vt = load_text(dir + "/vocab.txt");
    std::istringstream ss(vt);
    std::string line;
    id2tok_.clear();
    while (std::getline(ss, line)) {
        // 去掉可能的 \r
        if (!line.empty() && line.back() == '\r') line.pop_back();
        id2tok_.push_back(line);
    }
    // special tokens
    std::string sp = dir + "/special_tokens.txt";
    std::ifstream fsp(sp);
    if (fsp) {
        std::string l;
        while (std::getline(fsp, l)) {
            if (l.empty()) continue;
            size_t tab = l.find('\t');
            if (tab == std::string::npos) continue;
            int id = std::stoi(l.substr(0, tab));
            std::string content = l.substr(tab + 1);
            special_id_[id] = content;
        }
    }
    return !id2tok_.empty();
}

std::string Tokenizer::bytes_to_unicode(const std::string& raw) {
    std::string out;
    for (unsigned char c : raw) out += BYTE_ENCODER[c];
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) {
    // 1) 收集 token 文本（byte-level 字符）
    std::string merged;
    std::vector<std::string> pieces;
    for (int id : ids) {
        if (skip_special && special_id_.count(id)) continue;
        if (id < 0 || id >= (int)id2tok_.size()) continue;
        pieces.push_back(id2tok_[id]);
    }
    // 2) 把每个 piece 视为 byte-level unicode 串，转回原始字节，再 UTF-8 解码
    //    每个 piece 由 BYTE_ENCODER 的字符组成（每个原始字节 -> 一个 unicode 码点）。
    //    我们反向：用 BYTE_ENCODER 建立 unicode->byte。
    static std::unordered_map<std::string, unsigned char> uni2byte;
    if (uni2byte.empty()) {
        for (int i = 0; i < 256; ++i) uni2byte[BYTE_ENCODER[i]] = (unsigned char)i;
    }
    std::string raw_bytes;
    for (const auto& p : pieces) {
        // p 是若干 unicode 码点（每个对应一个原始字节）
        // 这些码点是 UTF-8 编码的，需要解析成码点再查表
        size_t i = 0;
        while (i < p.size()) {
            unsigned char c = (unsigned char)p[i];
            int cp = 0, n = 0;
            if (c < 0x80) { cp = c; n = 1; }
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
            else { cp = c & 0x07; n = 4; }
            for (int k = 1; k < n; ++k) cp = (cp << 6) | ((unsigned char)p[i + k] & 0x3F);
            i += n;
            std::string u;
            // 把 cp 转 UTF-8 再查表（或直接存码点）
            // 直接比较：构造该码点的 UTF-8
            char buf[5] = {0};
            if (cp < 0x80) buf[0] = (char)cp;
            else if (cp < 0x800) { buf[0] = (char)(0xC0 | (cp >> 6)); buf[1] = (char)(0x80 | (cp & 0x3F)); }
            else { buf[0] = (char)(0xE0 | (cp >> 12)); buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); buf[2] = (char)(0x80 | (cp & 0x3F)); }
            u = buf;
            auto it = uni2byte.find(u);
            if (it != uni2byte.end()) raw_bytes.push_back((char)it->second);
            else raw_bytes.push_back('?');  // 未知码点（理论上不应发生）
        }
    }
    return raw_bytes;  // raw_bytes 即原始 UTF-8 文本
}

}  // namespace qasr
