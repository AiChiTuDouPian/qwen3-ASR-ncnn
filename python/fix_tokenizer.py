# 正确导出 vocab.txt(按 id 排序: id->token) 与 special_tokens.txt(id\tcontent)
import os, json
OUT = r"F:/Qwen-ASR/Qwen-ASR-ncnn/assets/qwen3_asr_0.6b"
VOCAB_JSON = r"F:/Qwen-ASR/modle/vocab.json"
TOK_CFG = r"F:/Qwen-ASR/modle/tokenizer_config.json"

with open(VOCAB_JSON, "r", encoding="utf-8") as f:
    raw = json.load(f)          # token_str -> id
print("vocab.json entries:", len(raw), "sample:", list(raw.items())[:3])

# 反转：id -> token
id2tok = {}
for tok, iid in raw.items():
    id2tok[int(iid)] = tok
maxid = max(id2tok)
print("max id:", maxid, "missing count:", sum(1 for i in range(maxid+1) if i not in id2tok))

with open(os.path.join(OUT, "vocab.txt"), "w", encoding="utf-8", newline="\n") as f:
    for i in range(maxid + 1):
        f.write(id2tok.get(i, "") + "\n")
print("wrote vocab.txt lines:", maxid + 1)

# special tokens
special = []
if os.path.exists(TOK_CFG):
    with open(TOK_CFG, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for a in cfg.get("added_tokens", []):
        special.append((a["id"], a["content"]))
with open(os.path.join(OUT, "special_tokens.txt"), "w", encoding="utf-8", newline="\n") as f:
    for sid, content in sorted(special):
        f.write(f"{sid}\t{content}\n")
print("wrote special_tokens.txt entries:", len(special))

# sanity: decode the 25 transcription ids
ids = [41146, 82699, 74763, 3837, 35727, 100155, 99851, 104594, 3837, 103654,
       100155, 82894, 99465, 3837, 103110, 100057, 103155, 3837, 85361, 102551,
       99528, 100180, 3837, 104700, 1773]
def bytes_to_unicode():
    bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    cs = bs[:]; n=0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+n); n+=1
    return {b:chr(c) for b,c in zip(bs,cs)}
u2b = {v:k for k,v in bytes_to_unicode().items()}
raw = "".join(id2tok.get(i,"") for i in ids)
out = bytearray()
for ch in raw:
    if ord(ch) in u2b: out.append(u2b[ord(ch)])
    else: out.extend(ch.encode("utf-8"))
print("DECODE SAMPLE:", out.decode("utf-8", errors="replace"))
