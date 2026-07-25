def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]  # indexed by byte


arr = bytes_to_unicode()


def esc(c):
    if c == "\\":
        return "\\\\"
    if c == '"':
        return '\\"'
    return c


lines = ["const char* Tokenizer::BYTE_ENCODER[256] = {"]
for i in range(0, 256, 16):
    chunk = arr[i:i + 16]
    lines.append("    " + ",".join('"' + esc(c) + '"' for c in chunk) + ",")
lines.append("};")
with open("byte_encoder_c.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("written", len(arr), "entries")
