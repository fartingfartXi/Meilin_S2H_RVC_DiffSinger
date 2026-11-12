# -*- coding: utf-8 -*-
"""
build_s2h_v3.py  (只用 Python 標準庫)

依設定檔修補 RVC-Packer 產生的 S2H 聲庫:
  acoustic.onnx   : (1) 全域無聲清單與各別名符號的 F0 旗標 (S2H 看到的 F0 = 0)
                    (2) 別名符號 -> 真實音素的嵌入對應 (SP 判斷不受影響)
  dsdur/linguistic.onnx : 全域時長與別名符號時長
  phonemes.txt    : 別名符號的編號改名
用法:
  python build_s2h_v3.py --config s2h_symbols_config_v2.txt --acoustic acoustic.onnx \
         --linguistic dsdur/linguistic.onnx --phonemes phonemes.txt --outdir out
  python build_s2h_v3.py --info 某個.onnx       # 印出檔案內記錄的版本與設定
輸出: out/acoustic.onnx, out/dsdur/linguistic.onnx, out/phonemes.txt (根目錄與 dsdur/ 各放一份), out/report.txt
"""
import argparse, os, struct, sys

# ---------------- protobuf 基本工具 ----------------
def venc(n):
    out = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        if n: out.append(b | 0x80)
        else: out.append(b); return bytes(out)
def vdec(b, i):
    r = 0; s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80: return r, i
        s += 7
def ld(f, p): return venc(f << 3 | 2) + venc(len(p)) + p
def vi(f, n): return venc(f << 3) + venc(n)
def fields(b, s, e):
    i = s
    while i < e:
        t0 = i; k, i = vdec(b, i); f, w = k >> 3, k & 7
        if w == 0: _, j = vdec(b, i); yield f, w, t0, i, j; i = j
        elif w == 2: l, i2 = vdec(b, i); yield f, w, t0, i2, i2 + l; i = i2 + l
        elif w == 1: yield f, w, t0, i, i + 8; i += 8
        elif w == 5: yield f, w, t0, i, i + 4; i += 4
        else: raise ValueError("wire type %d" % w)
def attr_int(name, v): return ld(5, ld(1, name.encode()) + vi(3, v) + vi(20, 2))
def node(op, ins, outs, name, attrs=b""):
    p = b"".join(ld(1, x.encode()) for x in ins) + b"".join(ld(2, x.encode()) for x in outs)
    return ld(1, p + ld(3, name.encode()) + ld(4, op.encode()) + attrs)
def tensor(name, dims, dtype, raw):
    return ld(5, b"".join(vi(1, d) for d in dims) + vi(2, dtype) + ld(8, name.encode()) + ld(9, raw))
FLOAT, INT64 = 1, 7
def meta_entry(k, v): return ld(14, ld(1, k.encode()) + ld(2, v.encode()))   # ModelProto.metadata_props

def read_meta(b):
    out = {}
    for f, w, t0, s, e in fields(b, 0, len(b)):
        if f == 14:
            k = v = None
            for f2, w2, _, s2, e2 in fields(b, s, e):
                if f2 == 1: k = b[s2:e2].decode()
                elif f2 == 2: v = b[s2:e2].decode("utf-8", "replace")
            out[k] = v
    return out

# ---------------- 設定檔 ----------------
def parse_config(path):
    cfg = {"version": "?", "unvoiced": [], "duration": {}, "slots": []}
    for ln in open(path, encoding="utf-8"):
        ln = ln.split("#")[0].strip()
        if not ln: continue
        parts = ln.split()
        key = parts[0]
        if key == "version": cfg["version"] = parts[1]
        elif key == "unvoiced": cfg["unvoiced"] += parts[1:]
        elif key == "duration":
            for kv in parts[1:]:
                t, v = kv.rsplit("=", 1); cfg["duration"][t] = float(v)
        elif key == "slot":
            d = {"name": parts[1]}
            for kv in parts[2:]:
                k, v = kv.split("=", 1); d[k] = v
            d["id"] = int(d["id"]); d["frames"] = float(d["frames"])
            if d.get("f0") not in ("voiced", "unvoiced"): sys.exit("slot %s 的 f0 要是 voiced 或 unvoiced" % d["name"])
            cfg["slots"].append(d)
        else: sys.exit("設定檔看不懂這一行: " + ln)
    return cfg

# ---------------- linguistic.onnx: 時長表 ----------------
def patch_linguistic(b, durations_by_id, version, summary, n_total):
    top = list(fields(b, 0, len(b)))
    gs, ge = [(s, e) for f, w, t0, s, e in top if f == 7][0]
    body = bytearray(); done = False
    for f, w, t0, s, e in fields(b, gs, ge):
        if f == 5:
            name = None; dims = []; raw = None; dt = None
            for f2, w2, _, s2, e2 in fields(b, s, e):
                if f2 == 8: name = b[s2:e2].decode()
                elif f2 == 1: dims.append(vdec(b, s2)[0])
                elif f2 == 2: dt = vdec(b, s2)[0]
                elif f2 == 9: raw = b[s2:e2]
            if name == "embed.weight":
                if dt != 1 or len(dims) != 2 or len(raw) != dims[0] * dims[1] * 4: sys.exit("embed.weight 格式不符")
                rows, cols = dims; table = bytearray(raw)
                if n_total > rows: table += bytes((n_total - rows) * cols * 4)     # 新增列 (全 0), 之後由時長設定填入
                for i, v in durations_by_id.items():
                    if i >= n_total: sys.exit("時長編號 %d 超出詞表" % i)
                    struct.pack_into("<f", table, i * cols * 4, float(v))
                body += tensor("embed.weight", [max(rows, n_total), cols], FLOAT, bytes(table)); done = True
                continue
        body += b[t0:e]
    if not done: sys.exit("找不到 embed.weight")
    out = bytearray()
    for f, w, t0, s, e in top: out += (ld(7, bytes(body)) if f == 7 else b[t0:e])
    out += meta_entry("s2h_symbols_version", version) + meta_entry("s2h_symbols_summary", summary)
    return bytes(out)

# ---------------- acoustic.onnx: 無聲旗標 + 嵌入對應 ----------------
def patch_acoustic(b, nvocab, uv_ids, remap, version, summary):
    top = list(fields(b, 0, len(b)))
    gs, ge = [(s, e) for f, w, t0, s, e in top if f == 7][0]
    if b"_uv_table" in b[gs:ge] or b"_slot_remap" in b[gs:ge]: sys.exit("這個 acoustic.onnx 已被修補過, 請用原始檔")
    uv_table = struct.pack("<%df" % nvocab, *[1.0 if i in uv_ids else 0.0 for i in range(nvocab)])
    remap_raw = struct.pack("<%dq" % nvocab, *[remap.get(i, i) for i in range(nvocab)])
    inits = b"".join([
        tensor("_uv_table", [nvocab], FLOAT, uv_table),
        tensor("_slot_remap", [nvocab], INT64, remap_raw),
        tensor("_uv_axis1", [], INT64, struct.pack("<q", 1)), tensor("_uv_idx1", [], INT64, struct.pack("<q", 1)),
        tensor("_uv_zero", [], FLOAT, struct.pack("<f", 0.0)), tensor("_uv_onef", [], FLOAT, struct.pack("<f", 1.0)),
        tensor("_uv_shape1T1", [3], INT64, struct.pack("<3q", 1, -1, 1)),
        tensor("_uv_axes1", [1], INT64, struct.pack("<q", 1)), tensor("_uv_axes2", [1], INT64, struct.pack("<q", 2))])
    N = [node("Gather", ["_slot_remap", "tokens"], ["_slot_tokens"], "_slot_n0"),
         node("Gather", ["_uv_table", "tokens"], ["_uv_tok"], "_uv_n1"),
         node("Cast", ["durations"], ["_uv_dur"], "_uv_n2", attr_int("to", FLOAT)),
         node("CumSum", ["_uv_dur", "_uv_axis1"], ["_uv_cum"], "_uv_n3"),
         node("Sub", ["_uv_cum", "_uv_dur"], ["_uv_lo"], "_uv_n4"),
         node("Shape", ["f0"], ["_uv_shape"], "_uv_n5"),
         node("Gather", ["_uv_shape", "_uv_idx1"], ["_uv_T"], "_uv_n6"),
         node("Cast", ["_uv_T"], ["_uv_Tf"], "_uv_n7", attr_int("to", FLOAT)),
         node("Range", ["_uv_zero", "_uv_Tf", "_uv_onef"], ["_uv_idx"], "_uv_n8"),
         node("Reshape", ["_uv_idx", "_uv_shape1T1"], ["_uv_idx3"], "_uv_n9"),
         node("Unsqueeze", ["_uv_lo", "_uv_axes1"], ["_uv_lo3"], "_uv_n10"),
         node("Unsqueeze", ["_uv_cum", "_uv_axes1"], ["_uv_cum3"], "_uv_n11"),
         node("Unsqueeze", ["_uv_tok", "_uv_axes1"], ["_uv_tok3"], "_uv_n12"),
         node("GreaterOrEqual", ["_uv_idx3", "_uv_lo3"], ["_uv_ge"], "_uv_n13"),
         node("Less", ["_uv_idx3", "_uv_cum3"], ["_uv_lt"], "_uv_n14"),
         node("And", ["_uv_ge", "_uv_lt"], ["_uv_in"], "_uv_n15"),
         node("Cast", ["_uv_in"], ["_uv_exp"], "_uv_n16", attr_int("to", FLOAT)),
         node("Mul", ["_uv_exp", "_uv_tok3"], ["_uv_m3"], "_uv_n17"),
         node("ReduceSum", ["_uv_m3", "_uv_axes2"], ["_uv_frame"], "_uv_n18", attr_int("keepdims", 0)),
         node("Sub", ["_uv_onef", "_uv_frame"], ["_uv_keep"], "_uv_n19"),
         node("Mul", ["f0", "_uv_keep"], ["_uv_f0"], "_uv_n20")]
    body = bytearray(b"".join(N)); rew_f0 = rew_tok = 0
    for f, w, t0, s, e in fields(b, gs, ge):
        if f == 1:
            nb = b[s:e]; ins = [nb[s2:e2] for f2, w2, _, s2, e2 in fields(nb, 0, len(nb)) if f2 == 1]
            has_emb = any(b"phone_emb" in x for x in ins)
            out = bytearray()
            for f2, w2, t2, s2, e2 in fields(nb, 0, len(nb)):
                if f2 == 1 and nb[s2:e2] == b"f0": out += ld(1, b"_uv_f0"); rew_f0 += 1
                elif f2 == 1 and has_emb and nb[s2:e2] == b"tokens": out += ld(1, b"_slot_tokens"); rew_tok += 1
                else: out += nb[t2:e2]
            body += ld(1, bytes(out))
        else: body += b[t0:e]
    if rew_tok != 1: sys.exit("找不到唯一的音素嵌入查表節點 (找到 %d 個)" % rew_tok)
    body += inits
    out = bytearray()
    for f, w, t0, s, e in top: out += (ld(7, bytes(body)) if f == 7 else b[t0:e])
    out += meta_entry("s2h_symbols_version", version) + meta_entry("s2h_symbols_summary", summary)
    return bytes(out), rew_f0, rew_tok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--acoustic"); ap.add_argument("--linguistic")
    ap.add_argument("--phonemes"); ap.add_argument("--outdir", default="out"); ap.add_argument("--info")
    a = ap.parse_args()
    if a.info:
        m = read_meta(open(a.info, "rb").read())
        print(m if m else "此檔案沒有 s2h_symbols 記錄 (是原始檔或舊版)"); return
    cfg = parse_config(a.config)
    vocab = [l.rstrip("\r\n") for l in open(a.phonemes, encoding="utf-8")]
    idx = {t: i for i, t in enumerate(vocab)}; n = len(vocab)
    # 檢查設定
    for t in cfg["unvoiced"] + list(cfg["duration"]):
        if t not in idx: sys.exit("phonemes.txt 沒有音素 %s" % t)
    seen = set()
    for s in cfg["slots"]:
        if s["base"] not in idx: sys.exit("slot %s 的 base %s 不存在" % (s["name"], s["base"]))
        if s["id"] in seen or s["id"] < 0: sys.exit("slot 編號重複或不合法: %s" % s["id"])
        if s["name"] in idx: sys.exit("slot 名稱 %s 與既有音素重複" % s["name"])
        seen.add(s["id"])
    # 時長 (依原始音素名稱查編號, 再加上 slot)
    dur_by_id = {idx[t]: v for t, v in cfg["duration"].items()}
    for s in cfg["slots"]: dur_by_id[s["id"]] = s["frames"]
    uv_ids = {idx[t] for t in cfg["unvoiced"]}
    remap = {}
    for s in cfg["slots"]:
        remap[s["id"]] = idx[s["base"]]
        (uv_ids.add if s["f0"] == "unvoiced" else uv_ids.discard)(s["id"])
    new_vocab = list(vocab)
    for s in sorted(cfg["slots"], key=lambda x: x["id"]):
        if s["id"] < len(vocab): new_vocab[s["id"]] = s["name"]
        elif s["id"] == len(new_vocab): new_vocab.append(s["name"])          # 新增編號: 必須接續在詞表最後
        else: sys.exit("新增的編號必須連續: 下一個可用編號是 %d, 但 slot %s 要 %d" % (len(new_vocab), s["name"], s["id"]))
    n_total = len(new_vocab)
    summary = "unvoiced=%d slots=%s" % (len(uv_ids), ",".join("%s(%d>%s)" % (s["name"], s["id"], s["base"]) for s in cfg["slots"]))
    os.makedirs(os.path.join(a.outdir, "dsdur"), exist_ok=True)
    out_ac, rf, rt = patch_acoustic(open(a.acoustic, "rb").read(), n_total, uv_ids, remap, cfg["version"], summary)
    out_li = patch_linguistic(open(a.linguistic, "rb").read(), dur_by_id, cfg["version"], summary, n_total)
    open(os.path.join(a.outdir, "acoustic.onnx"), "wb").write(out_ac)
    open(os.path.join(a.outdir, "dsdur", "linguistic.onnx"), "wb").write(out_li)
    for p in (os.path.join(a.outdir, "phonemes.txt"), os.path.join(a.outdir, "dsdur", "phonemes.txt")):
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(new_vocab) + "\n")
    rep = ["版本 %s" % cfg["version"], "無聲旗標編號 %d 個: %s" % (len(uv_ids), " ".join(new_vocab[i] for i in sorted(uv_ids))),
           "別名符號:"] + ["  %-5s 編號 %2d  原名 %-12s -> 嵌入 %-3s  F0 %-8s %g 幀" % (s["name"], s["id"], vocab[s["id"]] if s["id"] < len(vocab) else "(新增)", s["base"], s["f0"], s["frames"]) for s in cfg["slots"]] + \
          ["全域時長修改:"] + ["  %-4s %g 幀" % (t, v) for t, v in cfg["duration"].items()] + ["acoustic 改接 f0 的節點 %d 個, 改接音素嵌入節點 %d 個" % (rf, rt)]
    open(os.path.join(a.outdir, "report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep)); print("完成 ->", a.outdir)

if __name__ == "__main__":
    main()
