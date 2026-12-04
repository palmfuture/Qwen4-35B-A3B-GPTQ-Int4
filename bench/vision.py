#!/usr/bin/env python3
"""vision.py <base> [n at once] [png|jpeg|webp]: two generated pictures sent as OpenAI image_url parts, greedy
(PNGs written here in pure Python; jpeg and webp through ffmpeg).
Picture A: a red disc left and a blue square right on white. Picture B: three green bars on black.
Checks that the answers name the shapes and colours; with n > 1 the same questions go at once and must agree."""
import base64, json, os, struct, subprocess, sys, threading, time, urllib.request, zlib
base = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1; fmt = sys.argv[3] if len(sys.argv) > 3 else "png"
def conv(data):
    if fmt == "png": return data
    args = {"jpeg": ["-f", "mjpeg", "-q:v", "3"], "webp": ["-f", "webp", "-quality", "90"]}[fmt]
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "png_pipe", "-i", "-", "-frames:v", "1", *args, "-"], input=data, stdout=subprocess.PIPE, check=True).stdout
def png(w, h, f):
    raw = b"".join(b"\0" + bytes(c for x in range(w) for c in f(x, y)) for y in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b"")
def a(x, y):
    if (x - 130) ** 2 + (y - 192) ** 2 < 90 ** 2: return (220, 20, 20)
    if 300 <= x < 460 and 112 <= y < 272: return (20, 40, 220)
    return (255, 255, 255)
def b(x, y):
    return (20, 200, 40) if (x // 64) in (1, 3, 5) and 60 <= y < 320 else (0, 0, 0)
pics = {"A": (conv(png(512, 384, a)), "Describe the shapes in this picture and their colours in one sentence.", ["red", "blue"]),
        "B": (conv(png(448, 384, b)), "How many green bars are in this picture? Answer with a number and one short sentence.", ["3", "three"])}
def ask(k):
    img, q, _ = pics[k]
    body = {"model": os.environ.get("MODEL", "Qwen4-35B-A3B"), "max_tokens": 300, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64," + base64.b64encode(img).decode()}}, {"type": "text", "text": q}]}]}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180))
        return r["choices"][0]["message"].get("content") or "", r["usage"]["prompt_tokens"], time.time() - t
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}", 0, time.time() - t
    except Exception as e:
        return f"{type(e).__name__}: {e}", 0, time.time() - t
ok = True
solo = {}
for k in pics:
    text, pt, dt = ask(k); solo[k] = text
    hit = any(w in text.lower() for w in pics[k][2]) if k == "B" else all(w in text.lower() for w in pics[k][2])
    ok &= hit
    print(f"picture {k}: {'OK ' if hit else 'BAD'} {pt} prompt tokens, {dt:.1f} s: {text[:200]!r}")
if n > 1:
    keys = [list(pics)[i % 2] for i in range(n)]; out = [None] * n
    th = [threading.Thread(target=lambda i=i: out.__setitem__(i, ask(keys[i])[0])) for i in range(n)]
    [t.start() for t in th]; [t.join() for t in th]
    same = sum(out[i] == solo[keys[i]] for i in range(n)); ok &= same == n
    print(f"{n} at once: {same} of {n} equal the one-at-a-time answers")
    for i in range(n):
        if out[i] != solo[keys[i]]: print(f"   differs ({keys[i]}): {out[i][:160]!r}")
print(f"vision ({fmt}):", "PASS" if ok else "FAIL")
