#!/usr/bin/env python3
"""Needle-in-a-haystack recall at a target prompt length (3 needles at 10% / 50% / 90% depth).

From https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090 (bench/needle.py, MIT), changed only to turn thinking
off with chat_template_kwargs (vLLM 0.34.0 refuses reasoning_effort "none").

usage: needle.py ROOT_URL MODEL TARGET_TOKENS OUT.json [SEED]      ROOT_URL has no /v1, e.g. http://127.0.0.1:8017
Haystack = varied synthetic inventory records (seeded), sized with the server's /tokenize.
Greedy, thinking off, 64 tokens out. Reports prompt tokens, wall time, and how many codes came back.
Two requests at once with different SEEDs = no prefix-cache sharing.
Note: the place / item word lists were made generic after the published runs, so a rerun gives
slightly different token counts than results/needle*.json; the method is the same.
"""
import json
import random
import sys
import time
import urllib.request

ROOT, MODEL, TARGET, OUT = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), sys.argv[4]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1204  # distinct seeds = no prefix-cache sharing
NEEDLES = [("ALPHA", "cobalt-heron-4417"), ("BRAVO", "amber-falcon-9052"), ("CHARLIE", "violet-otter-3368")]
QUESTION = ("\n\nQuestion: The records above contain exactly three vault codes (ALPHA, BRAVO, CHARLIE). "
            "What are they? Answer with the three codes only, in the form NAME: code.")


def post(path, body, timeout=1800):
    req = urllib.request.Request(ROOT + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ntok(text):
    return post("/tokenize", {"model": MODEL, "prompt": text})["count"]


def sentences(n, seed=None):
    seed = SEED if seed is None else seed
    rnd = random.Random(seed)
    cities = ["Northgate", "Riverside", "Lakeview", "Hillcrest", "Eastport", "Westfield", "Southbank", "Midtown"]
    items = ["crates of bolts", "boxes of cables", "pallets of paper", "cases of tape", "bins of washers"]
    verbs = ["logged", "shipped", "received", "returned", "counted", "audited"]
    return [f"Record {rnd.randint(10000, 99999)}: the {rnd.choice(cities)} warehouse {rnd.choice(verbs)} "
            f"{rnd.randint(2, 480)} {rnd.choice(items)} on day {rnd.randint(1, 365)}, shelf "
            f"{rnd.choice('ABCDEFGH')}{rnd.randint(1, 60)}, checked by clerk #{rnd.randint(100, 999)}."
            for _ in range(n)]


def build(n_sent):
    s = sentences(n_sent)
    for (name, code), frac in zip(NEEDLES, (0.1, 0.5, 0.9)):
        s.insert(int(len(s) * frac), f"IMPORTANT: VAULT CODE {name} is {code}.")
    return " ".join(s) + QUESTION


def main():
    per = ntok(" ".join(sentences(400))) / 400
    n = int((TARGET - 120) / per)
    text = build(n)
    got = ntok(text)
    if abs(got - TARGET) / TARGET > 0.03:
        n = int(n * TARGET / got)
        text = build(n)
        got = ntok(text)
    t0 = time.time()
    r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": text}],
                                      "max_tokens": 64, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
    wall = time.time() - t0
    ans = r["choices"][0]["message"].get("content") or ""
    hits = [code for _, code in NEEDLES if code in ans]
    out = {"target_tokens": TARGET, "prompt_tokens": r["usage"]["prompt_tokens"], "tokenize_count": got,
           "wall_s": round(wall, 2), "recall": f"{len(hits)}/3", "answer": ans.strip()[:300]}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
