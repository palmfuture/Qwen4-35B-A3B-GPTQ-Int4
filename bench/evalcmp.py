#!/usr/bin/env python3
"""evalcmp.py save <base> <model> <out.json> | compare <ref.json> <other.json> [...]

Per-token prompt log-probs on a held-out subset of eval3 (thai_qa, thai_wiki, agent, c4, code, math, tools,
think, tulu; samples cut at 1,500 tokens), sent as token ids so every server scores the same input. Saved per
position: log-prob of the real next token, the top-1 token and its log-prob. compare: per source and overall,
NLL, mean |log-prob difference| against the reference, and top-1 agreement with it.
"""
import json, os, sys, urllib.request
PLAN = {"thai_qa": 10, "thai_wiki": 8, "agent": 5, "c4": 5, "code": 4, "math": 3, "tools": 3, "think": 2, "tulu": 3}
CUT = 1500


def samples():
    d = json.load(open(os.environ.get("EVAL3", "eval3.json")))["samples"]
    taken, out = {}, []
    for s in d:
        if taken.get(s["source"], 0) < PLAN.get(s["source"], 0):
            taken[s["source"]] = taken.get(s["source"], 0) + 1
            out.append((s["source"], s["input_ids"][:CUT]))
    return out


def save(base, model, path):
    res = []
    for src, ids in samples():
        b = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1}
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/completions", json.dumps(b).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=900))
        rows = []
        for pos, d in enumerate(r["choices"][0]["prompt_logprobs"][1:], start=1):
            actual = str(ids[pos])
            top = min(d.items(), key=lambda kv: kv[1].get("rank", 99))
            rows.append([d[actual]["logprob"], int(top[0]), top[1]["logprob"]])
        res.append({"source": src, "rows": rows})
    json.dump(res, open(path, "w"))
    print(f"saved {path}: {len(res)} samples, {sum(len(x['rows']) for x in res)} positions")


def compare(ref_path, others):
    ref = json.load(open(ref_path))
    for p in others:
        o = json.load(open(p))
        agg = {}
        for a, b in zip(ref, o):
            s = agg.setdefault(a["source"], [0, 0.0, 0.0, 0.0, 0])
            for x, y in zip(a["rows"], b["rows"]):
                s[0] += 1; s[1] += -x[0]; s[2] += -y[0]; s[3] += abs(x[0] - y[0]); s[4] += x[1] == y[1]
        tot = [sum(v[i] for v in agg.values()) for i in range(5)]
        thai = [sum(agg[k][i] for k in ("thai_qa", "thai_wiki")) for i in range(5)]
        fmt = lambda v: f"NLL ref {v[1]/v[0]:.4f} this {v[2]/v[0]:.4f} (+{(v[2]-v[1])/v[0]:.4f}), |d| {v[3]/v[0]:.4f}, top-1 {100*v[4]/v[0]:.2f}%"
        print(f"== {p.split('/')[-1]}\n  all   ({tot[0]} pos): {fmt(tot)}\n  thai  ({thai[0]} pos): {fmt(thai)}")
        for k, v in sorted(agg.items()):
            print(f"    {k:10s} {fmt(v)}")


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save(*sys.argv[2:5])
    else:
        compare(sys.argv[2], sys.argv[3:])
