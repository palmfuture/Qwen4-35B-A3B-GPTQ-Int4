#!/usr/bin/env python3
"""speed.py <base> <n requests at once> [max_tokens] [temperature]  (model name: env MODEL, default Qwen4-35B-A3B): n different chat requests together; total and
per-request tokens a second as the client sees them (thinking tokens count)."""
import json, os, sys, threading, time, urllib.request
base, n = sys.argv[1], int(sys.argv[2]); mt = int(sys.argv[3]) if len(sys.argv) > 3 else 300; temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
P = ["Explain how a refrigerator works.", "Write a short story about a lighthouse keeper.", "อธิบายว่าฝนเกิดขึ้นได้อย่างไร", "Write a Python function that merges two sorted lists, with comments.",
     "Describe the causes of the French Revolution.", "เขียนเรียงความสั้น ๆ เรื่องประโยชน์ของการอ่านหนังสือ", "What are the main differences between TCP and UDP?", "Give me a recipe for vegetable soup with steps.",
     "Summarize the plot of Romeo and Juliet.", "Explain binary search and write it in C.", "แนะนำสถานที่ท่องเที่ยวในเชียงใหม่ 5 แห่ง", "How do vaccines train the immune system?",
     "Write a limerick about a cat and explain it.", "Explain what a hash table is.", "Describe how airplanes stay in the air.", "เล่าประวัติย่อของกรุงศรีอยุธยา"]
out = [None] * n
def one(i):
    body = {"model": os.environ.get("MODEL", "Qwen4-35B-A3B"), "messages": [{"role": "user", "content": P[i % len(P)] + (" " * (i // len(P)))}], "max_tokens": mt, "temperature": temp, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    out[i] = (r["usage"]["completion_tokens"], time.time() - t0)
t0 = time.time(); th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
[t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
tok = sum(o[0] for o in out)
print(f"{n} at once: {tok} tokens in {wall:.2f} s = {tok / wall:.1f} tok/s total, {tok / wall / n:.1f} each")
