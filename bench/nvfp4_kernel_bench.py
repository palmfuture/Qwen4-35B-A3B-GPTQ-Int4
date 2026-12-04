"""nvfp4_kernel_bench.py [context]: run like bench/nvfp4_unit_test.py (same mounts).

Time the QSA split-K attention kernel on one card at the model's per-card shape (4 query heads, 1 KV head,
compress 4, 512 blocks + tail = 2,051 tokens a row) for BF16, FP8 (raw e4m3 bytes, sm_86 path) and NVFP4 caches.
Rows: 1,024 (a prefill chunk, prefill config) and 8 / 16 (decode, decode config)."""
import sys
import torch
import triton
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache

torch.manual_seed(0)
dev = "cuda"
D, QH, CR, BT, PG = 256, 4, 4, 512, 64
ROW = D // 2 + D // 16
L = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000  # context length of the one request
NB = -(-L // PG)
table = torch.arange(NB, dtype=torch.int32, device=dev)[None]
k = (torch.randn(NB * PG, 1, D, device=dev) * 2).to(torch.bfloat16)
v = torch.randn(NB * PG, 1, D, device=dev).to(torch.bfloat16)
slots = torch.arange(NB * PG, device=dev)
kv4 = torch.zeros(NB, PG, 1, 2 * ROW, dtype=torch.uint8, device=dev)
k4, v4 = kv4.split(ROW, dim=-1)
qsa_store_nvfp4_cache(k4, slots, k)
qsa_store_nvfp4_cache(v4, slots, v)
kv8 = torch.cat([k, v], -1).to(torch.float8_e4m3fn).view(torch.uint8).reshape(NB, PG, 1, 2 * D)
k8, v8 = kv8.split(D, dim=-1)
kvb = torch.cat([k, v], -1).reshape(NB, PG, 1, 2 * D)
kb, vb = kvb.split(D, dim=-1)


def run(rows, prefill):
    pos = torch.arange(L - rows, L, dtype=torch.int64, device=dev)
    ids = torch.stack([torch.randperm((p.item() + 1) // CR, device=dev)[:BT].sort().values for p in pos[:1]]).to(torch.int32)
    ids = ids.expand(rows, BT).contiguous()
    t2r = torch.zeros(rows, dtype=torch.int32, device=dev)
    q = torch.randn(rows, QH, D, device=dev).to(torch.bfloat16)
    g = torch.randn(rows, QH * D, device=dev).to(torch.bfloat16)
    out = torch.empty_like(q)
    res = {}
    for name, kc, vc, kw in (
        ("bf16", kb, vb, {}),
        ("fp8", k8, v8, {"k_scale": 1.0, "v_scale": 1.0}),
        ("nvfp4", k4, v4, {"nvfp4": True}),
    ):
        qq = q.to(torch.float8_e4m3fn) if name == "fp8" else q
        f = lambda: qsa_sparse_paged_attention(qq, kc, vc, ids, table, t2r, prefill, out, output_gate=g,
                                               positions=pos, compress_ratio=CR, **kw)
        res[name] = triton.testing.do_bench(f, warmup=20, rep=200)
    print(f"rows {rows:5d} ({'prefill' if prefill else 'decode'} config): " +
          "  ".join(f"{n} {t * 1000:8.1f} us" for n, t in res.items()))


print(torch.cuda.get_device_name(), "context", L)
run(1024, True)
run(16, False)
run(8, False)
