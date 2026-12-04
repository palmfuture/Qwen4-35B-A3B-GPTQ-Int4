"""Unit test of the sm_86 NVFP4 patch (patches/vllm-qwen4-nvfp4-sm86.patch), one GPU, inside vLLM's Qwen4 image:

    patches/apply_nvfp4_patch.sh
    P=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia; B=$PWD/patches/build/nvfp4
    docker run --rm --gpus '"device=0"' -e NVIDIA_DISABLE_REQUIRE=1 --entrypoint python3 \
      -v $B/qsa.py:$P/qsa.py:ro -v $B/ops/qsa.py:$P/ops/qsa.py:ro -v $B/ops/qsa_nvfp4.py:$P/ops/qsa_nvfp4.py:ro \
      -v $PWD/bench:/w:ro vllm/vllm-openai:qwen4-x86_64-cu132 /w/nvfp4_unit_test.py


1. store: random K rows through qsa_store_nvfp4_cache (integer E4M3 scale path below sm_89) against a reference
   QAT NVFP4 quantizer written with torch's float8_e4m3fn (the logic of _store_qat_row).
2. attention: qsa_sparse_paged_attention(nvfp4=True) on physical-row indices against softmax(q k^T / 16) v of the
   decoded rows, times sigmoid(gate), in fp32.
"""
import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

torch.manual_seed(0)
dev = "cuda"
print("device", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
D, PAGE, BLOCKS, KVH, QH = 256, 64, 32, 1, 8
ROW = D // 2 + D // 16
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def ref_quant(x):  # x [n, D] fp32 -> bytes [n, ROW]
    g = x.reshape(-1, D // 16, 16)
    amax = g.abs().amax(-1)
    scale = (amax / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    s = scale.float()[..., None]
    a = g.abs()
    code = ((a > 0.25 * s).int() + (a >= 0.75 * s).int() + (a > 1.25 * s).int() + (a >= 1.75 * s).int()
            + (a > 2.5 * s).int() + (a >= 3.5 * s).int() + (a > 5.0 * s).int())
    sign = (g < 0).int() | ((g == 0) & (torch.signbit(g))).int()
    nib = (code | (sign << 3)).reshape(-1, D // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).to(torch.uint8)
    return torch.cat([packed, scale.view(torch.uint8)], -1)


def decode(rows):  # [n, ROW] uint8 -> fp32 [n, D]
    p = rows[:, : D // 2].long()
    lo, hi = p & 15, p >> 4
    def v(n):
        x = E2M1[(n & 7).cpu()].to(rows.device)
        return torch.where((n & 8) != 0, -x, x)
    vals = torch.stack([v(lo), v(hi)], -1).reshape(-1, D)
    sc = rows[:, D // 2:].contiguous().view(torch.float8_e4m3fn).float()
    return (vals.reshape(-1, D // 16, 16) * sc[..., None]).reshape(-1, D)


# --- 1. store
n = BLOCKS * PAGE
k = (torch.randn(n, KVH, D, device=dev) * torch.logspace(-3, 1, n, device=dev)[:, None, None]).to(torch.bfloat16)
v = torch.randn(n, KVH, D, device=dev).to(torch.bfloat16)
kc = torch.zeros(BLOCKS, PAGE, KVH, ROW, dtype=torch.uint8, device=dev)
vc = torch.zeros_like(kc)
slots = torch.randperm(n, device=dev).to(torch.int64)
qsa_store_nvfp4_cache(kc, slots, k)
qsa_store_nvfp4_cache(vc, slots, v)
got = kc.reshape(n, KVH, ROW)[slots][:, 0]
want = ref_quant(k[:, 0].float().cpu()).to(dev)
mism = (got != want).sum().item()
print(f"store: {mism} mismatched bytes of {got.numel()} (scales {(got[:, D//2:] != want[:, D//2:]).sum().item()})")

# --- 2. attention over physical rows
rows_q, width = 6, 200
q = torch.randn(rows_q, QH, D, device=dev).to(torch.bfloat16)
gate = torch.randn(rows_q, QH * D, device=dev).to(torch.bfloat16)
phys = torch.stack([torch.randperm(n, device=dev)[:width] for _ in range(rows_q)]).to(torch.int32)
counts = torch.tensor([200, 1, 37, 128, 64, 199], dtype=torch.int32, device=dev)
for r in range(rows_q):
    phys[r, counts[r]:] = -1  # the kernel expects -1 after each row's count
table = torch.zeros(1, 1, dtype=torch.int32, device=dev)
t2r = torch.zeros(rows_q, dtype=torch.int32, device=dev)
out = torch.empty_like(q)
qsa_sparse_paged_attention(q, kc, vc, phys, table, t2r, False, out, output_gate=gate, valid_counts=counts, nvfp4=True)
kd = decode(kc.reshape(n, ROW)).reshape(n, D)
vd = decode(vc.reshape(n, ROW)).reshape(n, D)
worst = 0.0
for r in range(rows_q):
    idx = phys[r, : counts[r]].long()
    s = (q[r].float() @ kd[idx].T) / 16.0
    o = torch.softmax(s, -1) @ vd[idx]
    o = o * torch.sigmoid(gate[r].float().view(QH, D))
    err = (out[r].float() - o).abs().max().item() / (o.abs().max().item() + 1e-6)
    worst = max(worst, err)
print(f"attention (physical rows): worst relative max error {worst:.2e} over {rows_q} rows")

# --- 3. block-ID path at the model's per-card shape (4 query heads, 1 KV head, compress 4, 512 blocks), in the
# model's cache layout (one row holds K then V), against the stock kernel on a BF16 cache of the decoded values
# (E2M1 x E4M3 is exact in BF16) and against fp32.
QH3, CR, BT, PG, NB = 4, 4, 512, 64, 512
kv = torch.zeros(NB, PG, 1, 2 * ROW, dtype=torch.uint8, device=dev)
kq, vq = kv.split(ROW, dim=-1)
lens = [9000, 2051, 37, 5]
table = torch.full((len(lens), NB), -1, dtype=torch.int32, device=dev)
perm = torch.randperm(NB, device=dev).to(torch.int32)
used = 0
for i, L in enumerate(lens):
    pages = -(-L // PG)
    table[i, :pages] = perm[used:used + pages]
    used += pages
    slots = (table[i, torch.arange(L, device=dev) // PG].long() * PG + torch.arange(L, device=dev) % PG)
    kk = (torch.randn(L, 1, D, device=dev) * 2).to(torch.bfloat16)
    vv = torch.randn(L, 1, D, device=dev).to(torch.bfloat16)
    qsa_store_nvfp4_cache(kq, slots, kk)
    qsa_store_nvfp4_cache(vq, slots, vv)
kd3 = decode(kq.reshape(-1, ROW)).reshape(NB, PG, 1, D)
vd3 = decode(vq.reshape(-1, ROW)).reshape(NB, PG, 1, D)
kb, vb = kd3.to(torch.bfloat16), vd3.to(torch.bfloat16)
assert torch.equal(kb.float(), kd3) and torch.equal(vb.float(), vd3)
rows = []  # (request, position): decode rows at the end, prefill rows inside
for i, L in enumerate(lens):
    rows += [(i, L - 1), (i, max(L // 2, 0)), (i, min(3, L - 1))]
t2r = torch.tensor([r for r, _ in rows], dtype=torch.int32, device=dev)
pos = torch.tensor([p for _, p in rows], dtype=torch.int64, device=dev)
ids = torch.full((len(rows), BT), -1, dtype=torch.int32, device=dev)
for j, (_, p) in enumerate(rows):
    visible = (p + 1) // CR
    pick = torch.randperm(visible, device=dev)[:BT].sort().values if visible else torch.empty(0, device=dev)
    ids[j, : pick.numel()] = pick.to(torch.int32)
q3 = torch.randn(len(rows), QH3, D, device=dev).to(torch.bfloat16)
g3 = torch.randn(len(rows), QH3 * D, device=dev).to(torch.bfloat16)
worst_vs_bf16 = worst_vs_ref = 0.0
for prefill_cfg in (False, True):
    o_fp4 = torch.empty_like(q3)
    o_bf = torch.empty_like(q3)
    qsa_sparse_paged_attention(q3, kq, vq, ids, table, t2r, prefill_cfg, o_fp4, output_gate=g3,
                               positions=pos, compress_ratio=CR, nvfp4=True)
    qsa_sparse_paged_attention(q3, kb, vb, ids, table, t2r, prefill_cfg, o_bf, output_gate=g3,
                               positions=pos, compress_ratio=CR)
    for j, (r, p) in enumerate(rows):
        visible = (p + 1) // CR
        blocks = ids[j][ids[j] >= 0].long()
        toks = (blocks[:, None] * CR + torch.arange(CR, device=dev)).reshape(-1)
        toks = torch.cat([toks, torch.arange(visible * CR, p + 1, device=dev)])
        phys_rows = table[r, toks // PG].long() * PG + toks % PG
        kk = kd3.reshape(-1, D)[phys_rows]
        vv = vd3.reshape(-1, D)[phys_rows]
        o = torch.softmax(q3[j].float() @ kk.T / 16.0, -1) @ vv
        o = o * torch.sigmoid(g3[j].float().view(QH3, D))
        den = o.abs().max().item() + 1e-6
        worst_vs_ref = max(worst_vs_ref, (o_fp4[j].float() - o).abs().max().item() / den)
        worst_vs_bf16 = max(worst_vs_bf16, (o_fp4[j].float() - o_bf[j].float()).abs().max().item() / den)
print(f"attention (block IDs, {len(rows)} rows x 2 configs): vs fp32 {worst_vs_ref:.2e}, vs stock BF16-cache kernel {worst_vs_bf16:.2e}")
print("PASS" if mism == 0 and worst < 2e-2 and worst_vs_ref < 2e-2 and worst_vs_bf16 < 2e-2 else "FAIL")
