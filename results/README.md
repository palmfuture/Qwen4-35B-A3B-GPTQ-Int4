# Test results

All on one box: 4x RTX 3060 12 GB (PCIe, P2P enabled with a patched `libcuda`), `vllm/vllm-openai:v0.34.0`,
2026-12-04. "RTN" is a data-free round-to-nearest INT4 build of the same experts (same tensor sizes), used for
the early measurements and as a quality comparison. Raw files are in [raw/](raw/).

## 1. Speed

Thinking off, 400 output tokens, `bench/speed.py` (n different prompts at once), two runs each.

| Build and settings | 1 request | 4 at once (total) | 8 at once (total) |
|---|---|---|---|
| RTN, no MTP | 85 | 252 | 396 |
| RTN, MTP=3 | 130 | 185 | 316 |
| RTN, MTP=1 | 119-126 | 303-305 | 443-469 |
| RTN, MTP=1, `AR=pcie` (decode only) | 132-137 | 291-324 | 492-494 |
| **GPTQ (this model), MTP=1, `AR=pcie`** | **131-137** | **305-323** | **496-504** |

- MTP=1 accepted 75% of drafts. MTP=3 accepted ~1.2 of 3 tokens a step and lost at 4 and 8 requests.
- Prefill: about 2,100 tok/s over a whole 490K-token prompt; about 4,800 tok/s at 36K (chunk 2048).
- Why one request is not much faster than a 27B dense model on the same cards: a decode step here takes about
  11.6 ms (no MTP), but about 1.9B of the "3B active" parameters are BF16 (attention, Gated DeltaNet,
  hyper-connections, which vLLM keeps whole on every card, `lm_head`), so each card still reads about 2 GB a step.

## 2. KV cache pool

`GPU KV cache size` from vLLM's log (RTN build; the GPTQ build gives the same within 0.4%).

| Settings | KV pool (tokens) |
|---|---|
| BF16 KV, util 0.92, max-model-len 65K | 166,237 |
| + FP8 KV | 291,167 |
| + util 0.97, chunk 1024, vision off | 356,703 |
| + `--disable-extensible-kv-cache` (util 0.96) | 662,849 |
| 262K context, vision on, util 0.93, chunk 512 | 651,165 |
| 500K context, vision on, util 0.94, chunk 1024, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, MTP=0 | 739,872 |
| the same with MTP=1 (**start.sh default**) | 570,824 (GPTQ: 572,938) |

- Per card a token costs about 21 KB in BF16 at TP4: Qwen4 has 2 KV heads, which cannot be split over 4 cards.
- vLLM 0.34's extensible KV cache keeps 1.55 GiB a card back for activations; turned off, the pool nearly doubles.
- Without the smaller indexer buffer, util 0.96 ran out of memory on a 250K prompt, and MTP=1 at util 0.93 ran out
  of memory in its verify step.
- Tried without effect: prefix caching off (+3%), a longer block for the indexer's compressed-key cache (+1%).
- Not done: an int4 KV cache. vLLM 0.34 has `int4_per_token_head`, but only for its generic Triton attention;
  Qwen4's sparse-attention kernels take BF16 or FP8. Qwen4's own NVFP4 KV cache does work here with a patch:
  section 7.

## 3. Long context

`bench/needle.py`: three codes planted at 10/50/90% depth, greedy, thinking off.

| Build | Prompt tokens | Recall | Time | Notes |
|---|---|---|---|---|
| GPTQ, start.sh defaults | 490,090 | 3/3 | 233 s | 8-request batches running alongside; peak 11,647 MiB a card ([raw](raw/needle490k_gptq.json)) |
| RTN, MTP=1, 500K | 490,926 | 3/3 | 237 s | the same load; peak 11,639 MiB ([raw](raw/needle490k_mtp1.json)) |
| RTN, MTP=0, 262K, util 0.93, chunk 512 | 250,279 | 3/3 | 107 s | alone ([raw](raw/needle250k.json)) |
| RTN, the same server | 200,183 and 199,890 | 3/3 each | 148 s, 95 s | two at once, plus 8 short requests |

## 4. Quality against BF16

`bench/evalcmp.py`: 43 held-out samples (39,870 positions; 13,887 Thai: Thai instructions and Thai Wikipedia;
the rest agent and tool sessions, C4, code, math, reasoning, Tulu), sent as token ids. Reference: the BF16 model,
vLLM 0.34.0 on a DGX Spark (TP1). Builds: these cards, TP4 + expert parallel, `--max-num-batched-tokens 256`.
Per-source numbers: [raw/quality-vs-bf16.txt](raw/quality-vs-bf16.txt).

| Build | All: NLL change | All: top-1 agreement | Thai: NLL change | Thai: mean abs. log-prob diff | Thai: top-1 agreement |
|---|---|---|---|---|---|
| **GPTQ, BF16 n-gram table (the published model)** | -0.006 | 88.7% | **+0.007** | **0.312** | **87.2%** |
| GPTQ, FP8 n-gram table | -0.001 | 88.9% | +0.011 | 0.317 | 87.4% |
| RTN, BF16 n-gram table | -0.008 | 87.3% | +0.038 | 0.371 | 84.9% |
| RTN, FP8 n-gram table | -0.015 | 87.3% | +0.041 | 0.372 | 84.9% |

- Part of every difference is the platform (other GPU, TP1 against TP4); compare the rows with each other.
- The FP8 n-gram table (Qwen's own FP8 encoding, as in Qwen/Qwen4-35B-A3B-FP8) is within the noise of BF16;
  GPTQ against RTN is not, for Thai.

## 5. The TP4 fault in vLLM 0.34's 4-bit MoE

Per-token log-prob difference against a TP1 run of the same weights on another machine (first 4 layers of the real
model, so absolute NLL is high; only the differences matter):

| Setup on the 3060s | Mean abs. log-prob difference |
|---|---|
| BF16, TP1 | 0.018 |
| BF16, TP4 (with or without P2P) | 0.010 |
| INT4, TP1 | 0.021 |
| **INT4, TP4** | **0.099** |
| INT4, TP4 + `--enable-expert-parallel` | 0.014 |

With the full model at plain TP4, English and code answers looked normal and Thai fell apart (Thai NLL 2.41
against 1.38 for the same weights at TP1). At TP4 each card holds 128 of an expert's 512 rows, a single
128-wide group. Expert parallel avoids the slicing and is what `start.sh` uses.

## 6. Functional checks

Thai, English, code, tool calls (Thai prompt, `get_weather` with the city in Thai), thinking on and off, two
synthetic pictures (shapes and colours, counting bars): all passed on the GPTQ build.

## 7. NVFP4 KV cache (`KV=nvfp4`)

Qwen4 is trained (quantization-aware) for an NVFP4 KV cache: per head and token 128 bytes of E2M1 pairs plus 16
E4M3 scales, 144 bytes against 256 for FP8. vLLM serves it in its Qwen4 image (`vllm/vllm-openai:qwen4-x86_64-cu132`,
vLLM f247de72) on sm_89 and newer only; `patches/vllm-qwen4-nvfp4-sm86.patch` adds an sm_86 path (see the main
README). Same box, 2026-12-04, start.sh flags (500K context, 8 sequences, MTP=1, vision on, util 0.94, chunk 1024).

| KV cache, image | P2P / all-reduce | KV pool | 1 / 4 / 8 requests, tok/s | MTP accepted | 490K needle |
|---|---|---|---|---|---|
| FP8, v0.34.0 (start.sh default) | P2P, `AR=pcie` | 572,938 | 131-137 / 305-323 / 496-504 | 75% | 3/3, 233 s |
| FP8, Qwen4 image | no P2P | 587,002 | 118 / 283 / 461-468 | 75% | 3/3, 230 s |
| NVFP4, Qwen4 image | no P2P | 916,494-944,329 | 119 / 291 / 458 | 75% | 3/3, 246 s |
| **NVFP4, Qwen4 image** | **P2P, `AR=pcie`** | **906,185** | **126-134 / 283-307 / 490-492** | 75% | **3/3, 236 s** |

- Pool with chunk 256: FP8 606,918, NVFP4 959,793. With a 524,288-token context: 908,972.
- Kernel time at the per-card shape (4 query heads, 1 KV head, 2,051 selected tokens a row; one RTX 3060):
  1,024-row prefill chunk 4.65 ms (BF16 cache 4.28, FP8 2.34); 16 decode rows 114 us (FP8 92); 8 rows 57 us (FP8 47).
  A first version that interleaved the nibbles in fp32 took 98.6 ms per prefill chunk; the 490K needle took 690 s.
- Unit test: cache bytes identical to a PyTorch reference; attention within 0.4-0.6% of FP32 and of the stock kernel
  on a BF16 cache of the same decoded values. [raw/nvfp4/](raw/nvfp4/)
- Quality, `bench/evalcmp.py` (section 4), NVFP4 against FP8 KV on the same weights and image: NLL +0.006 (Thai
  +0.006), top-1 agreement 91.2%; against the BF16 reference, top-1 88.5% (FP8 KV: 88.7%). A Thai script-mixing
  test (768 short stories per sampling setting, thinking off) found no significant difference between the two KV
  types. These checks ran on our production copy, which has the same quantized weights but an lm_head tuned for
  Thai that is not published; both KV types used the same weights.
