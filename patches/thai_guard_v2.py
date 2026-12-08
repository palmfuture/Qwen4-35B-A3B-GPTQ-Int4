"""thai_guard_v2.py: upgraded vLLM V1 (model runner V2) logits processor for Qwen4 Thai generation quality.

Fixes and extensions over thai_guard.py:
  1. Parses ONLY the last user turn (<|im_start|>user\n ... <|im_end|>), avoiding false-positive Latin detection from
     Qwen4's English system prompt ("Reasoning effort is set to off." / tool schemas).
  2. Tool-call safe: tracks <tool_call> (248058) .. </tool_call> (248059) and disables penalties inside tool calls.
  3. Three coordinated rules (all vectorized GPU tensor ops):
     - Rule 1 (THAI_GUARD_GLUED=12): after a token ending with a Thai letter, penalize tokens starting with ASCII
       letter (stops "นำbery", "ภาพregs").
     - Rule 2 (THAI_GUARD_SPACED=4.5, THAI_GUARD_SPACED_CAP=1.5, THAI_GUARD_PUNCT_SWITCH=8.0,
       THAI_GUARD_FOREIGN_SCRIPT=8.0, THAI_GUARD_FIRST=4.0): active in answer phase (after </think>) for pure-Thai
       user turns (Thai present, 0 Latin tokens in user turn, no translation/code/JSON/foreign-script keywords).
       Uses a rolling Thai-or-bridge context so both single-token ("\twhile", "—even", " healed") and split-token
       ("—" + "even", "\t" + "while") switches are caught, plus non-ASCII Latin ("xanh"), stray CJK/Cyrillic, and
       all-English openings right after </think>.
     - Rule 3 (THAI_GUARD_THIRD_LANG=10.0, THAI_GUARD_PUNCT_SWITCH=8.0): active in Thai-majority technical answers
       (e.g. "อธิบาย OAuth 2.0"), blocking 3rd-language leak words (enquanto, mientras, sambil, masih, sedikit,
       voller, corredor, xanh, qua, ...) and tab/em-dash Latin switches ("\twhile", "—he", "—even") while leaving
       English technical terms (OAuth, TCP, GPU, log, deploy) completely untouched.

Enable via --logits-processors thai_guard_v2:ThaiGuardV2. Per-request override: "vllm_xargs": {"thai_guard": 0}.
"""
from __future__ import annotations

import json
import os
import re

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

IM_START = 248045
IM_END = 248046
USER_TOK = 846
TOOL_CALL_START = 248058
TOOL_CALL_END = 248059
THINK_END = 248069
FIRST_ADDED = 248044

THIRD_LANG_WORDS = frozenset({
    "enquanto", "mientras", "sambil", "masih", "sedikit", "voller", "corredor", "corredores",
    "xanh", "antes", "cuando", "dentro", "apenas", "quien", "lalu", "telah", "nhanh", "khi",
    "ela", "ele", "qua", "pendant", "tuttavia", "mentre", "selama", "sedangkan", "namun",
    "tetapi", "porque", "pero", "donde", "hacia", "sobre", "desde", "entre", "hasta",
    "avec", "dans", "pour", "sans", "mais", "alors", "nicht", "oder", "aber", "und",
    "của", "nhưng", "đang", "không", "rất", "với", "trong", "những", "một", "người",
})

EXEMPT_RE = re.compile(
    r"(อังกฤษ|แปล|จีน|ญี่ปุ่น|เกาหลี|เวียดนาม|รัสเซีย|ฝรั่งเศส|เยอรมัน|สเปน|อาหรับ|"
    r"โค้ด|ฟังก์ชัน|โปรแกรม|สคริปต์|ตัวแปร|"
    r"english|translat|chinese|japanese|korean|vietnam|russian|"
    r"python|javascript|typescript|json|html|css|sql|bash|regex|code|function|script)",
    re.I,
)
THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
ASCII_WORD_RE = re.compile(r"[A-Za-z]")
NON_ASCII_LATIN_RE = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
FOREIGN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af\u0400-\u04ff]")
BRIDGE_CHARS = frozenset(" \t\r\n—–-\"'“”‘’([{:;,._/)")
HARD_BRIDGE_CHARS = frozenset("\t—–")


def _byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _ends_with_thai(b: bytes) -> bool:
    return len(b) >= 3 and b[-3] == 0xE0 and b[-2] in (0xB8, 0xB9) and 0x80 <= b[-1] <= 0xBF


def build_tables(
    vocab: dict,
    V: int,
    p_glued: float,
    p_low: float,
    p_cap: float,
    p_punct: float,
    p_third: float,
    p_foreign: float,
    p_first: float,
):
    bd = _byte_decoder()
    ends_thai = [False] * V
    has_thai = [False] * V
    is_bridge = [False] * V
    is_hard_bridge = [False] * V
    has_latin = [False] * V
    exempt_kw = [False] * V

    glued = [0.0] * V           # Rule 1: Thai -> ASCII immediately glued
    spaced_strict = [0.0] * V   # Rule 2: strict_thai prose after Thai/bridge
    bare_after_br = [0.0] * V   # Rule 2/3 supplement: bare ASCII right after separate bridge token ("—" + "even")
    third_lang = [0.0] * V      # Rule 3: tech_thai (3rd-lang leaks + tab/em-dash Latin switch)
    first_tok = [0.0] * V       # Rule 2B: first answer token after </think> in strict_thai

    for s, i in vocab.items():
        if i >= min(V, FIRST_ADDED):
            continue
        try:
            b = bytes(bd[c] for c in s)
        except KeyError:
            continue
        t = b.decode("utf-8", "ignore")
        stripped = t.strip(" \t\r\n—–-\"'“”‘’([{:;,.")
        sl = stripped.lower()

        et = _ends_with_thai(b)
        ht = bool(THAI_RE.search(t))
        ends_thai[i] = et
        has_thai[i] = ht
        is_bridge[i] = (len(t) > 0) and all(ch in BRIDGE_CHARS for ch in t)
        is_hard_bridge[i] = (len(t) > 0) and any(ch in HARD_BRIDGE_CHARS for ch in t) and is_bridge[i]
        has_latin[i] = bool(ASCII_WORD_RE.search(t))
        exempt_kw[i] = bool(EXEMPT_RE.search(t))

        # Rule 1: starts directly with ASCII letter, OR _word glued right onto Thai
        if b[:1].isascii() and b[:1].isalpha():
            glued[i] = -p_glued
            bare_after_br[i] = -(p_low if b[:1].islower() else p_cap)
        elif len(t) >= 2 and t[0] == "_" and t[1].isascii() and t[1].isalpha():
            glued[i] = -p_punct

        # Rule 2 (strict Thai prose):
        pen2 = 0.0
        if len(b) >= 2 and b[:1] == b" " and b[1:2].isascii() and b[1:2].isalpha():
            pen2 = -(p_low if b[1:2].islower() else p_cap)
        elif len(t) >= 2 and t[0] in "\t—–-\"'“”‘’([._,:;/)]" and t[1].isascii() and t[1].isalpha():
            pen2 = -p_punct
        elif NON_ASCII_LATIN_RE.search(t) or FOREIGN_SCRIPT_RE.search(t):
            pen2 = -p_foreign
        if sl in THIRD_LANG_WORDS:
            pen2 = min(pen2, -p_third)
        spaced_strict[i] = pen2

        # Rule 3 (tech_thai, English-tech-safe):
        pen3 = 0.0
        if sl in THIRD_LANG_WORDS:
            pen3 = -p_third
        elif len(t) >= 2 and t[0] in "\t—–" and t[1].isascii() and t[1].isalpha():
            pen3 = -p_punct
        elif NON_ASCII_LATIN_RE.search(t):
            pen3 = -p_foreign
        third_lang[i] = pen3

        # Rule 2B (first non-bridge answer token in strict Thai):
        if not ht and not is_bridge[i] and (
            has_latin[i] or NON_ASCII_LATIN_RE.search(t) or FOREIGN_SCRIPT_RE.search(t)
        ):
            first_tok[i] = -p_first

    return (
        ends_thai,
        has_thai,
        is_bridge,
        is_hard_bridge,
        has_latin,
        exempt_kw,
        glued,
        spaced_strict,
        bare_after_br,
        third_lang,
        first_tok,
    )


def extract_last_user_span(toks_list: list[int]) -> list[int]:
    """Return token IDs of the last <|im_start|>user\\n ... <|im_end|> message."""
    last_start = -1
    n = len(toks_list)
    for idx in range(n - 1):
        if toks_list[idx] == IM_START and toks_list[idx + 1] == USER_TOK:
            last_start = idx
    if last_start < 0:
        return toks_list
    body_start = last_start + 2
    if body_start < n and toks_list[body_start] == 198:
        body_start += 1
    body_end = n
    for idx in range(body_start, n):
        if toks_list[idx] == IM_END:
            body_end = idx
            break
    return toks_list[body_start:body_end]


class ThaiGuardV2(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        import torch

        self.torch, self.rs = torch, req_states
        dev, V, R = req_states.device, req_states.vocab_size, req_states.max_num_reqs
        mc = vllm_config.model_config
        tok_dir = mc.tokenizer if os.path.isdir(str(mc.tokenizer)) else mc.model
        tj = os.path.join(tok_dir, "tokenizer.json")
        if not os.path.isfile(tj):
            tj = os.path.join(tok_dir, "tokenizer-compat", "tokenizer.json")
        vocab = json.load(open(tj))["model"]["vocab"]

        (
            et, ht, br, hbr, la, kw, gl, sp, bab, t3, ft
        ) = build_tables(
            vocab,
            V,
            float(os.environ.get("THAI_GUARD_GLUED", "12")),
            float(os.environ.get("THAI_GUARD_SPACED", "4.5")),
            float(os.environ.get("THAI_GUARD_SPACED_CAP", "1.5")),
            float(os.environ.get("THAI_GUARD_PUNCT_SWITCH", "8.0")),
            float(os.environ.get("THAI_GUARD_THIRD_LANG", "10.0")),
            float(os.environ.get("THAI_GUARD_FOREIGN_SCRIPT", "8.0")),
            float(os.environ.get("THAI_GUARD_FIRST", "4.0")),
        )

        self.ends_thai = torch.tensor(et, dtype=torch.bool, device=dev)
        self.has_thai_cpu = ht
        self.has_latin_cpu = la
        self.exempt_kw_cpu = kw
        self.is_bridge = torch.tensor(br, dtype=torch.bool, device=dev)
        self.is_hard_bridge = torch.tensor(hbr, dtype=torch.bool, device=dev)
        self.glued = torch.tensor(gl, dtype=torch.float32, device=dev)
        self.spaced_strict = torch.tensor(sp, dtype=torch.float32, device=dev)
        self.bare_after_br = torch.tensor(bab, dtype=torch.float32, device=dev)
        self.third_lang = torch.tensor(t3, dtype=torch.float32, device=dev)
        self.first_tok = torch.tensor(ft, dtype=torch.float32, device=dev)

        self.on = torch.zeros(R, dtype=torch.bool, device=dev)
        self.strict_thai = torch.zeros(R, dtype=torch.bool, device=dev)
        self.tech_thai = torch.zeros(R, dtype=torch.bool, device=dev)
        self.answer = torch.zeros(R, dtype=torch.uint8, device=dev)
        self.in_thai = torch.zeros(R, dtype=torch.uint8, device=dev)
        self.seen_content = torch.zeros(R, dtype=torch.uint8, device=dev)
        self.in_tool = torch.zeros(R, dtype=torch.uint8, device=dev)
        self.new = []

    def add_request(self, req_idx, sampling_params):
        xa = getattr(sampling_params, "extra_args", None) or {}
        on = bool(int(xa.get("thai_guard", 1)))
        self.new.append((req_idx, on))
        return on

    def apply_staged_writes(self):
        for slot, on in self.new:
            self.on[slot] = on
            self.strict_thai[slot] = False
            self.tech_thai[slot] = False
            self.answer[slot] = 0
            self.in_thai[slot] = 0
            self.seen_content[slot] = 0
            self.in_tool[slot] = 0
            if not on:
                continue
            n = int(self.rs.prompt_len.np[slot])
            start = max(0, n - 4096)
            toks_list = self.rs.all_token_ids.gpu[slot, start:n].tolist()
            user_toks = extract_last_user_span(toks_list)

            V = len(self.has_thai_cpu)
            n_thai = 0
            n_latin = 0
            has_exempt = False
            for tid in user_toks:
                if 0 <= tid < V:
                    if self.has_thai_cpu[tid]:
                        n_thai += 1
                    if self.has_latin_cpu[tid]:
                        n_latin += 1
                    if self.exempt_kw_cpu[tid]:
                        has_exempt = True

            if n_thai > 0 and not has_exempt:
                if n_latin == 0:
                    self.strict_thai[slot] = True
                elif n_thai > n_latin:
                    self.tech_thai[slot] = True

            tail = toks_list[-8:] if len(toks_list) >= 8 else toks_list
            if THINK_END in tail:
                self.answer[slot] = 1
        self.new = []

    def apply(self, logits, ctx):
        torch = self.torch
        slot = ctx.expanded_idx_mapping.long()
        ids = ctx.input_ids.long().clamp(0, self.ends_thai.numel() - 1)

        self.answer.scatter_reduce_(0, slot, (ids == THINK_END).to(torch.uint8), reduce="amax")
        in_tool_now = self.in_tool[slot].bool() | (ids == TOOL_CALL_START)
        in_tool_now = in_tool_now & ~(ids == TOOL_CALL_END)
        self.in_tool.index_copy_(0, slot, in_tool_now.to(torch.uint8))

        active = self.on[slot] & ~in_tool_now
        ans = self.answer[slot].bool()

        is_et = self.ends_thai[ids]
        is_br = self.is_bridge[ids]
        is_hbr = self.is_hard_bridge[ids]
        prev_thai = self.in_thai[slot].bool()
        after_br = is_br & prev_thai
        thai_ctx = is_et | after_br

        next_thai = torch.where(is_et, torch.ones_like(is_et), torch.where(is_br, prev_thai, torch.zeros_like(is_et)))
        self.in_thai.index_copy_(0, slot, next_thai.to(torch.uint8))

        is_content_tok = ~is_br & (ids != THINK_END) & (ids != IM_START) & (ids != IM_END)
        first_pos = ans & self.strict_thai[slot] & (self.seen_content[slot] == 0) & (is_br | (ids == THINK_END))
        self.seen_content.scatter_reduce_(0, slot, (ans & is_content_tok).to(torch.uint8), reduce="amax")

        V = min(logits.shape[1], self.glued.numel())
        r1 = (active & is_et).to(logits.dtype)
        r2 = (active & ans & self.strict_thai[slot] & thai_ctx).to(logits.dtype)
        r_bab = (active & ans & ((self.strict_thai[slot] & after_br) | (self.tech_thai[slot] & is_hbr & prev_thai))).to(logits.dtype)
        r3 = (active & ans & self.tech_thai[slot] & thai_ctx).to(logits.dtype)
        rf = (active & first_pos).to(logits.dtype)

        logits[:, :V] += (
            r1[:, None] * self.glued[None, :V]
            + r2[:, None] * self.spaced_strict[None, :V]
            + r_bab[:, None] * self.bare_after_br[None, :V]
            + r3[:, None] * self.third_lang[None, :V]
            + rf[:, None] * self.first_tok[None, :V]
        )
        return logits
