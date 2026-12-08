"""adaptive_k_scheduler.py: Zero-sync geometric-acceptance Adaptive K (k=1..3)
controller for vLLM V1 Scheduler with dynamic speculative decoding.

Why:
- On Qwen4-35B-A3B (4x RTX 3060), MTP acceptance varies sharply by workload:
  * Code / JSON / tool calls: pos 1/2/3 accept ~0.89 / 0.77 / 0.66 -> k=3 wins at B=1..2
  * English prose:            pos 1/2/3 accept ~0.65 / 0.40 / 0.22 -> k=2 at B=1, k=1 at B>=3
  * Thai prose:               pos 1/2/3 accept ~0.45 / 0.19 / 0.08 -> k=1 always wins
  * High concurrency (B=5..8): verify cost dominates -> k=1 wins even on Code
- Operates strictly on CPU using acceptance observations already returned to
  Scheduler.update_from_output() (ZERO extra GPU-CPU sync).
- Always picks a uniform k <= dynamic_sd_lookup[batch_size] from the set of
  captured CUDA-graph K values -> 100% FULL CUDA graph hits, zero eager fallback.
"""
from __future__ import annotations

import os
from collections.abc import Iterable


class AdaptiveKController:
    """Per-request geometric acceptance EMA -> batch-optimal uniform draft K."""

    def __init__(
        self,
        dynamic_sd_lookup: list[int],
        max_k: int,
        decay: float | None = None,
        prior_p: float | None = None,
        prior_n: float | None = None,
        hyst: float | None = None,
    ) -> None:
        self.max_k = int(max_k)
        allowed = sorted({int(k) for k in dynamic_sd_lookup[1:] if k >= 1})
        if 1 not in allowed:
            allowed.insert(0, 1)
        self.allowed_ks: tuple[int, ...] = tuple(allowed)

        # Effective window ~10 trials (decay=0.90): low variance on Thai (p~0.44)
        # while still reacting within ~5-8 tokens on Thai <-> Code transitions.
        self.decay = float(os.environ.get("MTP_AK_DECAY", "0.90")) if decay is None else float(decay)
        self.prior_p = float(os.environ.get("MTP_AK_PRIOR_P", "0.50")) if prior_p is None else float(prior_p)
        self.prior_n = float(os.environ.get("MTP_AK_PRIOR_N", "5.0")) if prior_n is None else float(prior_n)
        self.hyst = float(os.environ.get("MTP_AK_HYST", "0.04")) if hyst is None else float(hyst)

        # Calibrated to 4x RTX 3060 Qwen4-35B-A3B measured curves:
        #   B=1: k=2 if p>=0.60, k=3 if p>=0.76
        #   B=2: k=2 if p>=0.65, k=3 if p>=0.80
        #   B=3..4: k=2 if p>=0.70, k=3 if p>=0.84
        self.t2_b1 = float(os.environ.get("MTP_AK_T2", "0.62"))
        self.t3_b1 = float(os.environ.get("MTP_AK_T3", "0.77"))
        self.batch_slope_2 = float(os.environ.get("MTP_AK_BSLOPE2", "0.05"))
        self.batch_slope_3 = float(os.environ.get("MTP_AK_BSLOPE3", "0.04"))

        # req_id -> [ema_successes, ema_trials]
        self._req_stats: dict[str, list[float]] = {}
        self._last_k: int = 1
        self._k_hist: dict[int, int] = {k: 0 for k in self.allowed_ks}
        self._step_count: int = 0
        self._log_every = int(os.environ.get("MTP_AK_LOG_EVERY", "0"))

    def observe(self, req_id: str, num_draft_tokens: int, num_accepted: int) -> None:
        """Fold one verified step for req_id into its geometric acceptance EMA."""
        d = int(num_draft_tokens)
        if d <= 0:
            return
        a = max(0, min(int(num_accepted), d))
        trials = a + 1 if a < d else d
        st = self._req_stats.get(req_id)
        if st is None:
            st = [self.prior_p * self.prior_n, self.prior_n]
            self._req_stats[req_id] = st
        dec = self.decay
        st[0] = st[0] * dec + a
        st[1] = st[1] * dec + trials

    def req_acceptance_prob(self, req_id: str) -> float:
        st = self._req_stats.get(req_id)
        if st is None:
            return self.prior_p
        return (st[0] + 0.5 * self.prior_p) / (st[1] + 0.5)

    def prune(self, finished_req_ids: Iterable[str]) -> None:
        for rid in finished_req_ids:
            self._req_stats.pop(rid, None)

    def _clamp_allowed(self, target_k: int, batch_max_k: int) -> int:
        cap = min(int(batch_max_k), self.max_k)
        best = 1
        for k in self.allowed_ks:
            if k <= cap and k <= target_k:
                best = k
        return best

    def choose_k(
        self,
        req_ids: Iterable[str],
        batch_size: int,
        batch_max_k: int,
    ) -> int:
        if batch_max_k <= 1 or batch_size <= 0:
            chosen = self._clamp_allowed(1, batch_max_k)
            self._record(chosen)
            return chosen

        total_p = 0.0
        n_reqs = 0
        for rid in req_ids:
            total_p += self.req_acceptance_prob(rid)
            n_reqs += 1
        p_batch = total_p / n_reqs if n_reqs > 0 else self.prior_p

        b_extra = max(0, min(batch_size, 4) - 1)
        t2 = self.t2_b1 + self.batch_slope_2 * b_extra
        t3 = self.t3_b1 + self.batch_slope_3 * b_extra

        prev = self._last_k
        h = self.hyst

        if batch_max_k >= 3 and (
            (prev >= 3 and p_batch >= t3 - h) or (prev < 3 and p_batch >= t3)
        ):
            raw_k = 3
        elif batch_max_k >= 2 and (
            (prev >= 2 and p_batch >= t2 - h) or (prev < 2 and p_batch >= t2)
        ):
            raw_k = 2
        else:
            raw_k = 1

        chosen = self._clamp_allowed(raw_k, batch_max_k)
        self._record(chosen, p_batch=p_batch, batch_size=batch_size)
        return chosen

    def _record(self, chosen: int, p_batch: float = 0.0, batch_size: int = 0) -> None:
        self._last_k = chosen
        self._k_hist[chosen] = self._k_hist.get(chosen, 0) + 1
        self._step_count += 1
        if self._log_every > 0 and (self._step_count % self._log_every == 0):
            try:
                from vllm.logger import init_logger
                init_logger(__name__).info(
                    "AdaptiveK step=%d B=%d p=%.3f k=%d hist=%s",
                    self._step_count, batch_size, p_batch, chosen, self._k_hist,
                )
            except Exception:
                pass

    def stats(self) -> dict[str, object]:
        return {
            "steps": self._step_count,
            "last_k": self._last_k,
            "hist": dict(self._k_hist),
            "active_reqs": len(self._req_stats),
        }
