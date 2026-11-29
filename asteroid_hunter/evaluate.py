"""Injection-recovery evaluation.

The only honest way to know what a detection pipeline can find is to inject
objects with known properties and measure what fraction come back
(completeness), and how much junk comes back with them (false positives per
field). Real surveys characterise their pipelines the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import Candidate, search
from .synthetic import Sequence, make_sequence
from .vetting import stamps


def match(cand: Candidate, seq: Sequence, pos_tol: float = 2.0, vel_tol: float = 0.5) -> int:
    """Index of the injected mover this candidate recovers, or -1."""
    t0 = seq.times[0]
    for j, m in enumerate(seq.movers):
        x, y = m.position(np.array([t0]), t0)
        if np.hypot(cand.x - x[0], cand.y - y[0]) <= pos_tol and np.hypot(cand.vx - m.vx, cand.vy - m.vy) <= vel_tol:
            return j
    return -1


@dataclass
class FieldResult:
    seq: Sequence
    cands: list[Candidate]
    matches: list[int]
    X: np.ndarray  # stamps (N, T, S, S)


def run_field(seq: Sequence, threshold: float, use_reference: bool = True, **kw) -> FieldResult:
    ref = seq.reference if use_reference else None
    cands, norm = search(seq.frames, seq.times, seq.fwhm, threshold=threshold, reference=ref, **kw)
    X = np.stack([stamps(norm, seq.times, c) for c in cands]) if cands else np.zeros((0, len(seq.times), 15, 15), np.float32)
    return FieldResult(seq, cands, [match(c, seq) for c in cands], X)


def simulate(n_fields: int, seed: int, threshold: float, **seq_kw) -> list[FieldResult]:
    rng = np.random.default_rng(seed)
    return [run_field(make_sequence(rng, **seq_kw), threshold) for _ in range(n_fields)]


def summarize(
    results: list[FieldResult],
    snr_cut: float,
    scores: list[np.ndarray] | None = None,
    score_cut: float = 0.5,
    bins: tuple[float, ...] = (0, 4, 6, 8, 10, 14, 100),
) -> dict:
    """Completeness by expected stacked SNR, and false positives per field."""
    rec, tot = np.zeros(len(bins) - 1), np.zeros(len(bins) - 1)
    fps = 0
    for k, r in enumerate(results):
        T = len(r.seq.times)
        keep = np.array([c.snr >= snr_cut for c in r.cands], dtype=bool)
        if scores is not None and len(r.cands):
            keep &= scores[k] >= score_cut
        found = {m for m, kp in zip(r.matches, keep) if kp and m >= 0}
        fps += int(sum(1 for m, kp in zip(r.matches, keep) if kp and m < 0))
        for j, mv in enumerate(r.seq.movers):
            b = np.searchsorted(bins, mv.snr * np.sqrt(T), side="right") - 1
            tot[b] += 1
            rec[b] += j in found
    comp = np.where(tot > 0, rec / np.maximum(tot, 1), np.nan)
    return {
        "bins": [f"{bins[i]:g}-{bins[i + 1]:g}" for i in range(len(bins) - 1)],
        "completeness": comp.tolist(),
        "n_injected": tot.astype(int).tolist(),
        "fp_per_field": fps / len(results),
        "overall_completeness": float(rec.sum() / tot.sum()),
    }
