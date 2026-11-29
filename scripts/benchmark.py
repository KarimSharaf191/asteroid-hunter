"""Train the vetting CNN on synthetic fields and compare it with plain SNR cuts.

Usage:
    python scripts/benchmark.py --train-fields 400 --test-fields 150

Writes results/benchmark.md, results/benchmark.json and results/vetting_cnn.pt.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from asteroid_hunter.evaluate import simulate, summarize
from asteroid_hunter.vetting import predict, train


def stack(results):
    X = np.concatenate([r.X for r in results if len(r.cands)])
    snr = np.concatenate([[c.snr for c in r.cands] for r in results if len(r.cands)])
    y = np.concatenate([np.array(r.matches) >= 0 for r in results if len(r.cands)]).astype(np.float32)
    return X, snr.astype(np.float32), y


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-fields", type=int, default=400)
    ap.add_argument("--test-fields", type=int, default=150)
    ap.add_argument("--threshold", type=float, default=4.0, help="shift-and-stack threshold feeding the CNN")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--train-movers", type=int, default=10, help="movers per training field (more positives)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    t = time.time()
    train_res = simulate(args.train_fields, seed=1, threshold=args.threshold, n_movers=args.train_movers)
    test_res = simulate(args.test_fields, seed=2, threshold=args.threshold)
    X, snr, y = stack(train_res)
    print(f"simulated in {time.time() - t:.0f}s: {len(y)} training candidates, {int(y.sum())} real")

    t = time.time()
    model = train(X, snr, y, epochs=args.epochs)
    torch.save(model.state_dict(), out / "vetting_cnn.pt")
    print(f"trained in {time.time() - t:.0f}s")

    scores = [predict(model, r.X, np.array([c.snr for c in r.cands], np.float32)) for r in test_res]

    rows = []
    for cut in (5.0, 6.0, 7.0):
        rows.append((f"SNR >= {cut:g} (no CNN)", summarize(test_res, snr_cut=cut)))
    for sc in (0.5, 0.9, 0.98):
        rows.append((f"SNR >= {args.threshold:g} + CNN p >= {sc:g}", summarize(test_res, args.threshold, scores, sc)))

    bins = rows[0][1]["bins"]
    lines = [
        "# Injection-recovery benchmark (synthetic data)",
        "",
        f"Train fields: {args.train_fields}, test fields: {args.test_fields}, "
        f"frames per field: {len(test_res[0].seq.times)}, field size: {test_res[0].seq.frames.shape[1]} px.",
        "",
        "Completeness is binned by the mover's expected stacked SNR (per-frame SNR x sqrt(T)).",
        "Movers below about 5 are invisible in single frames and marginal even when stacked.",
        "",
        "| Method | FP / field | Overall | " + " | ".join(f"SNR {b}" for b in bins) + " |",
        "|---|---|---|" + "---|" * len(bins),
    ]
    for name, s in rows:
        lines.append(
            f"| {name} | {s['fp_per_field']:.2f} | {s['overall_completeness']:.2f} | "
            + " | ".join(fmt(c) for c in s["completeness"])
            + " |"
        )
    lines += ["", f"Injected movers per bin: {rows[0][1]['n_injected']}"]
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    (out / "benchmark.json").write_text(json.dumps({n: s for n, s in rows}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
