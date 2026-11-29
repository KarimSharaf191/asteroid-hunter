"""Search a patch of ZTF data for unknown moving objects.

Example (one night, a 10 arcmin cutout):
    python scripts/search_ztf.py --ra 150.1 --dec 2.2 --jd-start 2459000.6 --jd-end 2459001.0

Times are in hours, so velocities are in pixels per hour. ZTF pixels are
about 1 arcsec, and main-belt asteroids move roughly 20 to 40 arcsec per hour,
so the default grid goes to 60 px/h. Shift-and-stack needs several exposures
of the same field in one night; most ZTF fields get only a few, so pick
high-cadence fields or nights.

STATUS: untested against live data. See asteroid_hunter/archive.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from asteroid_hunter.archive import download_sequence, known_objects
from asteroid_hunter.detect import search
from asteroid_hunter.vetting import VettingCNN, predict, stamps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--jd-start", type=float, required=True)
    ap.add_argument("--jd-end", type=float, required=True)
    ap.add_argument("--fwhm", type=float, default=2.0, help="PSF FWHM in pixels")
    ap.add_argument("--vmax", type=float, default=60.0, help="max speed, px/hour")
    ap.add_argument("--vstep", type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=6.0)
    ap.add_argument("--model", default="results/vetting_cnn.pt")
    args = ap.parse_args()

    frames, hours, wcs, jds = download_sequence(args.ra, args.dec, args.jd_start, args.jd_end)
    print(f"{len(frames)} frames over {hours[-1]:.2f} h")
    cands, norm = search(frames, hours, args.fwhm, threshold=args.threshold, vmax=args.vmax, vstep=args.vstep)

    if Path(args.model).exists() and len(cands):
        model = VettingCNN(len(frames))
        model.load_state_dict(torch.load(args.model))
        X = np.stack([stamps(norm, hours, c) for c in cands])
        for c, p in zip(cands, predict(model.eval(), X, np.array([c.snr for c in cands], np.float32))):
            c.score = float(p)
        print("note: the CNN was trained on synthetic data; retrain on injections into real frames before trusting it")

    known = known_objects(args.ra, args.dec, float(jds[0]))
    print(f"{len(known)} known objects in the cone at the first epoch")
    for c in sorted(cands, key=lambda c: -c.snr):
        sky = wcs.pixel_to_world(c.x, c.y)
        print(f"ra={sky.ra.deg:.5f} dec={sky.dec.deg:+.5f} v=({c.vx:+.1f},{c.vy:+.1f}) px/h snr={c.snr:.1f} p={c.score}")


if __name__ == "__main__":
    main()
