# asteroid-hunter

Find faint, unknown asteroids in survey images using GPU shift-and-stack and a CNN that vets the candidates.

An asteroid too faint to see in any single exposure becomes detectable once you shift each exposure along its motion and add them up: signal grows like T, noise like sqrt(T). The catch is that you don't know the motion, so you try thousands of velocities per pixel. That search throws up many false alarms (noise peaks, star-subtraction residuals, chance alignments of cosmic rays), and a small CNN learns to reject them by looking at the cutouts along each candidate's track.

Asteroids are one of the few kinds of object where the discoverer gets to propose the name (through the IAU WGSBN, once the orbit is secure enough for the object to be numbered).

## Status

| Part | State |
|---|---|
| Synthetic data with injected movers, stars, seeing and transparency jitter, cosmic rays | working, tested |
| Difference imaging, bright-star masking, PSF matched filter | working, tested |
| Sub-pixel shift-and-stack over a velocity grid (PyTorch, uses GPU if present) | working, tested |
| CNN vetting of candidates | working, tested |
| Injection-recovery benchmark | working |
| ADES PSV report writer for the Minor Planet Center | working, tested |
| ZTF download, reprojection, SkyBoT known-object check | written, **not yet run against live services** |
| Linking detections across nights into orbits | not started |

## Quick start

```bash
pip install -e ".[dev]"
pytest
python scripts/benchmark.py            # about 5 minutes on a laptop CPU
```

## Current benchmark (synthetic)

Each field is 128 x 128 px with 8 exposures. Completeness is binned by the mover's expected stacked SNR. Test fields use a different random seed from training fields.

| Method | FP / field | Overall | SNR 4-6 | SNR 6-8 | SNR 8-10 | SNR 10-14 | SNR 14+ |
|---|---|---|---|---|---|---|---|
| SNR >= 5 (no CNN) | 7.68 | 0.72 | 0.41 | 0.74 | 0.91 | 0.83 | 0.90 |
| SNR >= 6 (no CNN) | 0.67 | 0.67 | 0.20 | 0.67 | 0.90 | 0.82 | 0.90 |
| SNR >= 7 (no CNN) | 0.05 | 0.60 | 0.07 | 0.43 | 0.86 | 0.82 | 0.90 |
| SNR >= 4 + CNN p >= 0.9 | 0.28 | 0.68 | 0.26 | 0.68 | 0.90 | 0.83 | 0.90 |
| SNR >= 4 + CNN p >= 0.98 | 0.03 | 0.61 | 0.07 | 0.45 | 0.86 | 0.82 | 0.90 |

What this says:

- Stacking works. Objects with per-frame SNR around 2 to 3, invisible in any single exposure, are recovered at useful rates.
- The CNN currently gives a modest gain: at matched completeness it cuts false positives by roughly half. On synthetic data the false alarms are mostly Gaussian-like noise, which an SNR cut already handles. Real images have messier artifacts (satellite trails, ghosts, bad columns), where learned vetting should matter more. That needs testing.
- The ceiling of about 0.9 comes from masking around bright stars (about 11% of the area) and is expected.

Two design choices that mattered, found while building this:

1. **Use a deep reference image, not the median of the night's frames.** The median template partly contains the mover itself and was costing about 35% of its signal. Fixing this raised completeness at about 0.1 FP/field from 0.44 to 0.60.
2. **Mask around bright stars.** Seeing changes leave subtraction residuals around 10% of a star's brightness, and these were the main source of high-SNR false positives.

## Path to a real discovery

1. **Run on real data.** `scripts/search_ztf.py` pulls ZTF cutouts from IRSA. Shift-and-stack needs several exposures of one field in one night. Most ZTF fields get only a few per night, so look for high-cadence fields or nights. Other candidate archives: DECam data via NOIRLab Astro Data Lab, TESS full-frame images (many frames, but large pixels).
2. **Use survey reference images.** ZTF publishes them (`products/ref`). Add them to `download_sequence` in place of the median fallback.
3. **Retrain the CNN on injections into real frames.** The current model only knows synthetic noise.
4. **Reject known objects** with `archive.known_objects` (SkyBoT) at each candidate's position and epoch.
5. **Confirm** on a second night or in independent data. A single-night track is not enough for an orbit.
6. **Report** in ADES format (`report.ades_psv`). Before submitting, read the MPC's current rules on discovery credit for archival data. Credit may go to the observing site rather than to whoever found the object in the images.
7. **Linking** detections across nights (orbit fitting, see THOR or HelioLinC) is the step that turns tracklets into objects. It is also the most open research problem here.

## Layout

```
asteroid_hunter/
  synthetic.py   simulated image sequences with ground truth
  detect.py      differencing, masking, matched filter, shift-and-stack, peak finding
  vetting.py     postage-stamp CNN
  evaluate.py    injection-recovery metrics
  archive.py     ZTF (IRSA) and SkyBoT access (untested)
  report.py      ADES PSV output
scripts/
  benchmark.py   train and evaluate on synthetic data
  search_ztf.py  run the pipeline on a ZTF patch (untested)
```

## Research directions

- Linking across nights with learned models (GNNs or transformers over detections) versus classical HelioLinC.
- Calibration and distribution shift of the vetting model from synthetic to real data, and from one survey to another.
- Non-linear motion within a night for fast near-Earth objects, and streak detection for the fastest.
- Detecting cometary activity (comae, tails) around objects catalogued as asteroids.
