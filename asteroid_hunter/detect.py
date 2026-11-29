"""Difference imaging, PSF matched filtering, and GPU shift-and-stack search.

Pipeline:
1. Subtract a static-sky template (per-pixel median over the stack). Stars
   vanish; anything that moves or flickers stays.
2. Normalise each difference frame to unit noise and apply a PSF matched
   filter, so pixel values are point-source SNRs.
3. For every trial velocity, shift each frame back along that velocity and
   sum. A real mover lines up in all frames and its SNR grows like sqrt(T).
4. Keep local maxima above threshold and suppress duplicates that share a
   trajectory with a brighter candidate.

The search runs in PyTorch, so it uses a GPU automatically if one is present.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .synthetic import FWHM_TO_SIGMA


@dataclass
class Candidate:
    x: float  # position at times[0]
    y: float
    vx: float
    vy: float
    snr: float
    score: float | None = None  # CNN probability, filled in by vetting

    def position(self, t: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
        dt = np.asarray(t) - t0
        return self.x + self.vx * dt, self.y + self.vy * dt


def difference_frames(frames: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Template-subtract and normalise each frame to unit robust noise.

    Pass a deep reference image when you have one. The fallback, the median of
    the frames themselves, partly subtracts slow movers.
    """
    template = np.median(frames, axis=0) if reference is None else reference
    diff = frames - template
    med = np.median(diff, axis=(1, 2), keepdims=True)
    mad = np.median(np.abs(diff - med), axis=(1, 2), keepdims=True)
    return ((diff - med) / (1.4826 * mad + 1e-12)).astype(np.float32)


def static_source_mask(
    frames: np.ndarray, fwhm: float, snr_limit: float = 20.0, grow: float = 2.0, reference: np.ndarray | None = None
) -> np.ndarray:
    """Boolean mask of pixels near bright static sources (True = masked).

    Seeing and transparency changes leave subtraction residuals around bright
    stars that are roughly 10% of the star's brightness, enough to fake
    detections. Real surveys mask these regions the same way.
    """
    template = np.median(frames, axis=0) if reference is None else reference
    diff = frames[0] - template
    noise = 1.4826 * np.median(np.abs(diff - np.median(diff)))
    sigma = fwhm * FWHM_TO_SIGMA
    snr = gaussian_filter(template - np.median(template), sigma) * np.sqrt(4 * np.pi) * sigma / (noise + 1e-12)
    bright = snr > snr_limit
    r = int(np.ceil(grow * fwhm))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (xx**2 + yy**2) <= r * r
    from scipy.ndimage import binary_dilation

    return binary_dilation(bright, structure=disk)


def matched_filter(norm_frames: np.ndarray, fwhm: float) -> np.ndarray:
    """Convolve unit-noise frames with the PSF so that values are point-source SNRs."""
    sigma = fwhm * FWHM_TO_SIGMA
    out = np.stack([gaussian_filter(f, sigma) for f in norm_frames])
    out *= np.sqrt(4 * np.pi) * sigma
    # Renormalise empirically: the difference noise is not perfectly white.
    for i in range(len(out)):
        mad = np.median(np.abs(out[i] - np.median(out[i])))
        out[i] /= 1.4826 * mad + 1e-12
    return out.astype(np.float32)


def velocity_grid(vmax: float, step: float) -> np.ndarray:
    v = np.arange(-vmax, vmax + 1e-9, step)
    vx, vy = np.meshgrid(v, v)
    return np.stack([vx.ravel(), vy.ravel()], axis=1)


def shift_and_stack(
    snr_frames: np.ndarray,
    times: np.ndarray,
    vgrid: np.ndarray,
    clip: float | None = None,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (best stacked SNR map, index of best velocity) over the grid.

    Positions refer to times[0]. Shifts are sub-pixel (bilinear), which matters:
    integer rounding alone loses about a quarter of the SNR for a 2.5 px PSF.
    Choose the grid step so that step * time_span / 2 is well below the FWHM.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    T, H, W = snr_frames.shape
    dt = np.asarray(times) - times[0]
    exact = vgrid[:, None, :] * dt[None, :, None]  # (V, T, 2)
    shifts = np.floor(exact).astype(int)
    frac = (exact - shifts).astype(np.float32)
    pad = int(np.abs(shifts).max()) + 2

    x = torch.as_tensor(snr_frames, device=device)
    if clip is not None:
        x = x.clamp(max=clip)
    x = F.pad(x, (pad, pad, pad, pad))
    best = torch.full((H, W), -torch.inf, device=device)
    best_idx = torch.zeros((H, W), dtype=torch.long, device=device)
    norm = 1.0 / np.sqrt(T)
    for v in range(len(vgrid)):
        acc = torch.zeros((H, W), device=device)
        for i in range(T):
            sx, sy = shifts[v, i]
            ax, ay = frac[v, i]
            y0, x0 = pad + sy, pad + sx
            acc += (1 - ax) * (1 - ay) * x[i, y0 : y0 + H, x0 : x0 + W]
            acc += ax * (1 - ay) * x[i, y0 : y0 + H, x0 + 1 : x0 + 1 + W]
            acc += (1 - ax) * ay * x[i, y0 + 1 : y0 + 1 + H, x0 : x0 + W]
            acc += ax * ay * x[i, y0 + 1 : y0 + 1 + H, x0 + 1 : x0 + 1 + W]
        acc *= norm
        better = acc > best
        best = torch.where(better, acc, best)
        best_idx = torch.where(better, torch.full_like(best_idx, v), best_idx)
    return best.cpu().numpy(), best_idx.cpu().numpy()


def find_peaks(snr_map: np.ndarray, threshold: float, window: int = 5) -> np.ndarray:
    t = torch.as_tensor(snr_map)[None, None]
    mx = F.max_pool2d(t, window, stride=1, padding=window // 2)
    mask = (t == mx) & (t > threshold)
    ys, xs = torch.nonzero(mask[0, 0], as_tuple=True)
    return np.stack([xs.numpy(), ys.numpy()], axis=1)


def trajectory_nms(cands: list[Candidate], times: np.ndarray, radius: float = 3.0) -> list[Candidate]:
    """Drop candidates whose track touches a brighter candidate's track at any epoch."""
    cands = sorted(cands, key=lambda c: -c.snr)
    kept: list[Candidate] = []
    kept_tracks: list[np.ndarray] = []
    for c in cands:
        track = np.stack(c.position(times, times[0]), axis=1)
        if any(np.min(np.hypot(*(track - k).T)) < radius for k in kept_tracks):
            continue
        kept.append(c)
        kept_tracks.append(track)
    return kept


def search(
    frames: np.ndarray,
    times: np.ndarray,
    fwhm: float,
    threshold: float = 5.0,
    vmax: float = 3.0,
    vstep: float = 0.25,
    clip: float | None = 5.0,
    device: str | None = None,
    reference: np.ndarray | None = None,
) -> tuple[list[Candidate], np.ndarray]:
    """Full detection stage. Returns candidates and the normalised difference frames."""
    norm = difference_frames(frames, reference)
    mask = static_source_mask(frames, fwhm, reference=reference)
    norm[:, mask] = 0.0
    snr_frames = matched_filter(norm, fwhm)
    vgrid = velocity_grid(vmax, vstep)
    snr_map, idx = shift_and_stack(snr_frames, times, vgrid, clip=clip, device=device)
    cands = []
    for x, y in find_peaks(snr_map, threshold):
        vx, vy = vgrid[idx[y, x]]
        cands.append(Candidate(float(x), float(y), float(vx), float(vy), float(snr_map[y, x])))
    return trajectory_nms(cands, times), norm
