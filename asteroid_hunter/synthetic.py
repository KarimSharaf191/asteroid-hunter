"""Synthetic image sequences with injected moving objects.

Each sequence is a stack of T frames of the same sky patch. Static stars are
rendered with per-frame seeing and transparency jitter (so difference imaging
leaves realistic residuals), plus cosmic rays and Gaussian sky noise. Movers
travel on linear trajectories, which is a good approximation for a single
night of observations.

A deep reference image (the static sky without movers) is also produced,
matching how surveys subtract a template built from other nights. Using the
median of the night's own frames as the template instead lets slow movers
subtract themselves and costs roughly a third of their signal.

Mover brightness is specified as a per-frame optimal SNR, so it is easy to
inject objects that are invisible in any single frame but detectable after
stacking (stacked SNR is roughly per-frame SNR * sqrt(T)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FWHM_TO_SIGMA = 1.0 / 2.3548


@dataclass
class Mover:
    x0: float  # x position at times[0], pixels
    y0: float
    vx: float  # pixels per time unit
    vy: float
    snr: float  # per-frame optimal SNR

    def position(self, t: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
        dt = np.asarray(t) - t0
        return self.x0 + self.vx * dt, self.y0 + self.vy * dt

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


@dataclass
class Sequence:
    frames: np.ndarray  # (T, H, W) float32
    times: np.ndarray  # (T,)
    movers: list[Mover] = field(default_factory=list)
    reference: np.ndarray | None = None  # deep static-sky template (no movers)
    sky_sigma: float = 10.0
    fwhm: float = 2.5


def add_gaussian(img: np.ndarray, x: float, y: float, flux: float, sigma: float) -> None:
    """Add a 2D Gaussian source of total `flux` centred at (x, y), in place."""
    h, w = img.shape
    r = int(np.ceil(4 * sigma))
    x_lo, x_hi = max(int(x) - r, 0), min(int(x) + r + 2, w)
    y_lo, y_hi = max(int(y) - r, 0), min(int(y) + r + 2, h)
    if x_lo >= x_hi or y_lo >= y_hi:
        return
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    img[y_lo:y_hi, x_lo:x_hi] += flux * g / (2 * np.pi * sigma**2)


def flux_for_snr(snr: float, sky_sigma: float, psf_sigma: float) -> float:
    """Total flux giving optimal (PSF-weighted) SNR for a Gaussian PSF in white noise."""
    return snr * sky_sigma * np.sqrt(4 * np.pi) * psf_sigma


def make_sequence(
    rng: np.random.Generator,
    size: int = 128,
    n_frames: int = 8,
    n_stars: int = 120,
    n_movers: int = 4,
    fwhm: float = 2.5,
    sky_level: float = 100.0,
    sky_sigma: float = 10.0,
    snr_range: tuple[float, float] = (1.0, 6.0),
    speed_range: tuple[float, float] = (0.3, 2.5),
    cosmic_rays_per_frame: float = 2.0,
    n_reference: int = 20,
    seeing_jitter: float = 0.08,
    transparency_jitter: float = 0.02,
) -> Sequence:
    times = np.cumsum(np.r_[0.0, 1.0 + 0.1 * rng.uniform(-1, 1, n_frames - 1)])
    t0, span = times[0], times[-1] - times[0]
    base_sigma = fwhm * FWHM_TO_SIGMA

    # Static stars: power-law fluxes, from faint to saturated-ish.
    star_xy = rng.uniform(0, size, (n_stars, 2))
    star_snr = 3.0 * (1 - rng.uniform(0, 1, n_stars)) ** (-1.0 / 1.2)
    star_snr = np.minimum(star_snr, 3000.0)

    movers = []
    margin = 6
    for _ in range(n_movers):
        speed = rng.uniform(*speed_range)
        ang = rng.uniform(0, 2 * np.pi)
        vx, vy = speed * np.cos(ang), speed * np.sin(ang)
        # Choose a start so the whole trajectory stays inside the frame.
        lo_x = margin - min(0.0, vx * span)
        hi_x = size - margin - max(0.0, vx * span)
        lo_y = margin - min(0.0, vy * span)
        hi_y = size - margin - max(0.0, vy * span)
        movers.append(
            Mover(
                x0=rng.uniform(lo_x, hi_x),
                y0=rng.uniform(lo_y, hi_y),
                vx=vx,
                vy=vy,
                snr=rng.uniform(*snr_range),
            )
        )

    frames = np.empty((n_frames, size, size), dtype=np.float32)
    for i, t in enumerate(times):
        img = np.full((size, size), sky_level, dtype=np.float64)
        sigma = base_sigma * (1 + seeing_jitter * rng.standard_normal())
        transp = 1 + transparency_jitter * rng.standard_normal()
        for (x, y), s in zip(star_xy, star_snr):
            add_gaussian(img, x, y, transp * flux_for_snr(s, sky_sigma, base_sigma), sigma)
        for m in movers:
            x, y = m.position(t, t0)
            add_gaussian(img, float(x), float(y), transp * flux_for_snr(m.snr, sky_sigma, base_sigma), sigma)
        img += sky_sigma * rng.standard_normal(img.shape)
        for _ in range(rng.poisson(cosmic_rays_per_frame)):
            cx, cy = rng.integers(0, size, 2)
            img[cy, cx] += sky_sigma * rng.uniform(10, 80)
        frames[i] = img

    # Deep reference image built from other nights, as surveys do: same stars,
    # no movers, noise reduced by sqrt(n_reference).
    ref = np.full((size, size), sky_level, dtype=np.float64)
    for (x, y), s in zip(star_xy, star_snr):
        add_gaussian(ref, x, y, flux_for_snr(s, sky_sigma, base_sigma), base_sigma)
    ref += sky_sigma / np.sqrt(n_reference) * rng.standard_normal(ref.shape)

    return Sequence(
        frames=frames, times=times, movers=movers, reference=ref.astype(np.float32), sky_sigma=sky_sigma, fwhm=fwhm
    )
