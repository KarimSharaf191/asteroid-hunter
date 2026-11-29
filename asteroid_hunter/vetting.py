"""CNN vetting of shift-and-stack candidates.

Shift-and-stack is sensitive but noisy: at low thresholds it fires on noise
peaks, star-subtraction residuals, and cosmic rays. The vetting network looks
at the per-frame cutouts along each candidate's trajectory (a "postage-stamp
sequence") and learns what a real mover looks like: a consistent PSF-shaped
blob present in every frame, rather than a single-frame spike or a dipole
residual that stays fixed on the sky.

This is the same role AstroNet and ExoMiner play for transit candidates.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .detect import Candidate

STAMP = 15


def stamps(norm_frames: np.ndarray, times: np.ndarray, cand: Candidate, size: int = STAMP) -> np.ndarray:
    """Cutouts (T, size, size) centred on the candidate's predicted position in each frame."""
    T, H, W = norm_frames.shape
    r = size // 2
    xs, ys = cand.position(times, times[0])
    out = np.zeros((T, size, size), dtype=np.float32)
    for i in range(T):
        cx, cy = int(round(xs[i])), int(round(ys[i]))
        x_lo, x_hi = cx - r, cx + r + 1
        y_lo, y_hi = cy - r, cy + r + 1
        sx_lo, sy_lo = max(x_lo, 0), max(y_lo, 0)
        sx_hi, sy_hi = min(x_hi, W), min(y_hi, H)
        if sx_lo >= sx_hi or sy_lo >= sy_hi:
            continue
        out[i, sy_lo - y_lo : sy_hi - y_lo, sx_lo - x_lo : sx_hi - x_lo] = norm_frames[i, sy_lo:sy_hi, sx_lo:sx_hi]
    return np.clip(out, -20, 20)


class VettingCNN(nn.Module):
    def __init__(self, n_frames: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(n_frames, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return self.head(torch.cat([f.flatten(1), snr[:, None] / 10.0], dim=1)).squeeze(1)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random rot90 and flips. Valid because stamps are centred on the mover in every frame."""
    x = np.rot90(x, rng.integers(4), axes=(1, 2))
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    return np.ascontiguousarray(x)


def train(
    X: np.ndarray,
    snr: np.ndarray,
    y: np.ndarray,
    epochs: int = 15,
    lr: float = 1e-3,
    batch: int = 128,
    seed: int = 0,
    device: str | None = None,
) -> VettingCNN:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = VettingCNN(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos_weight = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), device=device, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    n = len(y)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s : s + batch]
            xb = np.stack([augment(X[i], rng) for i in b])
            xb = torch.as_tensor(xb, device=device)
            sb = torch.as_tensor(snr[b], device=device, dtype=torch.float32)
            yb = torch.as_tensor(y[b], device=device, dtype=torch.float32)
            opt.zero_grad()
            loss_fn(model(xb, sb), yb).backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(model: VettingCNN, X: np.ndarray, snr: np.ndarray, device: str | None = None) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0)
    device = device or next(model.parameters()).device
    xb = torch.as_tensor(X, device=device)
    sb = torch.as_tensor(snr, device=device, dtype=torch.float32)
    return torch.sigmoid(model(xb, sb)).cpu().numpy()
