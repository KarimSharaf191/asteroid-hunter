"""Tests for synthetic data, detection, vetting, evaluation and reporting."""

import numpy as np

from asteroid_hunter.detect import Candidate, search, trajectory_nms, velocity_grid
from asteroid_hunter.evaluate import match, run_field, summarize
from asteroid_hunter.report import ades_psv
from asteroid_hunter.synthetic import Mover, make_sequence
from asteroid_hunter.vetting import predict, stamps, train


def test_bright_mover_recovered():
    rng = np.random.default_rng(0)
    seq = make_sequence(rng, n_stars=0, n_movers=0, cosmic_rays_per_frame=0)
    seq2 = make_sequence(np.random.default_rng(0), n_stars=0, n_movers=1, snr_range=(5, 5), speed_range=(1.5, 1.5), cosmic_rays_per_frame=0)
    cands, _ = search(seq2.frames, seq2.times, seq2.fwhm, threshold=6, reference=seq2.reference)
    assert any(match(c, seq2) == 0 for c in cands)
    empty, _ = search(seq.frames, seq.times, seq.fwhm, threshold=6, reference=seq.reference)
    assert len(empty) <= 1


def test_stacking_beats_single_frame():
    # Per-frame SNR 2.5 is not detectable at 5 sigma in one frame, but is after stacking 8 frames.
    seq = make_sequence(np.random.default_rng(3), n_stars=0, n_movers=1, snr_range=(2.5, 2.5), speed_range=(1.0, 1.0), cosmic_rays_per_frame=0)
    cands, _ = search(seq.frames, seq.times, seq.fwhm, threshold=5, reference=seq.reference)
    assert any(match(c, seq) == 0 for c in cands)


def test_trajectory_nms_removes_duplicates():
    times = np.arange(5.0)
    a = Candidate(10, 10, 1, 0, 9.0)
    b = Candidate(12, 10, 0, 0, 4.0)  # touches a's track at t=2
    c = Candidate(50, 50, 0, 1, 5.0)
    kept = trajectory_nms([b, c, a], times)
    assert a in kept and c in kept and b not in kept


def test_velocity_grid_shape():
    g = velocity_grid(1.0, 0.5)
    assert g.shape == (25, 2)


def test_stamps_centred_on_mover():
    seq = make_sequence(np.random.default_rng(1), n_stars=0, n_movers=1, snr_range=(20, 20), cosmic_rays_per_frame=0)
    m = seq.movers[0]
    from asteroid_hunter.detect import difference_frames

    s = stamps(difference_frames(seq.frames), seq.times, Candidate(m.x0, m.y0, m.vx, m.vy, 10))
    centre = s[:, 7, 7].mean()
    assert centre > 3 * np.abs(s[:, 0, 0]).mean()


def test_cnn_learns_on_small_sample():
    res = [run_field(make_sequence(np.random.default_rng(s), n_movers=8), 4.0) for s in range(30)]
    X = np.concatenate([r.X for r in res])
    snr = np.concatenate([[c.snr for c in r.cands] for r in res]).astype(np.float32)
    y = np.concatenate([np.array(r.matches) >= 0 for r in res]).astype(np.float32)
    model = train(X, snr, y, epochs=4)
    p = predict(model, X, snr)
    assert p[y == 1].mean() > p[y == 0].mean() + 0.2


def test_summarize_counts():
    res = [run_field(make_sequence(np.random.default_rng(s)), 5.0) for s in range(3)]
    s = summarize(res, 5.0)
    assert sum(s["n_injected"]) == 12
    assert 0 <= s["overall_completeness"] <= 1


def test_ades_psv_format():
    out = ades_psv([[(2459000.75, 150.1234567, 2.1234567, 20.5)]], "I41", "A", "B", "C", "1.2-m Schmidt")
    assert out.startswith("# version=2017")
    row = out.strip().splitlines()[-1].split("|")
    assert row[4].strip() == "I41" and row[3].strip() == "CCD"
    assert row[5].startswith("2020-05-31T06:00")


def test_mover_position():
    m = Mover(0, 0, 1, 2, 5)
    x, y = m.position(np.array([1.0, 3.0]), 1.0)
    assert list(x) == [0, 2] and list(y) == [0, 4]
