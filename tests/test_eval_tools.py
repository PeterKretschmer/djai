"""djai-perform Phase 0: the eval harness's measures and the annotation scorer."""

from __future__ import annotations

import numpy as np

from djai import annotation, evalset


class _Grid:
    bpm = 120.0
    beats = [i * 0.5 for i in range(400)]


def test_annotation_hits_count_within_the_tolerance_in_beats():
    truth = [10.0, 20.0, 30.0]
    found = [10.2, 21.0, 50.0]  # 0.4 beat off, 2 beats off, nowhere near
    s = annotation.score_events(_Grid(), truth, found, tol_beats=1.0)
    assert (s["hits"], s["n"]) == (1, 3)
    assert s["mean_error_beats"] == 0.4
    assert s["spurious"] == 1  # 21.0 is in range and unmatched; 50.0 is outside it


def test_a_fast_fall_is_a_cut_and_a_slow_fade_is_not():
    block_s = 512 / 44100
    n = 400
    cut = np.ones(n, dtype=np.float32)
    cut[200:] = 0.01
    fade = np.linspace(1.0, 0.01, n).astype(np.float32)
    assert evalset._cuts(cut, block_s, falling=True) == [200]
    assert evalset._cuts(fade, block_s, falling=True) == []
    rise = cut[::-1].copy()
    assert evalset._cuts(rise, block_s, falling=False) == [200]


def test_the_rolling_low_band_sees_a_hole():
    sr = 44100
    t = np.arange(sr * 4) / sr
    x = np.sin(2 * np.pi * 60 * t)
    x[sr:2 * sr] = 0.0  # one second of no bass
    db, hop = evalset._rolling_db(evalset._lowpass(x, sr), sr)
    assert db.min() < db.max() - 40
