"""The optional outgoing mid dip on long blends (to-do 6.2)."""

from __future__ import annotations

import numpy as np
import pytest

from djai import config
from djai import transition as tr
from djai.deck import SAMPLE_RATE


def _bass_swap():
    frames = tr.transition_frames(124.0, SAMPLE_RATE, transition_bars=tr.TRANSITION_BARS)
    return tr.build_envelope("bass_swap", frames, 512, 124.0, SAMPLE_RATE)


def test_off_by_default_the_mids_are_untouched():
    assert config.TRANSITION_MID_DIP is False
    assert np.all(_bass_swap()[:, tr.FROM_MID] == 1.0)


def test_on_it_dips_deck_a_mids_gently_through_the_middle(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_MID_DIP", True)
    env = _bass_swap()
    mid = env[:, tr.FROM_MID]
    n = len(mid)
    assert mid[0] == pytest.approx(1.0) and mid[-1] == pytest.approx(1.0, abs=1e-3)
    assert mid.min() == pytest.approx(1.0 - tr.MID_DIP_DEPTH, abs=1e-3)
    assert abs(int(np.argmin(mid)) - n // 2) <= 2
    assert np.all(env[:, tr.TO_MID] == 1.0), "only the outgoing deck"


def test_short_blends_and_designs_under_sixteen_bars_get_none(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_MID_DIP", True)
    frames = tr.transition_frames(124.0, SAMPLE_RATE, transition_bars=8)
    env = tr.build_envelope("filter_sweep", frames, 512, 124.0, SAMPLE_RATE)
    assert np.all(env[:, tr.FROM_MID] == 1.0)
    p = tr.TransitionParams(length_bars=16, curve="equal_power", low_swap_bar=8)
    frames = tr.transition_frames(124.0, SAMPLE_RATE, transition_bars=16)
    designed = tr.build_envelope_from_params(p, frames, 512, 124.0, SAMPLE_RATE)
    assert designed[:, tr.FROM_MID].min() < 0.75, "a 16-bar design is long enough"
