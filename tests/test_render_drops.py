"""Offline renders line up the drops for drop_swap and double_drop (to-do 4.1)."""

from __future__ import annotations

import pytest

from djai import analysis, cli, config, phrase
from djai.deck import SAMPLE_RATE
from djai.render import render_transition
from tests import synth

DROP_A_BAR, DROP_B_BAR = 32.0, 24.0


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    folder = tmp_path_factory.mktemp("droptracks")
    synth.render_track(folder / "a.wav", bpm=126.0, root="A", minor=True, bars=112, seed=1)
    synth.render_track(folder / "b.wav", bpm=128.0, root="E", minor=True, bars=112, seed=2)
    a, b = analysis.analyze_file(folder / "a.wav"), analysis.analyze_file(folder / "b.wav")
    for t, bar in ((a, DROP_A_BAR), (b, DROP_B_BAR)):
        seconds = phrase.frame_at_bar(t, bar) / SAMPLE_RATE
        t.hot_cues = [analysis.make_hot_cue(5, seconds, "drop")]
        t.sections, t.beat_rms = [], []   # the cue is the only drop, unmeasured
    return a, b


def _drop_bars(result, a, b):
    p = result.placement
    a_bar = phrase.bar_at_frame(a, p["start_s"] * SAMPLE_RATE)
    b_bar = phrase.bar_at_frame(b, p["in_entry_s"] * SAMPLE_RATE)
    return a_bar, b_bar


def test_drop_swap_lands_both_drops_at_the_end_of_the_window(pair, tmp_path):
    a, b = pair
    result = render_transition(a, b, tmp_path / "ds", style="drop_swap", key_lock=False)
    assert result.drop_aligned
    # The 4-bar preset gets the live path's 8-bar minimum run-up.
    assert result.bars == cli.Session.DROP_LEAD_MIN_BARS
    a_bar, b_bar = _drop_bars(result, a, b)
    assert a_bar + result.bars == pytest.approx(DROP_A_BAR, abs=0.01)
    assert b_bar + result.bars == pytest.approx(DROP_B_BAR, abs=0.01)


def test_double_drop_starts_on_both_drops(pair, tmp_path):
    a, b = pair
    result = render_transition(a, b, tmp_path / "dd", style="double_drop", key_lock=False)
    assert result.drop_aligned
    a_bar, b_bar = _drop_bars(result, a, b)
    assert a_bar == pytest.approx(DROP_A_BAR, abs=0.01)
    assert b_bar == pytest.approx(DROP_B_BAR, abs=0.01)


def test_the_flag_restores_phrase_placement(pair, tmp_path, monkeypatch):
    a, b = pair
    monkeypatch.setattr(config, "RENDER_ALIGN_DROPS", False)
    result = render_transition(a, b, tmp_path / "old", style="drop_swap", key_lock=False)
    assert not result.drop_aligned
    assert _drop_bars(result, a, b)[0] == pytest.approx(4.0, abs=0.01)


def test_an_explicit_placement_is_never_moved(pair, tmp_path):
    a, b = pair
    at = phrase.frame_at_bar(a, 8.0)
    result = render_transition(a, b, tmp_path / "fixed", style="double_drop", key_lock=False,
                               transition_at_frame_a=at, entry_frame_b=b.first_downbeat * SAMPLE_RATE)
    assert not result.drop_aligned
    assert _drop_bars(result, a, b)[0] == pytest.approx(8.0, abs=0.01)


def test_no_drop_on_the_incoming_track_renders_on_a_phrase(pair, tmp_path):
    a, b = pair
    cues = b.hot_cues
    b.hot_cues = []
    try:
        result = render_transition(a, b, tmp_path / "none", style="drop_swap", key_lock=False)
    finally:
        b.hot_cues = cues
    assert not result.drop_aligned
