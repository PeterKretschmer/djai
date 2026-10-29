"""Phase 7c: deck B whose entry brings nothing enters so its hook is the hand-over."""

from __future__ import annotations

import types

import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE

BAR_S = 2.0


@pytest.fixture
def bars(monkeypatch):
    monkeypatch.setattr(cli.phrase, "bar_at_frame", lambda t, f: f / SAMPLE_RATE / BAR_S)
    monkeypatch.setattr(cli.phrase, "frame_at_bar", lambda t, bar: bar * BAR_S * SAMPLE_RATE)


def _track(hooks, vocals=(), drops=()):
    return types.SimpleNamespace(
        vocal_cues={"hook_bars": [h * BAR_S for h in hooks]},
        sections=[{"start_bar": d, "label": "drop"} for d in drops],
        has_vocals_between=lambda a, b: [(s, e) for s, e in vocals if e > a and s < b],
    )


def _hook(track, entry_bar=0.0, bars=16.0):
    fake = types.SimpleNamespace(HOOK_SKIP_MAX_BARS=cli.Session.HOOK_SKIP_MAX_BARS,
                                 HOOK_LOOK_AFTER_BARS=cli.Session.HOOK_LOOK_AFTER_BARS)
    got = cli.Session._hook_entry_frame(fake, track, entry_bar * BAR_S * SAMPLE_RATE, bars)
    return None if got is None else got / SAMPLE_RATE / BAR_S


def test_an_entry_into_more_intro_moves_so_the_hook_is_the_hand_over(bars):
    # Nothing sung and no drop until bar 40; the hook at 40 lands on a 16-bar
    # blend's hand-over if deck B enters at 24.
    assert _hook(_track(hooks=[40, 72], vocals=[(40, 60)], drops=[56])) == pytest.approx(24.0)


def test_an_entry_with_a_voice_or_a_drop_stays(bars):
    assert _hook(_track(hooks=[40], vocals=[(10, 30)])) is None
    assert _hook(_track(hooks=[40], drops=[16])) is None


def test_never_more_than_32_bars_of_intro_skipped(bars):
    assert _hook(_track(hooks=[60], vocals=[(60, 80)])) is None


def test_the_flag_and_no_hooks(bars, monkeypatch):
    assert _hook(_track(hooks=[])) is None
    monkeypatch.setattr(config, "TRANSITION_HOOK_ENTRY", False)
    assert _hook(_track(hooks=[40], vocals=[(40, 60)])) is None
