"""A drop-exit blend starts later when deck B's intro is too short (to-do 4.10, #11)."""

from __future__ import annotations

import types

import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE

BAR_S = 2.0          # 120 BPM; frames and bars map one to one through these fakes


@pytest.fixture
def fake(monkeypatch):
    # Off by default since round 2 (the operator still heard #11 mid-line);
    # these tests are about what it does when on.
    monkeypatch.setattr(config, "TRANSITION_VOICE_WAITS_FOR_DROP", True)
    monkeypatch.setattr(cli.phrase, "bar_at_frame", lambda t, f: f / SAMPLE_RATE / BAR_S)
    words = {"b": [{"s": 31.0, "e": 31.5, "w": "yeah"}]}     # deck B sings from bar 15.5
    monkeypatch.setattr(cli.stems_mod, "words", lambda tid, cache: words.get(tid))
    s = types.SimpleNamespace(cache_dir=None, VOICE_WAIT_MAX_BARS=8,
                              stems_ready=lambda t: True,
                              _drop_in_blend=lambda a, start, bars: start + 22)
    a = types.SimpleNamespace(track_id="a", mix_out_bar=70.0)
    b = types.SimpleNamespace(track_id="b")
    return s, a, b, words


def wait(s, a, b, start_bar=32.0, bars=24.0, entry_bar=0.0):
    return cli.Session._wait_for_the_voice(s, a, start_bar * BAR_S * SAMPLE_RATE, bars, b,
                                           entry_bar * BAR_S * SAMPLE_RATE)


def test_rock_my_body_into_im_good_starts_four_bars_later(fake):
    s, a, b, _ = fake
    # Deck A exits at its drop, blend bar 22; deck B sings from bar 15.5.
    assert wait(s, a, b) == 4


def test_nothing_moves_without_a_drop_stems_words_or_room(fake, monkeypatch):
    s, a, b, words = fake
    s._drop_in_blend = lambda a_, start, bars: None
    assert wait(s, a, b) == 0
    s._drop_in_blend = lambda a_, start, bars: start + 22
    s.stems_ready = lambda t: t is not b
    assert wait(s, a, b) == 0
    s.stems_ready = lambda t: True
    words["b"] = []
    assert wait(s, a, b) == 0
    words["b"] = [{"s": 40.0, "e": 40.5, "w": "late"}]       # sings from bar 20: 2 bars short
    assert wait(s, a, b) == 0
    words["b"] = [{"s": 31.0, "e": 31.5, "w": "yeah"}]
    a.mix_out_bar = 58.0                                     # 32 + 4 + 24 > 58
    assert wait(s, a, b) == 0
    a.mix_out_bar = 70.0
    monkeypatch.setattr(config, "TRANSITION_VOICE_WAITS_FOR_DROP", False)
    assert wait(s, a, b) == 0


def test_never_more_than_eight_bars(fake):
    s, a, b, words = fake
    words["b"] = [{"s": 2.0, "e": 2.5, "w": "early"}]        # sings from bar 1
    assert wait(s, a, b, bars=24.0) == 8
