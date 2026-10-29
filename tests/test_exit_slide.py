"""A short exit slides to deck A's next pause between words (round 3, T5: #9)."""

from __future__ import annotations

import types

import numpy as np

from djai import cli, config
from djai import transition as tr
from djai.deck import SAMPLE_RATE

BPM, BARS = 120.0, 8.0
BAR_S = 4 * 60.0 / BPM          # 2 s
START_S = 100.0


def _slide(monkeypatch, words, mix_out_s=400.0, cut_bar=6.0):
    env = np.ones((80, tr.N_COLS), dtype=np.float32)
    env[int(cut_bar / BARS * 80):, tr.FROM_GAIN] = 0.2           # deck A's cut-out at cut_bar
    fake = types.SimpleNamespace(cache_dir=None, EXIT_SLIDE_MAX_BARS=3, WORD_MARGIN_S=0.05,
                                 _envelope_for=lambda p, f, b: env)
    fake._word_across = lambda ws, frame: cli.Session._word_across(fake, ws, frame)
    monkeypatch.setattr(cli.stems_mod, "words", lambda tid, cache: words)
    a = types.SimpleNamespace(track_id="a", bpm=BPM, mix_out=mix_out_s)
    frames = int(BARS * BAR_S * SAMPLE_RATE)
    return cli.Session._slide_to_pause(fake, a, START_S * SAMPLE_RATE, BARS, None, frames, BPM)


def _singing(until_s):
    cut = START_S + 6 * BAR_S                                     # 112 s
    out, t = [], cut - 0.8          # words 0.45 s long every 0.5 s: the cut lands mid-word
    while t < until_s:
        out.append({"s": t, "e": t + 0.45, "w": "la"})
        t += 0.5
    return out


def test_an_exit_mid_word_slides_to_the_first_bar_between_words(monkeypatch):
    # Words every half second up to 117.5 s: bars +1 (114 s) and +2 (116 s) are
    # mid-word; +3 (118 s) is clear.
    assert _slide(monkeypatch, _singing(117.5)) == 3


def test_no_slide_between_words_without_words_or_without_room(monkeypatch):
    assert _slide(monkeypatch, _singing(111.0)) == 0, "already between words"
    assert _slide(monkeypatch, []) == 0, "no trusted words"
    assert _slide(monkeypatch, _singing(117.5), mix_out_s=118.0) == 0, "no room before mix-out"
    assert _slide(monkeypatch, _singing(130.0)) == 0, "no gap within 3 bars"


def test_the_flag_turns_the_slide_off(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_EXIT_ON_PAUSE", False)
    assert _slide(monkeypatch, _singing(117.5)) == 0
