"""Deck B's voice comes back at the start of the sung line, after the breath (round 4, #11)."""

from __future__ import annotations

import types

import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE

BAR_S = 2.0
HOP = cli.Session.LINE_BREATH_HOP_S


def _session(monkeypatch, words, breaths):
    """Words as given; the vocals stem at -16 dB except -24 dB in each breath (s0, s1)."""
    def levels(tid, cache, bounds):
        out = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            mid = (a + b) / 2 / SAMPLE_RATE
            out.append(-24.0 if any(s0 <= mid < s1 for s0, s1 in breaths) else -16.0)
        return out

    monkeypatch.setattr(cli.stems_mod, "words", lambda tid, cache: words)
    monkeypatch.setattr(cli.stems_mod, "vocal_levels", levels)
    fake = types.SimpleNamespace(cache_dir=None, **{k: getattr(cli.Session, k) for k in (
        "LINE_BREATH_DB", "LINE_BREATH_HOP_S", "LINE_BREATH_LOOK_S", "LINE_END_GAP_S",
        "VOICE_LEAD_S", "WORD_MARGIN_S", "WORD_GAP_MIN_S")})
    fake._word_across = lambda ws, frame: cli.Session._word_across(fake, ws, frame)
    fake._line_start_before = lambda b, f, bar: cli.Session._line_start_before(fake, b, f, bar)
    fake._breath_line_start = lambda b, ws, lo, hi: cli.Session._breath_line_start(fake, b, ws, lo, hi)
    fake._word_gap_near = lambda b, f, w: cli.Session._word_gap_near(fake, b, f, w)
    return fake


# I'm Good's shape: a singer who never pauses, a word every 0.4 s, and a
# breath before "baby" at 9.92-9.97 s that starts the line.
WORDS = [{"s": round(5.0 + 0.4 * k, 2), "e": round(5.0 + 0.4 * k + 0.35, 2), "w": "la"} for k in range(25)]
WORDS[12] = {"s": 9.97, "e": 10.3, "w": "baby"}


def test_a_return_mid_line_goes_back_to_the_breath_before_the_line(monkeypatch):
    fake = _session(monkeypatch, WORDS, [(9.90, 9.96)])
    b = types.SimpleNamespace(track_id="b")
    back = cli.Session._voice_back(fake, b, 10.45 * SAMPLE_RATE, BAR_S * SAMPLE_RATE, 0.0)
    assert back / SAMPLE_RATE == pytest.approx(9.97 - cli.Session.VOICE_LEAD_S, abs=1e-6)


def test_no_breath_that_deep_keeps_the_gap_between_words(monkeypatch):
    fake = _session(monkeypatch, WORDS, [])
    b = types.SimpleNamespace(track_id="b")
    frame = 10.45 * SAMPLE_RATE
    assert cli.Session._voice_back(fake, b, frame, BAR_S * SAMPLE_RATE, 0.0) == pytest.approx(
        cli.Session._word_gap_near(fake, b, frame, BAR_S * SAMPLE_RATE / 2))


def test_a_return_after_a_pause_is_already_at_a_line_start(monkeypatch):
    words = [{"s": 5.0, "e": 5.4, "w": "la"}, {"s": 8.0, "e": 8.4, "w": "baby"}]
    fake = _session(monkeypatch, words, [(7.0, 7.9)])
    b = types.SimpleNamespace(track_id="b")
    assert cli.Session._line_start_before(fake, b, 7.95 * SAMPLE_RATE, BAR_S * SAMPLE_RATE) is None


def test_never_before_deck_b_enters(monkeypatch):
    fake = _session(monkeypatch, WORDS, [(9.90, 9.96)])
    b = types.SimpleNamespace(track_id="b")
    frame = 10.45 * SAMPLE_RATE
    back = cli.Session._voice_back(fake, b, frame, BAR_S * SAMPLE_RATE, 10.2 * SAMPLE_RATE)
    assert back == pytest.approx(cli.Session._word_gap_near(fake, b, frame, BAR_S * SAMPLE_RATE / 2)), \
        "the line start before deck B's entry is not taken; the old rule answers"


def test_the_flag_turns_it_off(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_VOICE_AT_LINE_START", False)
    fake = _session(monkeypatch, WORDS, [(9.90, 9.96)])
    b = types.SimpleNamespace(track_id="b")
    assert cli.Session._line_start_before(fake, b, 10.45 * SAMPLE_RATE, BAR_S * SAMPLE_RATE) is None


def test_a_voice_back_at_a_drop_mid_line_waits_for_the_next_line(monkeypatch):
    """Round 10 (#11): back on the drop mid-line ("...yeah, I'm feeling
    alright"), it cannot go earlier, so it goes to the next breath ("Baby")."""
    words = [{"s": round(5.0 + 0.4 * k, 2), "e": round(5.35 + 0.4 * k, 2), "w": "la"} for k in range(25)]
    fake = _session(monkeypatch, words, [(10.52, 10.58)])          # the breath before 10.6
    b = types.SimpleNamespace(track_id="b")
    back = cli.Session._line_start_after(fake, b, 9.9 * SAMPLE_RATE, BAR_S * SAMPLE_RATE)
    assert back / SAMPLE_RATE == pytest.approx(10.6 - cli.Session.VOICE_LEAD_S, abs=1e-6)
    gapped = [{"s": 5.0, "e": 5.4, "w": "la"}, {"s": 11.0, "e": 11.4, "w": "baby"}]
    fake = _session(monkeypatch, gapped, [(10.9, 10.98)])
    assert cli.Session._line_start_after(fake, b, 9.9 * SAMPLE_RATE, BAR_S * SAMPLE_RATE) is None, \
        "not inside a line: comes back where planned"
