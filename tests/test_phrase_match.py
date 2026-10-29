"""The two decks' phrases line up by default (round 4)."""

from __future__ import annotations

import types

import pytest

from djai import phrase


def _track(*starts):
    return types.SimpleNamespace(sections=[{"start_bar": s, "label": "x"} for s in (0, *starts)])


def test_the_phase_is_the_section_in_force():
    body_talk = _track(4, 36, 52, 80, 88, 100)
    assert phrase.phrase_phase(body_talk, 20) == 4, "its breakdown starts on bar 4"
    assert phrase.phrase_phase(body_talk, 84) == 0
    there_she_goes = _track(4, 12, 32, 45, 60)
    assert phrase.phrase_phase(there_she_goes, 32) == 0, "#6: blended from its bar-32 breakdown"
    assert phrase.phrase_phase(_track(8, 40, 56), 2) == 0
    assert phrase.phrase_phase(types.SimpleNamespace(sections=[]), 50) == 0
    without_you = _track(8, 32, 40, 52, 86, 100)
    assert phrase.phrase_phase(without_you, 80) == 0, "#12: 52 and 86 disagree, so no evidence"


@pytest.fixture
def bars(monkeypatch):
    # One frame per bar, so frames read as bar numbers.
    monkeypatch.setattr(phrase, "bar_at_frame", lambda analysis, frame: float(frame))


@pytest.mark.parametrize("start_a, entry_b, phases, expect", [
    (88, 2, (0, 0), -2),     # #1: Rock My Body entered 2 bars off its phrase
    (88, 0, (0, 0), 0),
    (80, 20, (0, 4), 0),     # #12: Body Talk's phrases run on 4
    (80, 16, (0, 4), 4),
    (81, 44, (0, 0), -3),
    (88, 2.5, (0, 0), 0),    # off a bar line: nothing to match
])
def test_the_offset_moves_deck_b_onto_deck_a_s_phrase(bars, monkeypatch, start_a, entry_b, phases, expect):
    a, b = types.SimpleNamespace(name="a"), types.SimpleNamespace(name="b")
    monkeypatch.setattr(phrase, "phrase_phase", lambda t, bar: phases[0] if t is a else phases[1])
    off = phrase.phrase_offset_bars(a, start_a, b, entry_b)
    assert off == expect
    if off:
        assert ((start_a - phases[0]) - (entry_b + off - phases[1])) % 8 == 0
