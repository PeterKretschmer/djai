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


def test_section_pair_names_what_a_blend_lays_over_what():
    """Deck A's last drop handed to deck B's intro, 16 bars of blend: B's
    next section (its verse, bar 16) lands on the hand-over; A's outro at
    bar 96 is where A leaves."""
    from types import SimpleNamespace

    from djai import phrase

    a = SimpleNamespace(sections=[{"label": "drop", "start_bar": 64, "end_bar": 96},
                                  {"label": "outro", "start_bar": 96, "end_bar": 112}])
    b = SimpleNamespace(sections=[{"label": "intro", "start_bar": 0, "end_bar": 16},
                                  {"label": "breakdown", "start_bar": 16, "end_bar": 48}])
    got = phrase.section_pair(a, 80.0, b, 0.0, 16.0)
    assert got == {"a": ["drop", "drop"], "b": ["intro", "breakdown"],
                   "a_phrase": ["drop", "drop"], "b_phrase": ["intro", "breakdown"],
                   "a_on_section": True, "b_on_section": True, "b_on_line": True,
                   "b_nearest_bars": 0.0}
    off = phrase.section_pair(a, 80.0, b, 4.0, 16.0)  # B entered 4 bars late
    assert off["b"] == ["intro", "breakdown"] and not off["b_on_section"]
    assert off["b_nearest_bars"] == -4.0


@pytest.mark.parametrize("entry_b, blend, expect", [
    (0, 16, 0),       # its verse at bar 16 already lands on the hand-over
    (4, 16, -4),      # 4 bars late: enter 4 earlier
    (10, 16, None),   # bar 16 is 10 bars back, bar 32 6 on: both out of reach
    (10, 20, 2),      # bar 32 lands 2 bars after the hand-over at 30: enter 2 later
    (20, 16, -4),     # bar 32 is 4 bars before the hand-over at 36
    (2.5, 16, None),  # off a bar line
    (60, 8, None),    # nothing within -8..+4 of bar 68
])
def test_deck_b_s_next_section_is_aimed_at_the_hand_over(bars, entry_b, blend, expect):
    b = _track(16, 32, 48)
    assert phrase.section_offset_bars(b, entry_b, blend) == expect


def test_a_hook_return_is_a_line_to_aim_at(bars):
    """Forever is one "drop" from bar 4 to 132; its hook comes back on 36."""
    b = types.SimpleNamespace(sections=[{"start_bar": 4, "label": "drop"}],
                              vocal_cues={"hook_bars": [36 / phrase.SAMPLE_RATE]})
    assert phrase.section_offset_bars(b, 24, 16) == -4
    assert phrase.section_offset_bars(types.SimpleNamespace(sections=b.sections), 24, 16) is None


def test_a_drop_does_not_hand_over_to_an_intro(bars):
    """Hot In Herre's drop into Rock Your Body (intro 0-12, drop from 12):
    an 8-bar blend from bar 0 hands over 4 bars into the intro."""
    sec = lambda *s: types.SimpleNamespace(sections=[
        {"label": l, "start_bar": a, "end_bar": b} for l, a, b in s])
    a = sec(("drop", 60, 92), ("outro", 92, 100))
    b = sec(("intro", 0, 12), ("drop", 12, 88))
    assert phrase.intro_skip_bars(a, 84, b, 0, 8) == 4
    assert phrase.intro_skip_bars(a, 84, b, 4, 8) is None, "already on the drop"
    assert phrase.intro_skip_bars(a, 84, sec(("intro", 0, 24), ("drop", 24, 88)), 0, 8) is None, \
        "a 16-bar remainder is too long to skip"
    assert phrase.intro_skip_bars(sec(("breakdown", 60, 92)), 84, b, 0, 8) is None, \
        "only a drop: a breakdown into an intro is not on the avoid list"
    assert phrase.section_pair(a, 84, b, 3.99, 8)["b"][1] == "drop", "a hair before bar 12 arrives in the drop"


def _gridded(sections, bars=125):
    """A real analysis (120 BPM, bar 1 at 0 s) carrying ``sections``."""
    from tests.test_integration import make_analysis

    t = make_analysis("t", 120.0, "8A", 0.5, "x.wav")
    object.__setattr__(t, "duration_s", bars * 2.0 + 0.5)
    object.__setattr__(t, "sections", [
        {"label": l, "start_bar": a, "end_bar": b} for l, a, b in sections])
    return t


def test_phrase_lines_follow_the_section_in_force():
    """The booth draws these (2026-11-30): a drop starting on bar 4 phrases on
    4, 12, 20, not on 8 and 16 counted from bar 1 -- the grid the matching
    (phrase_offset_bars) lines the decks up on."""
    dream = _gridded([("intro", 0, 4), ("drop", 4, 20), ("breakdown", 20, 28), ("drop", 28, 52),
                      ("breakdown", 52, 76), ("drop", 76, 116), ("outro", 116, 125)])
    lines = phrase.phrase_lines(dream)
    assert lines[:5] == [0, 4, 12, 20, 28]
    assert 8 not in lines and 16 not in lines
    # Every line is a bar the matching reads as a phrase start, and only those.
    for n in range(0, 126):
        on_grid = (n - phrase.phrase_phase(dream, float(n))) % phrase.ENTRY_PHRASE_BARS == 0
        assert (n in lines) == on_grid, n
    # No sections: the plain count from bar 1.
    assert phrase.phrase_lines(_gridded([], bars=40)) == [0, 8, 16, 24, 32, 40]


def test_the_booth_gets_the_mixing_phrase_lines(tmp_path, monkeypatch):
    """The waveform payload's phrase triangles are phrase_lines, as times."""
    import numpy as np

    from djai import cli, config
    from djai.deck import CHANNELS, LoadedTrack, SAMPLE_RATE
    from djai.ui_server import UIServer
    from tests.test_engine import drive

    t = _gridded([("intro", 0, 4), ("drop", 4, 60), ("outro", 60, 64)], bars=64)
    p = tmp_path / "t.wav"
    p.write_bytes(b"x")
    object.__setattr__(t, "path", str(p))
    tone = np.zeros((int(t.duration_s * SAMPLE_RATE), CHANNELS), dtype=np.float32)
    monkeypatch.setattr(cli, "load_track", lambda a: LoadedTrack(analysis=a, audio=tone))
    monkeypatch.setattr(config, "TIME_STRETCH_ENABLED", False)
    s = cli.Session([t], log_dir=tmp_path / "logs", cache_dir=tmp_path / "cache")
    try:
        assert s.start_first_track(track=t)
        drive(s.engine, 4)
        w = UIServer(s, intent_engine=None, port=0).waveform(s.live_deck)
        assert w["phrases"] == [round(n * 2.0, 3) for n in phrase.phrase_lines(t)]
        assert w["phrases"][:3] == [0.0, 8.0, 24.0], "bar 0, then the drop's bars 4 and 12"
    finally:
        s.shutdown()
