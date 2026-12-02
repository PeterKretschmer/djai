"""djai-perform Phase 3: a section extended by whole phrases, on the grid."""

from __future__ import annotations

import numpy as np

from djai import phrase
from djai.deck import SAMPLE_RATE
from tests.test_cue_regression import events
from tests.test_engine import drive
from tests.test_integration import session  # noqa: F401 - a fixture

BLOCK = 512


def _play(s, blocks):
    deck = s.engine.deck(s.live_deck)
    pos, out = [], []
    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    for _ in range(blocks):
        s.scheduler.tick(s.engine.frames_played)
        s.engine.callback(buf, BLOCK, None, None)
        out.append(buf.copy())
        pos.append(float(deck.position))
    return np.asarray(pos), np.concatenate(out)


def _setup(s, section_bars=(40, 56), at_bar=50.0):
    deck = s.engine.deck(s.live_deck)
    a = deck.track.analysis
    a.sections = [{"label": "breakdown", "start_bar": section_bars[0], "end_bar": section_bars[1]}]
    deck.position = float(phrase.frame_at_bar(a, at_bar))
    drive(s.engine, 2, BLOCK)
    return deck, a


def test_a_section_plays_its_last_phrase_again_on_the_grid(session):
    deck, a = _setup(session)
    msg = session.extend_section(session.live_deck, 2, origin="test")
    assert "extended by 2 phrase" in msg, msg
    bar = 4 * a.beat_period * SAMPLE_RATE
    blocks = int((6 + 2 * 8 + 2) * bar / BLOCK)
    pos, audio = _play(session, blocks)
    steps = np.diff(pos)
    jumps = np.nonzero(steps < -bar)[0]
    assert len(jumps) == 2
    end = float(phrase.frame_at_bar(a, 56))
    for j in jumps:
        # Each jump goes back exactly one phrase (8 bars), at the section's end.
        assert abs(steps[j] + 8 * bar) < BLOCK * 2
        assert abs(pos[j] - end) < BLOCK * 2
    # After the extension the track plays on past the section as written.
    assert pos[-1] > end
    assert events(session, "section_extended")


def test_an_extension_waits_out_the_autopilot(session):
    _setup(session)
    session.extend_section(session.live_deck, 1, origin="test")
    assert session._extending_until > session.engine.frames_played


def test_refusals(session):
    _deck, _a = _setup(session)
    assert session.extend_section(session.live_deck, 5).startswith("Refused")
    assert session.extend_section(session.live_deck, 0).startswith("Refused")
    session._transition_armed = True
    try:
        assert session.extend_section(session.live_deck, 1).startswith("Refused")
    finally:
        session._transition_armed = False


def test_a_sung_phrase_is_never_played_again(session):
    """2026-11-26: Animals' and Turn All the Lights On's breakdowns replayed
    their last 8 bars mid-verse, twice each, and the room heard a skip."""
    deck, a = _setup(session)
    a.vocal_bars = [[52.0, 56.0]]
    msg = session.extend_section(session.live_deck, 2, origin="test")
    assert msg.startswith("Refused") and "sung" in msg
    assert not session.scheduler.pending() and not events(session, "section_extended")
    a.vocal_bars = [[40.0, 48.0]]  # sung earlier in the section: its last 8 bars are not
    assert "extended by 2 phrase" in session.extend_section(session.live_deck, 2, origin="test")
