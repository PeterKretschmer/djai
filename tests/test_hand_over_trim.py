"""The hand-over trim: deck B's drop meets the one it replaces (round 11, #11)."""

from __future__ import annotations

import tracemalloc
import types

import numpy as np
import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE, Deck, LoadedTrack
from tests.test_deck import make_track

BLOCK = 512


def _playing(track=None):
    d = Deck("b")
    d.attach(track or make_track())
    d.playing = True
    d.set_gain(1.0, immediate=True)
    return d


def _level(d, blocks=8):
    return float(np.sqrt(np.mean(np.concatenate([d.read(BLOCK)[:, 0].copy() for _ in range(blocks)]) ** 2)))


def test_the_trim_lifts_the_deck_and_eases_back():
    plain, lifted = _playing(), _playing()
    base = _level(plain)
    lifted.set_trim(10 ** (3.0 / 20.0))
    assert _level(lifted) / base == pytest.approx(10 ** (3.0 / 20.0), rel=1e-3)
    lifted.set_trim(1.0, frames=8 * BLOCK)
    for _ in range(4):
        lifted.read(BLOCK)
    assert 1.0 < lifted.trim < 10 ** (3.0 / 20.0), "on its way back"
    for _ in range(4):
        lifted.read(BLOCK)
    assert lifted.trim == pytest.approx(1.0)


def test_a_new_record_starts_at_its_own_level():
    d = _playing()
    d.set_trim(1.4, frames=100 * BLOCK)
    d.attach(make_track())
    assert d.trim == 1.0 and d._trim_left == 0


def test_the_same_record_recued_keeps_its_trim():
    track = make_track()
    d = _playing(track)
    d.set_trim(1.4)
    d.attach(track, start_frame=1000)
    assert d.trim == 1.4


def test_a_trim_ramp_allocates_nothing_in_the_callback():
    d = _playing()
    d.set_trim(1.3, frames=64 * BLOCK)
    for _ in range(4):
        d.read(BLOCK)
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    for _ in range(32):
        d.read(BLOCK)
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    grown = sum(s.size_diff for s in after.compare_to(before, "filename")
                if "deck.py" in str(s.traceback) and s.size_diff > 0)
    assert grown < 4096


def _trim_db(monkeypatch, a_level, b_level):
    """deck A at ``a_level`` dB RMS, deck B at ``b_level``, one bar a second."""
    def track(db):
        n = SAMPLE_RATE * 40
        amp = np.float32(np.sqrt(2.0) * 10 ** (db / 20.0))
        sig = amp * np.sin(2 * np.pi * 220.0 * np.arange(n) / SAMPLE_RATE).astype(np.float32)
        an = types.SimpleNamespace(beat_period=0.25)
        return LoadedTrack(analysis=an, audio=np.stack([sig, sig], axis=1))

    monkeypatch.setattr(cli.phrase, "bar_at_frame", lambda a, f: f / SAMPLE_RATE)
    monkeypatch.setattr(cli.phrase, "frame_at_bar", lambda a, bar: bar * SAMPLE_RATE)
    fake = types.SimpleNamespace(**{k: getattr(cli.Session, k) for k in (
        "TRIM_MAX_DB", "TRIM_MIN_DB", "TRIM_MEASURE_BARS")})
    # Stems: deck B's "instrumental" is the same tone 6 dB down.
    fake._mix_window = lambda t, mix, lo, hi: t.audio[lo:hi] * (0.5 if mix == "instrumental" else 1.0)
    return cli.Session._hand_over_trim_db(fake, track(a_level), 0.0, 8.0, track(b_level), 0.0, 1.0,
                                          moves=MOVES, decks=("a", "b"))


MOVES: list = []


def test_the_trim_is_the_gap_between_the_two_drops(monkeypatch):
    assert _trim_db(monkeypatch, -15.0, -17.5) == pytest.approx(2.5, abs=0.05)
    assert _trim_db(monkeypatch, -15.0, -21.0) == pytest.approx(3.0), "at most 3 dB"
    assert _trim_db(monkeypatch, -15.0, -15.5) == 0.0, "under 1 dB: left alone"
    assert _trim_db(monkeypatch, -18.0, -15.0) == 0.0, "never turned down"
    monkeypatch.setattr(config, "TRANSITION_HAND_OVER_TRIM", False)
    assert _trim_db(monkeypatch, -15.0, -17.5) == 0.0


def test_the_trim_hears_deck_b_as_played(monkeypatch):
    """Round 12: deck B on its instrumental (6 dB under here) for the first 2 of
    the 4 bars after the hand-over is quieter than its full track says."""
    MOVES[:] = [{"deck": "b", "mix": "instrumental", "deck_frame": 0.0},
                {"deck": "b", "mix": "original", "deck_frame": 10.0 * SAMPLE_RATE}]
    try:
        # Full: -15 vs -16 is 1 dB; as heard (half the window 6 dB down) about 3.
        assert _trim_db(monkeypatch, -15.0, -16.0) > 2.5
    finally:
        MOVES.clear()


def test_a_return_to_the_master_on_the_hand_over_counts_as_the_master(monkeypatch):
    """Round 12 (#2): Animals went back to its master on the hand-over frame
    plus a fraction; the window cut at the whole frame read it as still on its
    instrumental and lifted it 2.3 dB over Wild Ones."""
    MOVES[:] = [{"deck": "b", "mix": "instrumental", "deck_frame": -100.0},
                {"deck": "b", "mix": "original", "deck_frame": 0.4}]
    try:
        assert _trim_db(monkeypatch, -15.0, -15.0) == 0.0
    finally:
        MOVES.clear()


def test_a_calmer_incoming_track_is_measured_by_intensity(monkeypatch):
    a = types.SimpleNamespace(intensity=0.433)
    b = types.SimpleNamespace(intensity=0.328)
    assert cli.Session._calmer_by(a, b) == pytest.approx(0.105)
    assert cli.Session._calmer_by(a, types.SimpleNamespace(intensity=None)) is None
    monkeypatch.setattr(config, "TRANSITION_COOL_DOWN", False)
    assert cli.Session._calmer_by(a, b) is None
