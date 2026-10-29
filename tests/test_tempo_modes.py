"""Phase 7c tempo modes: ride, hold, home, curve (the `tempo` command)."""

from __future__ import annotations

import pytest

from djai import cli
from djai.deck import SAMPLE_RATE
from tests.test_phase5_tempo_journey import build_session


@pytest.fixture
def s(tmp_path, monkeypatch):
    session = build_session(tmp_path, monkeypatch, [128, 140])
    yield session
    session.shutdown()


def test_ride_is_the_default(s):
    assert s.tempo_mode == "ride"
    assert "riding" in cli.handle_override(s, "tempo").lower()


def test_hold_locks_the_clock_and_ride_frees_it(s):
    reply = cli.handle_override(s, "tempo hold")
    assert s.tempo_mode == "hold" and s.master_tempo_locked and "Holding" in reply
    assert "Holding" in cli.handle_override(s, "tempo")
    cli.handle_override(s, "tempo ride")
    assert s.tempo_mode == "ride" and not s.master_tempo_locked


def test_hold_skips_the_glide_after_a_hand_over(s, monkeypatch):
    called = []
    monkeypatch.setattr(s.scheduler, "submit", lambda cmd: called.append(cmd))
    cli.handle_override(s, "tempo hold")
    s._schedule_master_glide(s.live_deck)
    assert not [c for c in called if getattr(c, "origin", "") == "master_glide"]


def test_home_is_the_old_target_and_clears_a_hold(s):
    cli.handle_override(s, "tempo hold")
    cli.handle_override(s, "tempo home 126")
    assert s.tempo_mode == "home" and s.tempo_target == 126.0 and not s.master_tempo_locked
    cli.handle_override(s, "tempo 124")
    assert s.tempo_target == 124.0, "the bare number still works"


def test_a_curve_walks_the_target_and_ends_as_home(s, monkeypatch):
    reply = cli.handle_override(s, "tempo curve 124 128 10")
    assert s.tempo_mode == "curve" and s.tempo_target == 124.0 and "124 -> 128" in reply
    start = s.engine.frames_played
    monkeypatch.setattr(type(s.engine), "frames_played", property(lambda e: start + 5 * 60 * SAMPLE_RATE),
                        raising=False)
    s._advance_tempo_curve()
    assert s.tempo_target == pytest.approx(126.0)
    monkeypatch.setattr(type(s.engine), "frames_played", property(lambda e: start + 11 * 60 * SAMPLE_RATE),
                        raising=False)
    s._advance_tempo_curve()
    assert s.tempo_target == 128.0 and s.tempo_mode == "home"


def test_a_curve_from_where_the_set_is(s):
    now = s.engine.master_bpm
    cli.handle_override(s, "tempo curve 130 30")
    assert s.tempo_curve[:2] == (pytest.approx(now), 130.0)


def test_bad_curves_are_refused(s):
    assert "Say `tempo curve" in cli.handle_override(s, "tempo curve fast")
    assert "outside 60-200" in cli.handle_override(s, "tempo curve 124 400 10")
    assert "1-600 minutes" in cli.handle_override(s, "tempo curve 124 128 0")
    assert s.tempo_mode == "ride"


def test_the_booth_sees_the_mode(s):
    from djai.ui_server import UIServer

    ui = UIServer(s, intent_engine=None)
    cli.handle_override(s, "tempo curve 124 128 10")
    tempo = ui.state()["tempo"]
    assert tempo == {"mode": "curve", "target": 124.0, "curve": [124.0, 128.0]}
