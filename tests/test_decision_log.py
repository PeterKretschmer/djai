"""djai-perform P0.2: every pick and transition logs a decision record --
the candidates weighed with their scores, the choice, the runner-up and one
line saying why -- and the booth's state frame carries the line."""

from __future__ import annotations

from djai import transition as tr
from djai.deck import SAMPLE_RATE
from djai.ui_server import UIServer
from tests.test_engine import drive
from tests.test_cue_regression import events, play_to_outro
from tests.test_integration import session  # noqa: F401 - a fixture


def test_a_generated_transition_carries_the_families_it_weighed():
    ctx = tr.PairContext(energy_delta=0.2, keys_compatible=False, mix_quality=0.7)
    got = tr.generate_transition(ctx, "showy", seed=7)
    assert got is not None
    names = [c[0] for c in got.candidates]
    assert got.params.name in names
    assert len(names) == len(set(names))
    scores = [c[1] for c in got.candidates]
    assert scores == sorted(scores, reverse=True)


def test_a_pick_logs_candidates_runner_up_and_a_reason(session):
    play_to_outro(session, session.live_deck)
    cued = events(session, "track_cued")
    assert cued
    rec = cued[-1]
    assert rec["chosen"] == rec["track"]
    assert rec["candidates"] and all("terms" in c and "score" in c for c in rec["candidates"])
    assert rec["why_line"].startswith(rec["chosen"])
    assert session.pick_why == rec["why_line"]


def test_an_armed_transition_logs_its_decision_and_the_state_frame_shows_it(session):
    live = session.engine.deck(session.live_deck)
    lead = session.autopilot_lead_seconds()
    live.position = float(live.track.n_frames - int((lead - 5) * SAMPLE_RATE))
    drive(session.engine, 2)
    session._autopilot_tick()  # cues
    drive(session.engine, 2)
    session._autopilot_tick()  # arms
    armed = events(session, "transition_armed")
    assert armed
    rec = armed[-1]
    assert rec["chosen"] == rec["transition_style"]
    assert rec["candidates"]
    assert rec["why_line"] and session.transition_why == rec["why_line"]
    frame = UIServer(session).state()
    assert frame["transition"]["why"] == rec["why_line"]
    assert frame["transition"]["pick_why"] == session.pick_why
