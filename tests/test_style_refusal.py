"""djai-perform P1.3: a forced style that cannot execute plays a stated
alternative and says so, in the log and on screen. Never silently."""

from __future__ import annotations

from djai import transition as tr
from djai.deck import SAMPLE_RATE
from tests.test_cue_regression import events
from tests.test_engine import drive
from tests.test_integration import session  # noqa: F401 - a fixture


def _arm(s):
    live = s.engine.deck(s.live_deck)
    lead = s.autopilot_lead_seconds()
    live.position = float(live.track.n_frames - int((lead - 5) * SAMPLE_RATE))
    drive(s.engine, 2)
    s._autopilot_tick()
    drive(s.engine, 2)
    s._autopilot_tick()


def _notices(s):
    out = []
    while not s._notices.empty():
        out.append(s._notices.get_nowait())
    return out


def test_a_drop_swap_with_no_drops_plays_the_stated_alternative(session):
    session.transition_style = "drop_swap"
    _arm(session)
    armed = events(session, "transition_armed")
    assert armed
    assert armed[-1]["transition_style"] == tr.DROP_STYLE_ALTERNATIVE
    refused = events(session, "style_refused")
    assert refused and refused[-1]["requested"] == "drop_swap"
    assert "drops" in refused[-1]["reason"]
    assert any(n.startswith("[style] drop_swap cannot play here") for n in _notices(session))


def test_a_forced_style_that_plays_logs_no_refusal(session):
    session.transition_style = "echo_out"
    _arm(session)
    assert events(session, "transition_armed")[-1]["transition_style"] == "echo_out"
    assert not events(session, "style_refused")
