"""djai-perform Phase 5: segments, one aggression, taste, tension."""

from __future__ import annotations

from djai import config, narrative, planner
from tests.test_integration import make_analysis, session  # noqa: F401 - a fixture


def test_the_segments_run_in_order_and_ramp():
    assert narrative.segment_at(0)[0] == "warmup"
    assert narrative.segment_at(16)[0] == "rise"
    assert narrative.segment_at(35)[0] == "peak"
    assert narrative.segment_at(55)[0] == "cooldown"
    assert narrative.segment_at(999) == ("cooldown", 1.0)
    assert narrative.segment_target("warmup", 1.0) > narrative.segment_target("warmup", 0.0)


def test_one_aggression_per_persona_replaces_the_mode_and_risk_knobs():
    for p in planner.PERSONAS.values():
        assert 0.0 <= p.aggression <= 1.0
    assert planner.PERSONAS["guetta"].mode == "showy"
    assert planner.PERSONAS["warmup"].mode == "invisible"
    assert planner.PERSONAS["hype"].risk_per_30 == 2.0
    assert planner.PERSONAS["default"].risk_per_30 == 1.0


def test_the_segment_and_the_operator_nudge_aggression_within_bounds(session):
    base = planner.PERSONAS["default"].aggression
    assert narrative.aggression(base, "peak") > narrative.aggression(base, "warmup")
    for _ in range(10):
        session.nudge_aggression(+1.0)
    assert session.aggression_nudge == config.AGGRESSION_SPAN
    assert abs(session.aggression() - base) <= config.AGGRESSION_SPAN + 1e-9


def _track(labels):
    t = make_analysis("t", 128.0, "8A", 0.5, "t.wav")
    t.sections = [{"label": lab, "start_bar": s, "end_bar": e} for lab, s, e in labels]
    return t


def test_tension_moves_hold_breathe_and_release():
    a = _track([("build", 0, 16), ("breakdown", 16, 32), ("drop", 32, 48)])
    hold = narrative.tension_move("rise", 0.6, a, 20.0, None, set())
    assert hold is not None and hold.kind == "hold" and hold.phrases == 1 and hold.reason
    breathe = narrative.tension_move("cooldown", 0.3, a, 20.0, None, set())
    assert breathe is not None and breathe.kind == "breathe"
    assert narrative.tension_move("rise", 0.6, a, 20.0, None, {"hold"}) is None
    last = _track([("drop", 0, 32), ("outro", 32, 48)])
    last.mix_out_bar = 48.0
    cut = narrative.tension_move("peak", 0.8, last, 10.0, None, set())
    assert cut is not None and cut.kind == "early_cut" and cut.section["end_bar"] == 32
    last.mix_out_bar = 36.0  # the outro is too short to be worth leaving early
    assert narrative.tension_move("peak", 0.8, last, 10.0, None, set()) is None


def test_persona_taste_tilts_families():
    w = narrative.family_weights("hype", {"acapella": 1.0})
    assert w["acapella"] > 1.0
    assert narrative.family_weights("default", {}) == {}


def test_key_shift_tier_two_only_where_the_vocals_passed(session, tmp_path, monkeypatch):
    session._two_ok = {"x"}
    assert session._keyshift_two_ok() == {"x"}
    monkeypatch.setattr(config, "KEY_SHIFT_TIER2", False)
    assert session._keyshift_two_ok() == set()


def test_the_narrative_leaves_an_operator_hand_over_alone(session):
    from djai import phrase
    from tests.test_cue_regression import events
    from tests.test_engine import drive

    live = session.engine.deck(session.live_deck)
    a = live.track.analysis
    a.sections = [{"label": "breakdown", "start_bar": 40, "end_bar": 56}]
    live.position = float(phrase.frame_at_bar(a, 44.0))
    drive(session.engine, 2)
    session.transition_style = "drop_swap"         # the operator named a style
    session._tension_tick(live)
    assert not events(session, "section_extended")
    session.transition_style = "auto"
    session._tension_tick(live)                     # warmup: the breakdown breathes
    assert events(session, "section_extended")
