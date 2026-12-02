"""djai-perform Phase 4: performed transitions."""

from __future__ import annotations

from djai import config, phrase
from djai import transition as tr
from tests.test_cue_regression import events
from tests.test_integration import session  # noqa: F401 - a fixture


def test_an_acapella_is_offered_only_with_clean_vocal_lines():
    clean = tr.PairContext(vocal_gap=True, vocal_confidence=1.0)
    murky = tr.PairContext(vocal_gap=True, vocal_confidence=0.5)
    assert tr._family_fit("acapella", clean)[0] > 0
    assert tr._family_fit("acapella", murky)[0] <= -9
    names = {tr.generate_transition(murky, "showy", s).params.name for s in range(20)}
    assert "gen_acapella" not in names
    assert "gen_acapella" in tr.VOCAL_LAYER_STYLES


def test_a_showy_move_lands_on_phrase_lines(session):
    a = session.engine.deck(session.live_deck).track.analysis
    b = session.crate[1]
    a.sections = [{"label": "drop", "start_bar": 32, "end_bar": 64}]
    b.sections = [{"label": "drop", "start_bar": 16, "end_bar": 48}]
    plan = phrase.TransitionPlan(start_frame=int(phrase.frame_at_bar(a, 30.0)), bars=4.0,
                                 entry_frame_b=int(phrase.frame_at_bar(b, 9.0)))
    moved = session._align_showy(a, b, plan, 4.0, plan.entry_frame_b)
    assert moved is not None
    new_plan, entry, note = moved
    exit_a = phrase.bar_at_frame(a, new_plan.start_frame) + 4.0
    land_b = phrase.bar_at_frame(b, entry) + 4.0
    lines_a, lines_b = session._phrase_lines(a), session._phrase_lines(b)
    assert any(abs(x - exit_a) < 0.05 for x in lines_a), note
    assert any(abs(x - land_b) < 0.05 for x in lines_b), note
    assert exit_a <= 34.0 + 1e-6  # deck A only ever moves earlier


def test_showiness_needs_a_confident_landing(session, monkeypatch):
    monkeypatch.setattr(session, "_mode_for", lambda delta: "showy")
    monkeypatch.setattr(type(session), "_landing_confidence", staticmethod(lambda b: 0.1))
    choice = tr.TransitionChoice(style="bass_swap", rule="test", entry="mix_in",
                                 hot_cue_index=None)
    params, _source, note = session._generated_or(tr.preset_params("bass_swap"), choice,
                                                  session.crate[1], 0.0, "test")
    assert "showy gated" in note
    assert tr.FAMILIES.get(params.name[4:]) == "invisible"
    assert events(session, "showy_gated")
    assert config.SHOWY_MIN_CONFIDENCE > 0.1
