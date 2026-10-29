"""Keep/reject verdicts tilt which transition family is generated (to-do 5.3)."""

from __future__ import annotations

from djai import feedback
from djai import transition as tr


def verdict(v, style):
    return {"event": "operator_feedback", "verdict": v, "transition_style": style}


def test_the_family_comes_from_the_logged_style():
    assert feedback.transition_family("gen_echo_out") == "echo_out"
    assert feedback.transition_family("gen_filter_blend+preview") == "filter_blend"
    assert feedback.transition_family("bass_swap") is None, "presets are no family"
    assert feedback.transition_family("gen_nonsense") is None
    assert feedback.transition_family(None) is None


def test_family_weights_step_and_clamp_like_the_critic():
    events = [verdict("worked", "gen_echo_out")] * 3 + [verdict("didnt", "gen_riser")] * 20
    w = feedback.family_weights(events)
    assert w["echo_out"] == 1.0 + 3 * feedback.STEP
    assert w["riser"] == feedback.WEIGHT_RANGE[0], "clamped at the floor"
    # Labels that are not verdicts, and presets, move nothing.
    assert feedback.family_weights([verdict("too_early", "gen_echo_out"),
                                    verdict("worked", "bass_swap")]) == {}


def test_learn_waits_for_enough_verdicts_and_night_is_tighter():
    few = [verdict("didnt", "gen_riser")] * (feedback.MIN_VERDICTS - 1)
    assert feedback.learn(few)["family"] == {}
    many = [verdict("didnt", "gen_riser")] * 12
    assert feedback.learn(many)["family"]["riser"] == feedback.WEIGHT_RANGE[0]
    assert feedback.night_layer(many)["family"]["riser"] == feedback.NIGHT_RANGE[0]


def test_effective_carries_the_family_part():
    stable = {"global": {"family": {"riser": 0.5}}}
    night = {"family": {"riser": 0.5, "echo_out": 2.0}}
    eff = feedback.effective(stable, night)
    assert eff["family"] == {"riser": 0.25, "echo_out": 2.0}


def test_learned_weights_change_which_family_is_generated():
    ctx = tr.PairContext()                       # a plain phrase blend
    reason, allowed = tr.transition_reason(ctx)
    plain = tr.generate_transition(ctx, "auto", seed=1)
    family = plain.params.name[4:]
    # The operator rejected that family every time; another one is chosen.
    tilted = tr.generate_transition(ctx, "auto", seed=1,
                                    family_weights={family: feedback.WEIGHT_RANGE[0]})
    assert tilted.params.name[4:] != family
    # And kept another enough to make it the pick.
    other = next(f for f in allowed if f != family and f in tr.FAMILIES)
    liked = tr.generate_transition(ctx, "auto", seed=1,
                                   family_weights={other: feedback.WEIGHT_RANGE[1]})
    assert liked.params.name[4:] == other
    assert "operator verdicts" in liked.rule
