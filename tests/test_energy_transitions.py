"""Transitions chosen from the 1-10 energy, and the record the learner reads."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from djai import feedback
from djai import transition as tr
from djai.analysis import TrackAnalysis
from tests.test_integration import drive, log_events, seek_near_mix_out, session  # noqa: F401


def _track(tid: str, camelot: str = "8A", cues=()) -> TrackAnalysis:
    bpm, n = 124.0, 480
    period = 60.0 / bpm
    return TrackAnalysis(
        track_id=tid, path=f"/tmp/{tid}.wav", title=tid, duration_s=n * period, bpm=bpm,
        beats=[i * period for i in range(n)], downbeats=[i * period for i in range(0, n, 4)],
        key_name="A minor", camelot=camelot, beat_rms=[0.5] * n, energy=0.5,
        grid_confidence=1.0, mix_in=16 * period, mix_out=(n - 32) * period,
        hot_cues=list(cues),
    )


def _deck(ta: TrackAnalysis):
    return SimpleNamespace(track=SimpleNamespace(analysis=ta), rate=1.0, position=0)


A = _track("a")
DROP = [{"index": 1, "sample_position": int(60.0 * 44100), "label": "drop"}]


@pytest.mark.parametrize("ea,eb,tail,b,style,words", [
    (6.0, 6.5, None, _track("b", "9A"), "bass_swap", "long blend"),
    (5.0, 7.5, None, _track("b"), "filter_sweep", "filter build"),
    (5.0, 7.5, None, _track("b", cues=DROP), "drop_swap", "swap on the drop"),
    (8.0, 5.0, 7.5, _track("b"), "echo_out", "echo out"),
    (8.0, 5.0, 5.5, _track("b"), "bass_swap", "breakdown"),
])
def test_the_energy_step_picks_the_transition(ea, eb, tail, b, style, words):
    choice = tr.choose_transition(_deck(A), b, {"energy_a": ea, "energy_b": eb,
                                                "energy_a_tail": tail})
    assert choice.style == style and words in choice.rule
    assert choice.style in tr.STYLES  # only the existing types


def test_safety_and_an_explicit_style_still_win():
    weak = _track("b")
    weak.grid_confidence = 0.0
    ctx = {"energy_a": 5.0, "energy_b": 9.0}
    assert tr.choose_transition(_deck(A), weak, ctx).style == "cut"
    assert tr.choose_transition(_deck(A), _track("b"), {**ctx, "style": "brake"}).style == "brake"


def test_without_energies_the_old_rules_decide():
    a, b = tr.choose_transition(_deck(A), _track("b", "9A")), tr.choose_transition(
        _deck(A), _track("b", "9A"), {"energy_a": None})
    assert a == b and "energy" not in a.rule.split(":")[0]


def test_each_armed_transition_logs_both_energies_the_target_and_the_style(session):  # noqa: F811
    live = session.engine.deck(session.live_deck).track.analysis.track_id
    others = [t.track_id for t in session.crate if t.track_id != live]
    # One within reach, one more than two points away.
    levels = {live: 5.0, others[0]: 5.5, others[1]: 9.5}
    session.energies = {tid: {"energy": e, "curve": [[0.0, e]], "override": False,
                              "computed": e, "path": ""} for tid, e in levels.items()}
    assert session.energy_tool("set_target_energy", {"level": 6})[0]
    seek_near_mix_out(session, bars_before=64.0)
    session.cue_next(0.0)
    assert session._cued.analysis.track_id == others[0]  # the 9.5 is out of reach
    drive(session.engine, 2)
    assert session.arm_transition() is not None
    events = log_events(session)
    armed = [e for e in events if e["event"] == "transition_armed"][-1]
    logged = [e for e in events if e["event"] == "energy_transition"][-1]
    assert logged["track_ids"] == [live, others[0]]
    assert logged["energies"] == [5.0, 5.5]
    assert logged["target_energy"] == 6.0
    assert logged["transition_style"] == armed["transition_style"]
    # The learner reads it with the rest of the evidence.
    assert "energy_transition" in feedback.EVENTS
    assert any(e["event"] == "energy_transition"
               for e in feedback.read_events(session.session_log.path.parent))
