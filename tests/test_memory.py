"""djai-perform Phase 6: slow, persistent feedback learning, deterministic."""

from __future__ import annotations

from djai import config, memory, selector
from djai import transition as tr
from djai.intent import keyword_intent
from tests.test_cue_regression import events
from tests.test_integration import make_analysis, session  # noqa: F401 - a fixture


def test_one_verdict_moves_a_weight_by_no_more_than_the_step(tmp_path):
    m = memory.Memory(tmp_path / "mem.json")
    changed = m.record("worked", "a", "b", "gen_echo_out")
    assert set(changed) == {"pair/a>b", "type/echo_out"}
    assert all(abs(w) <= config.MEMORY_STEP + 1e-9 for w in changed.values())
    m.record("didnt", "a", "b", "gen_echo_out")
    assert abs(m.pair_bias("a", "b")) <= config.MEMORY_STEP
    timing = m.record("too_early", "a", "b", "backspin")
    assert timing == {"timing/backspin": config.MEMORY_STEP}


def test_the_memory_lasts_across_sessions(tmp_path):
    memory.Memory(tmp_path / "mem.json").record("worked", "a", "b", "brake")
    again = memory.Memory(tmp_path / "mem.json")
    assert again.pair_bias("a", "b") > 0 and again.type_bias("brake") > 0


def test_repeated_consistent_feedback_changes_selection_over_time(tmp_path):
    current = make_analysis("now", 125.0, "8A", 0.5, "now.wav")
    x = make_analysis("x", 125.0, "8A", 0.5, "x.wav")
    y = make_analysis("y", 127.0, "8A", 0.5, "y.wav")  # a tempo further off: y starts behind
    m = memory.Memory(tmp_path / "mem.json")

    def top():
        ctx = {"pair_bias": {"x": m.pair_bias("now", "x"), "y": m.pair_bias("now", "y")}}
        return selector.rank_candidates([x, y], current, narrative=ctx)[0].track.track_id

    first = top()
    other = "y" if first == "x" else "x"
    flips_at = None
    for n in range(1, 60):
        m.record("worked", "now", other, "blend")
        if top() == other:
            flips_at = n
            break
    assert flips_at is not None and flips_at > 1  # slowly, never on one comment


def test_repeated_feedback_on_a_type_changes_which_shape_is_generated(tmp_path):
    ctx = tr.PairContext(energy_delta=-0.5)
    seeds = range(40)

    def share(weights):
        names = [tr.generate_transition(ctx, "showy", s, family_weights=weights).params.name
                 for s in seeds]
        return names.count("gen_echo_out") / len(names)

    m = memory.Memory(tmp_path / "mem.json")
    before = share({})
    for _ in range(40):
        m.record("didnt", "a", "b", "gen_echo_out")
    after = share({"echo_out": 2.0 ** (config.MEMORY_TYPE_SCALE * m.type_bias("echo_out"))})
    assert after < before


def test_the_model_only_names_the_verdict(session, tmp_path):
    intent = keyword_intent("that worked")
    assert intent is not None and intent.action == "feedback"
    assert intent.params == {"verdict": "worked"}
    session.memory = memory.Memory(tmp_path / "mem_test.json")
    session.record_feedback("worked")
    assert events(session, "memory_updated")
