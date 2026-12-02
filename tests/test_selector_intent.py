"""Selector and intent-parser tests.

THREADING CONTEXT: main thread (pytest). No network: the intent tests exercise
:func:`djai.intent.parse_response` directly, which is where every safety
property of the LLM boundary actually lives.
"""

from __future__ import annotations

import pytest

from djai.analysis import TrackAnalysis
from djai.intent import ACTIONS, parse_response
from djai.selector import key_relation, rank_candidates, select_next


def track(
    tid: str,
    bpm: float,
    camelot: str = "8A",
    energy: float = 0.5,
    confidence: float = 1.0,
) -> TrackAnalysis:
    return TrackAnalysis(
        track_id=tid,
        path=f"/tmp/{tid}.wav",
        title=tid,
        duration_s=300.0,
        bpm=bpm,
        beats=[0.0, 60.0 / bpm],
        downbeats=[0.0],
        key_name="A minor",
        camelot=camelot,
        beat_rms=[energy],
        energy=energy,
        grid_confidence=confidence,
    )


# --- Camelot -----------------------------------------------------------------


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("8A", "8A", "same"),
        ("8A", "8B", "relative"),
        ("8A", "9A", "adjacent"),
        ("8A", "7A", "adjacent"),
        ("12A", "1A", "adjacent"),  # the wheel wraps
        ("1A", "12A", "adjacent"),
        ("8A", "2A", "clash"),
        ("8A", "9B", "clash"),
        ("8A", "nonsense", "unknown"),
    ],
)
def test_key_relation(a, b, expected):
    assert key_relation(a, b) == expected


# --- selector ----------------------------------------------------------------


def test_rejects_only_tracks_with_no_way_to_reach_them():
    """Since Phase 5 the window is not a wall: a tempo the playing deck can be
    ridden to is offered, and only one with no path at all is refused."""
    current = track("cur", 124.0)
    crate = [
        current,
        track("in_range", 128.0),   # +3.2%: a straight mix
        track("ridable", 140.0),    # +12.9%: reachable by riding the deck
        track("too_slow", 100.0),   # -19.4%: no path, and not half or double
    ]
    ranked = {c.track.track_id: c for c in rank_candidates(crate, current)}
    assert set(ranked) == {"in_range", "ridable"}
    assert ranked["in_range"].tempo_path.technique == "direct"
    assert ranked["ridable"].tempo_path.technique == "ride"
    assert ranked["in_range"].score > ranked["ridable"].score, (
        "a straight mix still outranks a gesture"
    )


def test_seed_breaks_near_ties_but_not_clear_winners():
    """Without a seed every set opened on the same near-tie (the 105-track
    crate's top five openers sat within 0.013). A set's seed spreads the ties,
    repeats itself for the same seed, and never overturns a clear winner."""
    tied = [track(f"t{i}", 124.0) for i in range(6)]
    assert select_next(tied, None).track.track_id == "t0"
    openers = {select_next(tied, None, seed=s).track.track_id for s in range(1, 40)}
    assert len(openers) >= 4
    assert (select_next(tied, None, seed=7).track.track_id
            == select_next(tied, None, seed=7).track.track_id)
    current = track("now", 124.0, camelot="8A")
    crate = [current, track("match", 124.0, camelot="8A"), track("clash", 124.0, camelot="2A")]
    assert all(select_next(crate, current, seed=s).track.track_id == "match"
               for s in range(1, 40))


def test_never_returns_the_current_track():
    current = track("cur", 124.0)
    assert select_next([current], current) is None


def test_skips_tracks_already_played():
    current = track("cur", 124.0)
    crate = [current, track("t1", 125.0), track("t2", 125.0)]
    chosen = select_next(crate, current, played={"t1"})
    assert chosen is not None and chosen.track.track_id == "t2"


def test_prefers_a_compatible_key_over_a_clashing_one():
    current = track("cur", 124.0, camelot="8A")
    crate = [
        current,
        track("clash", 124.0, camelot="2A", energy=0.5),
        track("compatible", 124.0, camelot="9A", energy=0.5),
    ]
    chosen = select_next(crate, current)
    assert chosen is not None and chosen.track.track_id == "compatible"
    assert chosen.key_relation == "adjacent"


def test_energy_direction_changes_the_choice():
    current = track("cur", 124.0, camelot="8A", energy=0.5)
    crate = [
        current,
        track("calm", 124.0, camelot="8A", energy=0.0),
        track("hot", 124.0, camelot="8A", energy=1.0),
    ]
    up = select_next(crate, current, energy_direction=1.0)
    down = select_next(crate, current, energy_direction=-1.0)
    assert up is not None and up.track.track_id == "hot"
    assert down is not None and down.track.track_id == "calm"
    assert up.track.track_id != down.track.track_id


def test_is_a_pure_function():
    current = track("cur", 124.0)
    crate = [current, track("t1", 125.0), track("t2", 126.0)]
    first = select_next(crate, current, energy_direction=0.3)
    for _ in range(5):
        again = select_next(crate, current, energy_direction=0.3)
        assert again is not None and first is not None
        assert again.track.track_id == first.track.track_id
        assert again.score == pytest.approx(first.score)


def test_returns_none_on_an_empty_crate():
    assert select_next([], track("cur", 124.0)) is None


def test_candidate_reason_is_human_readable():
    current = track("cur", 124.0, camelot="8A")
    chosen = select_next([current, track("t1", 125.0, camelot="9A")], current)
    assert chosen is not None
    reason = chosen.reason()
    assert "t1" in reason and "BPM" in reason and "9A" in reason


# --- intent parsing ----------------------------------------------------------


def test_parses_a_well_formed_response():
    intent = parse_response(
        '{"action": "next_track", "params": {"energy": 0.6}, "reply": "Cueing up."}'
    )
    assert intent.ok
    assert intent.action == "next_track"
    assert intent.energy_direction == pytest.approx(0.6)
    assert intent.reply == "Cueing up."


def test_extracts_json_wrapped_in_prose_or_fences():
    fenced = '```json\n{"action": "none", "params": {}, "reply": "ok"}\n```'
    assert parse_response(fenced).ok
    chatty = 'Sure! {"action": "none", "params": {}, "reply": "ok"} Hope that helps.'
    assert parse_response(chatty).ok


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json at all",
        "[1, 2, 3]",
        '"just a string"',
        '{"action": "next_track"',  # truncated
        '{"params": {}, "reply": "hi"}',  # no action
        '{"action": "launch_missiles", "params": {}, "reply": "hi"}',
        '{"action": "next_track", "params": "loud", "reply": "hi"}',
        '{"action": "next_track", "params": {}, "reply": 42}',
        '{"action": 7, "params": {}, "reply": "hi"}',
        "null",
    ],
)
def test_malformed_responses_degrade_to_none(raw):
    """Every malformed shape must become an inert `none`, never a command."""
    intent = parse_response(raw)
    assert not intent.ok, f"should have been rejected: {raw!r}"
    assert intent.action == "none"
    assert intent.error
    assert intent.raw == raw or raw == ""


def test_every_declared_action_parses():
    for action in ACTIONS:
        intent = parse_response(
            f'{{"action": "{action}", "params": {{}}, "reply": "ok"}}'
        )
        assert intent.ok and intent.action == action


def test_missing_params_defaults_to_empty():
    intent = parse_response('{"action": "skip_queued", "reply": "dropped"}')
    assert intent.ok and intent.params == {}


def test_energy_direction_is_clamped():
    assert parse_response(
        '{"action": "set_energy", "params": {"direction": 99}, "reply": ""}'
    ).energy_direction == pytest.approx(1.0)
    assert parse_response(
        '{"action": "set_energy", "params": {"direction": -99}, "reply": ""}'
    ).energy_direction == pytest.approx(-1.0)
    assert parse_response(
        '{"action": "set_energy", "params": {"direction": "loud"}, "reply": ""}'
    ).energy_direction == pytest.approx(0.0)


def test_hold_bars_is_clamped_with_a_sane_default():
    assert parse_response(
        '{"action": "hold_blend", "params": {"bars": 8}, "reply": ""}'
    ).hold_bars == 8
    assert parse_response(
        '{"action": "hold_blend", "params": {"bars": 9999}, "reply": ""}'
    ).hold_bars == 64
    assert parse_response(
        '{"action": "hold_blend", "params": {}, "reply": ""}'
    ).hold_bars == 16


def test_intent_never_carries_a_track_choice():
    """The model may steer energy; it may never name the track that plays.

    Track choice is the selector's job, so a hallucinated title has nowhere to
    go even if the model emits one.
    """
    intent = parse_response(
        '{"action": "next_track", "params": {"title": "Nonexistent Banger"},'
        ' "reply": "ok"}'
    )
    assert intent.ok
    assert intent.energy_direction == pytest.approx(0.0)
    # `title` survives in params but nothing in the pipeline reads it.
    assert "title" in intent.params



# --- Phase 7a step 9: tiered picks ------------------------------------------------------

from djai import selector as sel  # noqa: E402


@pytest.mark.parametrize("key,tier", [
    ("8A", 1),   # same
    ("8B", 1),   # one letter: relative
    ("9A", 1),   # one number: adjacent
    ("7A", 1),
    ("9B", 3),   # both at once: a diagonal is not in the rule (D8)
    ("3A", 3),   # a clash, and no key-shift offered
])
def test_the_rule_is_one_letter_or_one_number_within_5_percent(key, tier):
    ranked = sel.rank_candidates([track("x", 124.0, key)], track("cur", 124.0, "8A"))
    assert ranked[0].tier == tier


def test_a_clash_a_semitone_fixes_is_tier_2_when_the_deck_can_shift():
    cand = [track("x", 124.0, "3A")]  # 3A down a semitone is 8A
    assert sel.rank_candidates(cand, track("cur", 124.0, "8A"), key_shift=True)[0].tier == 2
    assert sel.rank_candidates(cand, track("cur", 124.0, "8A"), key_shift=False)[0].tier == 3


def test_beyond_5_percent_is_never_top_tier():
    cand = [track("x", 124.0 * 1.07, "8A")]  # same key, but a 7% stretch
    assert sel.rank_candidates(cand, track("cur", 124.0, "8A"))[0].tier == 3


def test_tier_outranks_score():
    """A clashing track with the better energy fit still comes after any
    compatible one: tiers are lexicographic, the score only ranks within."""
    cur = track("cur", 124.0, "8A", energy=0.5)
    clash = track("clash", 124.0, "3A", energy=0.5)  # the energy fit, a clashing key
    compatible = track("compatible", 124.0, "9A", energy=1.0, confidence=0.3)
    other = track("other", 200.0, "1A", energy=0.0)  # widens the energy range only
    ranked = sel.rank_candidates([clash, compatible, other], cur)
    assert [c.track.track_id for c in ranked] == ["compatible", "clash"]
    assert ranked[1].score > ranked[0].score, "the clash scores higher and still ranks second"


def test_within_a_tier_the_score_still_decides():
    cur = track("cur", 124.0, "8A", energy=0.5)
    near = track("near", 124.0, "9A", energy=0.5)
    far = track("far", 124.0, "8B", energy=0.95)
    assert sel.rank_candidates([far, near], cur)[0].track.track_id == "near"


def test_the_journey_starts_on_the_best_tier_on_offer():
    cur = track("cur", 124.0, "8A", energy=0.5)
    crate = [track("clash", 124.0, "3A", energy=0.5), track("ok", 124.0, "9A", energy=0.9),
             track("after", 124.0, "10A", energy=0.5)]
    assert sel.plan_journey(crate, cur).first.track.track_id == "ok"


def test_nothing_is_filtered_and_the_last_resort_stays():
    cur = track("cur", 124.0, "8A")
    ranked = sel.rank_candidates([track("clash", 124.0, "3A")], cur)
    assert ranked and ranked[0].tier == 3
    assert sel.nearest_tempo([track("far", 200.0)], cur) is not None
