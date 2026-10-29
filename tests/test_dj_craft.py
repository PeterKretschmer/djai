"""The DJ-craft rules of docs/dj_research.md, as the code now encodes them.

THREADING CONTEXT: main thread (pytest), no audio device. The callback is
driven directly; tracks are synthetic (tests/test_integration.make_analysis).
Each test names the rule it holds; the rule's sources are in the research
document under the section given.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from djai import actions as act
from djai import cli, config, intent, phrase, selector, transition
from djai.commands import IMMEDIATE, LoadTrack, SetMasterGain, SetMasterLevel
from djai.deck import SAMPLE_RATE, Deck, LoadedTrack
from djai.engine import Engine
from djai.intent import Intent, keyword_intent
from tests.test_engine import drive, loud_track
from tests.test_integration import make_analysis, seek_near_mix_out, session  # noqa: F401


def _track(tmp_path, tid, bpm=128.0, key="8A", energy=0.5, mix_in_bar=8.0):
    p = tmp_path / f"{tid}.wav"
    p.write_bytes(b"x")
    t = make_analysis(tid, bpm, key, energy, p)
    bar_s = 4 * 60.0 / bpm
    return dataclasses.replace(t, mix_in=mix_in_bar * bar_s, mix_in_bar=mix_in_bar)


def _deck_with(ta, position: float = 0.0) -> Deck:
    d = Deck("a")
    d.attach(LoadedTrack(analysis=ta, audio=np.zeros((16, 2), dtype=np.float32)))
    d.position = position
    return d


def _events(s, name):
    evs = [json.loads(line) for line in s.session_log.path.read_text().splitlines()]
    return [e for e in evs if e["event"] == name]


# --- 1. phrasing: the incoming track starts on its own phrase -------------------
# "Start the track to be mixed in at a phrase boundary"; "bars are grouped into
# phrases of eight" (docs/dj_research.md section 1, A1/A3).


@pytest.mark.parametrize("mix_in_bar, expected", [
    (8, 8), (11, 8), (12, 8), (13, 16), (3, 0), (0, 0), (20, 16), (21, 24),
])
def test_the_incoming_entry_moves_to_the_nearest_8_bar_line(tmp_path, mix_in_bar, expected):
    t = _track(tmp_path, "b", mix_in_bar=mix_in_bar)
    entry = phrase.phrase_entry_frame(t)
    assert phrase.bar_at_frame(t, entry) == pytest.approx(expected, abs=1e-6)


def test_a_placed_blend_lines_up_both_tracks_phrase_grids(tmp_path):
    a = _track(tmp_path, "a")
    b = _track(tmp_path, "b", mix_in_bar=13.0)
    plan = phrase.plan_transition(_deck_with(a), b, 24.0)
    start_a = phrase.bar_at_frame(a, plan.start_frame)
    entry_b = phrase.bar_at_frame(b, plan.entry_frame_b)
    assert start_a % phrase.ENTRY_PHRASE_BARS == pytest.approx(0.0, abs=1e-6)
    assert entry_b % phrase.ENTRY_PHRASE_BARS == pytest.approx(0.0, abs=1e-6)
    assert entry_b == pytest.approx(16.0, abs=1e-6)


def test_an_armed_blend_starts_the_incoming_deck_on_its_phrase(session):
    for t in session.crate:
        bar_s = 4 * 60.0 / t.bpm
        object.__setattr__(t, "mix_in", 13 * bar_s)
        object.__setattr__(t, "mix_in_bar", 13.0)
    seek_near_mix_out(session)
    session.cue_next(0.0)
    drive(session.engine, 2)
    session.arm_transition()
    idle = session.cued_deck()
    load = next(c for c in session.scheduler.pending()
                if isinstance(c, LoadTrack) and c.deck == idle)
    bar = phrase.bar_at_frame(load.track.analysis, load.start_frame)
    assert abs(bar - 8 * round(bar / 8)) < 0.01, f"deck B enters at bar {bar}"


# --- 3. harmonic mixing ------------------------------------------------------------
# Safe moves: same, +-1, relative. Energy boost: +2 (and +7) on the same letter,
# in moderation. Avoid diagonals and tritones (section 3, B2-B4).


@pytest.mark.parametrize("a, b, boost", [
    ("8A", "10A", True), ("8A", "3A", True), ("12A", "2A", True), ("11B", "6B", True),
    ("8A", "9A", False), ("8A", "10B", False), ("8A", "8A", False), (None, "8A", False),
])
def test_energy_boost_moves_are_plus_two_or_plus_seven_on_the_same_letter(a, b, boost):
    assert selector.energy_boost(a, b) is boost


def test_diagonal_and_tritone_moves_still_count_as_clashes():
    assert selector.key_relation("8B", "7A") == "clash"
    assert selector.key_relation("8A", "2A") == "clash"


def _harmonic_crate(tmp_path):
    current = _track(tmp_path, "now", key="8A", energy=0.5)
    crate = [
        current,
        _track(tmp_path, "compatible", key="9A", energy=0.1),
        _track(tmp_path, "clash", key="2A", energy=0.5),
        _track(tmp_path, "boost", key="10A", energy=0.5),
        _track(tmp_path, "boost_fast", bpm=140.0, key="10A", energy=0.5),
    ]
    return current, crate


def test_strict_keeps_only_compatible_keys(tmp_path):
    current, crate = _harmonic_crate(tmp_path)
    ranked = selector.rank_candidates(crate, current, harmonic="strict")
    assert [c.track.track_id for c in ranked] == ["compatible"]


def test_strict_falls_back_rather_than_leave_nothing_to_play(tmp_path):
    current = _track(tmp_path, "now", key="8A")
    crate = [current, _track(tmp_path, "clash", key="2A")]
    ranked = selector.rank_candidates(crate, current, harmonic="strict")
    assert [c.track.track_id for c in ranked] == ["clash"]


def test_boost_puts_an_in_tempo_energy_boost_first(tmp_path):
    current, crate = _harmonic_crate(tmp_path)
    auto = selector.rank_candidates(crate, current)
    assert auto[0].track.track_id == "compatible"
    boost = selector.rank_candidates(crate, current, harmonic="boost")
    assert boost[0].track.track_id == "boost"
    # 140 against 128 is outside the 5% a boost must also respect.
    assert boost[1].track.track_id != "boost_fast"


def test_free_ranks_on_score_alone(tmp_path):
    current, crate = _harmonic_crate(tmp_path)
    free = selector.rank_candidates(crate, current, harmonic="free")
    assert [c.score for c in free] == sorted((c.score for c in free), reverse=True)


def test_a_boost_lasts_one_cue_then_the_mode_before_it_returns(session):
    session._cued = None
    session.set_harmonic("strict")
    session.set_harmonic("boost")
    assert session.harmonic == "boost"
    session._after_cue(session.crate[1])
    assert session.harmonic == "strict"
    assert _events(session, "harmonic_boost")


def test_changing_the_key_rule_re_cues_rather_than_leaving_a_stale_cue(session):
    seek_near_mix_out(session, bars_before=64.0)
    assert session.cue_next(0.0)
    drive(session.engine, 2)
    reply = session.set_harmonic("strict")
    assert "Cued:" in reply and session.has_cued_track()


# --- 2. BPM-jump limits -------------------------------------------------------------
# +-5% per track by default; bigger jumps by a ride, half/double time or a cut,
# never by stretching past the cap (section 2, A2/A4/A5).


@pytest.mark.parametrize("playing", [100.0, 122.0, 128.0, 140.0, 174.0])
def test_no_tempo_path_stretches_past_the_cap_or_rides_past_six_percent(playing):
    cap = config.MAX_STRETCH_RATIO
    for incoming in np.arange(60.0, 200.0, 0.7):
        for travel in (False, True):
            path = selector.tempo_path(playing, float(incoming), travel=travel)
            if not path.blendable:
                continue
            assert abs(path.rate_b - 1.0) <= cap + 1e-9, (playing, incoming, path)
            assert abs(path.ride_percent) <= selector.RIDE_PERCENT + 1e-9


def test_tier_one_needs_a_compatible_key_within_five_percent():
    near = selector.tempo_path(128.0, 128.0 * 1.049)
    far = selector.tempo_path(128.0, 128.0 * 1.07)
    assert selector.pick_tier("8A", "9A", near) == 1
    assert selector.pick_tier("8A", "9A", far) == 3


def test_a_track_no_path_can_reach_is_not_offered(tmp_path):
    current = _track(tmp_path, "now", bpm=128.0)
    crate = [current, _track(tmp_path, "slow", bpm=100.0)]
    assert selector.tempo_path(128.0, 100.0).technique == "none"
    assert selector.rank_candidates(crate, current) == []


# --- 4. EQ: the bass swap lands on a phrase line ------------------------------------
# "Swap on a phrase boundary, at the start of a new 8, 16 or 32-bar section";
# "never two basslines at once" (section 4, A1).


@pytest.mark.parametrize("length, swap, expected", [
    (24, 15, 16), (24, 12, 12), (24, 18, 20), (24, 0, 0),
    (16, 9, 9),    # one bar past a line stays (round 3, #8: 9 -> 12 left a hole)
    (24, 21, 21),  # the next line is the blend's end: keep the designed swap
    (4, 3, 3),     # a 4-bar gesture places its swap on purpose
])
def test_the_swap_moves_up_to_the_next_4_bar_line(length, swap, expected):
    p = transition.TransitionParams(length_bars=float(length), low_swap_bar=swap)
    moved, note = transition.phrase_swap(p)
    assert moved.low_swap_bar == expected
    assert (note is None) == (expected == swap)


def test_the_swap_never_moves_earlier():
    for length in (8, 12, 16, 24, 32):
        for swap in range(length):
            p = transition.TransitionParams(length_bars=float(length), low_swap_bar=swap)
            assert transition.phrase_swap(p)[0].low_swap_bar >= swap


def test_double_drops_and_unmanaged_blends_are_left_alone():
    dd = transition.TransitionParams(length_bars=16.0, low_swap_bar=5, double_drop_bars=8.0)
    free = transition.TransitionParams(length_bars=16.0, low_swap_bar=None)
    assert transition.phrase_swap(dd)[0] is dd
    assert transition.phrase_swap(free)[0] is free


def test_the_envelope_hands_the_bass_over_on_the_line_and_never_doubles_it():
    bpm, blocksize, bars = 128.0, 512, 24.0
    params = transition.TransitionParams(length_bars=bars, low_swap_bar=15, low_swap_bars=1)
    total = transition.transition_frames(bpm, SAMPLE_RATE, transition_bars=bars)
    env = transition.build_envelope_from_params(params, total, blocksize, bpm, SAMPLE_RATE)
    first = next(i for i in range(env.shape[0]) if env[i, transition.FROM_LOW] < 0.999)
    bar = first * blocksize / total * bars
    # Within two blocks: the row on the line itself still reads 1.0.
    assert bar == pytest.approx(16.0, abs=2 * blocksize / total * bars)
    both = env[:, transition.FROM_LOW] + env[:, transition.TO_LOW]
    assert np.all(both <= 1.0 + 1e-6), "both low bands open at once"


# --- 6. gain staging ------------------------------------------------------------------
# "Keep out of the red"; "pick a level and resist the urge to increase it"; the
# limiter is a safety net; "take away, don't add" on EQ (section 6 B4-B6; 4 A5).


def test_the_master_level_scales_the_output_and_never_boosts():
    engine = Engine(blocksize=512)
    engine.submit(LoadTrack(deck="a", track=loud_track(200.0), master=True))
    engine.deck_a.gain.jump(0.5)
    full = np.max(np.abs(drive(engine, 40)[-4096:]))
    engine.submit(SetMasterLevel(level=0.5, execute_at=IMMEDIATE))
    half = np.max(np.abs(drive(engine, 40)[-4096:]))
    assert half == pytest.approx(full * 0.5, rel=0.02)
    engine.submit(SetMasterLevel(level=2.0, execute_at=IMMEDIATE))
    drive(engine, 2)
    assert engine._master_level == 1.0


def test_a_dip_returns_to_the_operators_level_not_to_full():
    engine = Engine(blocksize=512)
    engine.submit(LoadTrack(deck="a", track=loud_track(200.0), master=True))
    engine.deck_a.gain.jump(0.5)
    engine.submit(SetMasterLevel(level=0.5, execute_at=IMMEDIATE))
    base = np.max(np.abs(drive(engine, 40)[-4096:]))
    engine.submit(SetMasterGain(gain=0.25, execute_at=IMMEDIATE))
    drive(engine, 10)
    engine.submit(SetMasterGain(gain=1.0, execute_at=IMMEDIATE))
    after = np.max(np.abs(drive(engine, 40)[-4096:]))
    assert after == pytest.approx(base, rel=0.02)


def test_volume_refuses_to_push_past_full(session):
    reply = session.set_master_level(step_db=3.0)
    assert "already at full" in reply
    assert session.master_level == 1.0
    session.set_master_level(db=-6.0)
    assert 20 * math.log10(session.master_level) == pytest.approx(-6.0)
    session.set_master_level(step_db=+12.0)
    assert session.master_level == pytest.approx(1.0)
    session.set_master_level(db=-60.0)
    assert 20 * math.log10(session.master_level) == pytest.approx(session.MASTER_FLOOR_DB)
    assert any(isinstance(c, SetMasterLevel) for c in session.scheduler.pending())


def test_the_action_language_cuts_rather_than_boosts(session):
    session.cue_next(0.0)
    plan = act.Plan(intent="t", strategy="none", actions=[
        {"kind": "eq", "deck": "live", "band": "mid", "to": 2.0}])
    out, notes = act.repair(plan, act.context_of(session))
    assert out[0]["to"] == act.EQ_BOOST_CAP
    assert any("cut, don't boost" in n for n in notes)


def test_state_reports_levels(session):
    session.set_master_level(db=-3.0)
    text = session.format_state()
    assert "master -3 dB" in text and "limiter" in text


# --- 7. set building: a timed energy direction ---------------------------------------
# Change energy one level at a time; "build for the next 20 minutes" (section 7).


def test_a_timed_build_returns_to_the_phase_before_it(session, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])
    session.set_set_phase("peak")
    reply = session.set_set_phase("build", 20)
    assert session.set_phase == "build" and "20 minutes" in reply
    clock[0] += 19 * 60
    session._expire_phase()
    assert session.set_phase == "build"
    clock[0] += 2 * 60
    session._expire_phase()
    assert session.set_phase == "peak"


# --- the chat layer -------------------------------------------------------------------


@pytest.mark.parametrize("text, action, params", [
    ("echo out into the next track", "set_transition_style", {"style": "echo_out"}),
    ("keep it in key", "set_harmonic", {"key": "strict"}),
    ("stay in key", "set_harmonic", {"key": "strict"}),
    ("give me an energy boost", "set_harmonic", {"key": "boost"}),
    ("ignore the key for a bit", "set_harmonic", {"key": "free"}),
    ("build energy for 20 minutes", "set_phase", {"phase": "build", "minutes": 20}),
    ("turn it down a bit", "set_volume", {"change_db": -3.0}),
    ("take it up to 128", "set_tempo", {"bpm": 128.0}),
    ("mix like james hype", "set_persona", {"persona": "hype"}),
])
def test_the_keyword_fallback_understands_club_requests(text, action, params):
    got = keyword_intent(text)
    assert got is not None and got.action == action
    assert got.params == params


def test_the_model_can_name_every_new_action():
    enum = set(intent.RESPONSE_SCHEMA["properties"]["action"]["enum"])
    assert {"set_harmonic", "set_volume", "set_tempo", "set_persona"} <= enum
    props = intent.RESPONSE_SCHEMA["properties"]["params"]["properties"]
    assert set(props["key"]["enum"]) == set(selector.HARMONIC_MODES)


def test_the_model_is_allowed_to_name_a_transition_style():
    """Constrained decoding only emits declared params; `style` was not one,
    so every model style request arrived empty."""
    props = intent.RESPONSE_SCHEMA["properties"]["params"]["properties"]
    assert tuple(props["style"]["enum"]) == transition.STYLE_CHOICES


@pytest.mark.parametrize("text, action", [
    ("play like james hype", "set_persona"),
    ("play like david guetta next", "set_persona"),
    ("play like a prayer", "cue_track"),
])
def test_play_like_a_persona_is_not_a_song_request(text, action):
    assert keyword_intent(text).action == action


def test_chat_intents_reach_the_session(session):
    cli.apply_intent(session, Intent(action="set_harmonic", params={"key": "strict"}))
    assert session.harmonic == "strict"
    cli.apply_intent(session, Intent(action="set_volume", params={"change_db": -50}))
    assert 20 * math.log10(session.master_level) == pytest.approx(-12.0)
    cli.apply_intent(session, Intent(action="set_tempo", params={"bpm": 126}))
    assert session.tempo_target == 126.0
    cli.apply_intent(session, Intent(action="set_tempo", params={"bpm": 0}))
    assert session.tempo_target is None
    cli.apply_intent(session, Intent(action="set_persona", params={"persona": "guetta"}))
    assert session.persona == "guetta"
    cli.apply_intent(session, Intent(action="set_phase",
                                     params={"phase": "build", "minutes": 15}))
    assert session.set_phase == "build" and session._phase_until is not None


def test_a_sentence_starting_with_a_command_word_goes_to_the_model(session):
    assert cli.handle_override(session, "key boost please") is None
    assert cli.handle_override(session, "volume down a bit please") is None
    assert cli.handle_override(session, "harmonic mixing all night") is None
    assert "in key" in cli.handle_override(session, "harmonic strict")
    assert cli.handle_override(session, "volume -6").startswith("Master at -6 dB")
    assert "20 minutes" in cli.handle_override(session, "phase build for 20 min")


def test_an_operator_key_shift_replaces_the_clash_rule_for_one_track(session, monkeypatch):
    monkeypatch.setattr(type(session.engine), "ramps_available",
                        property(lambda self: True))
    idle = session.cued_deck()
    session.engine.deck(idle).key_lock = True
    assert "+1 semitone" in session.set_key_shift("+1")
    ratio = session._plan_key_shift(session.crate[1], idle)
    assert ratio == pytest.approx(2.0 ** (1 / 12))
    assert session.key_shift_request is None
    assert "limited" in session.set_key_shift("+5")
