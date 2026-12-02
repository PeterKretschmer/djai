"""Energy targets in selection, and the chat's energy tools (djai.energy,
djai.selector, djai.intent). No network: the model is an httpx.MockTransport."""

from __future__ import annotations

import json
import time
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest

from djai import energy
from djai import intent as intent_mod
from djai.analysis import TrackAnalysis
from djai.cli import Session
from djai.intent import ENERGY_PROMPT, ENERGY_SCHEMA, IntentEngine, keyword_intent
from djai.selector import rank_candidates


def track(tid: str, bpm: float = 124.0) -> TrackAnalysis:
    return TrackAnalysis(
        track_id=tid, path=f"/tmp/{tid}.wav", title=tid, duration_s=300.0, bpm=bpm,
        beats=[0.0, 60.0 / bpm], downbeats=[0.0], key_name="A minor", camelot="8A",
        beat_rms=[0.5], energy=0.5, grid_confidence=1.0,
    )


ENERGIES = {"now": 5.0, "e4": 4.0, "e55": 5.5, "e65": 6.5, "e8": 8.0, "e95": 9.5}
CRATE = [track(t) for t in ENERGIES]
CURRENT = CRATE[0]


def _ranked(target, jump=False):
    narrative = {"energies": ENERGIES, "energy_target": target, "energy_jump": jump}
    return [c.track.track_id for c in rank_candidates(CRATE, CURRENT, narrative=narrative)]


# --- selection -------------------------------------------------------------------


def test_candidates_within_one_point_of_the_target_rank_first():
    ranked = _ranked(6.0)
    assert set(ranked[:2]) == {"e55", "e65"}


def test_the_next_track_never_jumps_more_than_two_points():
    ranked = _ranked(9.5)
    assert "e8" not in ranked and "e95" not in ranked
    # Aiming high from 5, the closest allowed step up wins.
    assert ranked[0] == "e65"


def test_a_jump_is_allowed_when_the_operator_asks():
    assert _ranked(9.5, jump=True)[0] == "e95"


def test_no_energy_data_leaves_selection_as_it_was():
    plain = [c.track.track_id for c in rank_candidates(CRATE, CURRENT)]
    assert set(plain) == set(ENERGIES) - {"now"}


def test_a_target_curve_interpolates_over_time():
    now = 1_000_000.0
    plan = energy.plan_curve([{"minutes": 60, "energy": 9}], base=5.0, now=now)
    assert energy.target_at(plan, now) == 5.0
    assert energy.target_at(plan, now + 1800) == 7.0
    assert energy.target_at(plan, now + 7200) == 9.0  # held after the last point
    nudge = energy.plan_nudge(6.0, -2, now, minutes=20)
    assert energy.target_at(nudge, now + 60) == 4.0
    assert energy.target_at(nudge, now + 21 * 60) == 6.0  # back after 20 minutes


def test_a_clock_point_is_the_next_time_the_clock_reads_it():
    now = datetime(2026, 12, 1, 22, 30).timestamp()
    at = datetime.fromtimestamp(energy.clock_time("01:00", now))
    assert (at.day, at.hour, at.minute) == (2, 1, 0)


# --- the tools' arguments -------------------------------------------------------


@pytest.mark.parametrize("action,params,expected", [
    ("set_target_energy", {"level": 6}, {"level": 6.0, "jump": False}),
    ("set_target_energy", {"level": 42}, {"level": 10.0, "jump": False}),
    ("nudge_energy", {"delta": 7}, {"delta": 3, "jump": False}),
    ("nudge_energy", {"delta": -2, "minutes": 20}, {"delta": -2, "jump": False, "minutes": 20.0}),
    ("plan_energy_curve", {"points": [{"clock": "1:00", "energy": 9}, {"clock": "25:00", "energy": 9}]},
     {"points": [{"clock": "01:00", "energy": 9.0}], "jump": False}),
])
def test_tool_arguments_are_bounded(action, params, expected):
    assert energy.tool_args(action, params) == (expected, "")


@pytest.mark.parametrize("action,params", [
    ("set_target_energy", {"level": "loud"}),
    ("nudge_energy", {"delta": 0.4}),
    ("plan_energy_curve", {"points": [{"energy": 9}]}),
    ("next_track", {}),
])
def test_unusable_tool_arguments_are_rejected(action, params):
    args, why = energy.tool_args(action, params)
    assert args is None and why


# --- phrase -> tool call -----------------------------------------------------------

#: What a well-behaved model answers for each phrase (ENERGY_PROMPT's examples).
PHRASES = {
    "bring it up a notch": ("nudge_energy", {"delta": 1}),
    "cool it down for 20 minutes": ("nudge_energy", {"delta": -2, "minutes": 20}),
    "peak at 1am": ("plan_energy_curve", {"points": [{"clock": "01:00", "energy": 9}]}),
    "keep it around 6": ("set_target_energy", {"level": 6}),
}
STATE = {"bpm": 124.0, "key": "8A", "bars_in": 48.0, "transition": False, "played": 3}


def _mock_llm(main: dict, tools: dict, seen: list) -> IntentEngine:
    """The main call answers from ``main``, the energy call from ``tools``
    (phrase -> (tool, params); anything else is "none")."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user = body["messages"][-1]["content"].rsplit("User: ", 1)[-1]
        if body["format"] == ENERGY_SCHEMA:
            seen.append(("energy", user))
            tool, params = tools.get(user, ("none", {}))
            content = {"tool": tool, **params}
        else:
            seen.append(("main", user))
            action, params = main[user]
            content = {"action": action, "params": params, "reply": "ok"}
        return httpx.Response(200, json={"message": {"content": json.dumps(content)}})

    engine = IntentEngine()
    engine._client = httpx.Client(transport=httpx.MockTransport(handler), timeout=5)
    return engine


@pytest.mark.parametrize("phrase", list(PHRASES))
def test_each_phrase_becomes_one_bounded_tool_call(phrase):
    seen: list = []
    intent = _mock_llm({}, PHRASES, seen).interpret(phrase, STATE)
    action, params = PHRASES[phrase]
    assert intent.fallback is None
    assert (intent.action, intent.params) == (action, params)
    assert seen == [("energy", phrase)]  # straight to the energy tools
    args, why = energy.tool_args(intent.action, intent.params)
    assert args is not None, why


def test_an_energy_request_in_other_words_reaches_the_tools_through_the_main_call():
    seen: list = []
    phrase = "make it feel like a seven"
    engine = _mock_llm({phrase: ("set_energy", {"direction": 0.5})},
                       {phrase: ("set_target_energy", {"level": 7})}, seen)
    intent = engine.interpret(phrase, STATE)
    assert (intent.action, intent.params) == ("set_target_energy", {"level": 7})
    assert [k for k, _ in seen] == ["main", "energy"]


def test_a_phase_request_stays_a_phase_when_the_energy_call_says_none():
    phrase = "build the energy for the next 20 minutes"
    engine = _mock_llm({phrase: ("set_phase", {"phase": "build", "minutes": 20})}, {}, [])
    intent = engine.interpret(phrase, STATE)
    assert (intent.action, intent.params) == ("set_phase", {"phase": "build", "minutes": 20})


def test_a_model_that_invents_a_number_is_held_to_the_bounds():
    engine = _mock_llm({}, {"keep it around 6": ("set_target_energy", {"level": 99})}, [])
    intent = engine.interpret("keep it around 6", STATE)
    assert energy.tool_args(intent.action, intent.params)[0]["level"] == 10.0


def test_without_the_model_an_energy_phrase_still_maps():
    def down(request):
        raise httpx.ConnectError("refused")

    engine = IntentEngine()
    engine._client = httpx.Client(transport=httpx.MockTransport(down), timeout=5)
    intent = engine.interpret("bring it up a notch", STATE)
    assert (intent.action, intent.params["delta"]) == ("nudge_energy", 1)
    assert intent.fallback


def test_the_energy_prompt_shows_every_phrase_and_the_schema_bounds_every_number():
    for phrase, (action, params) in PHRASES.items():
        assert f"User: {phrase}" in ENERGY_PROMPT
        assert json.dumps({"tool": action, **params}) in ENERGY_PROMPT
    assert ENERGY_SCHEMA["properties"]["tool"]["enum"][:3] == list(energy.ENERGY_TOOLS)
    assert intent_mod.ENERGY_TOOLS == energy.ENERGY_TOOLS
    assert ENERGY_SCHEMA["properties"]["level"]["maximum"] == 10
    # The main prompt is untouched: no energy tool is an action there.
    assert not set(energy.ENERGY_TOOLS) & intent_mod.ACTIONS


@pytest.mark.parametrize("phrase", list(PHRASES))
def test_without_the_model_the_keywords_make_the_same_call(phrase):
    intent = keyword_intent(phrase)
    action, params = PHRASES[phrase]
    assert intent.action == action
    assert energy.tool_args(intent.action, intent.params) == energy.tool_args(action, params)


@pytest.mark.parametrize("phrase,action", [
    ("time to cool down", "set_phase"),
    ("bring it up to 128", "set_tempo"),
    ("give me something harder", "set_energy"),
    ("turn it down a bit", "set_volume"),
])
def test_older_phrases_keep_their_actions(phrase, action):
    assert keyword_intent(phrase).action == action


# --- the session applies them ---------------------------------------------------------


def _session(live_energy=5.0):
    fake = SimpleNamespace(energy_plan=None, energy_jump=False, energies={"x": {}},
                           session_log=SimpleNamespace(write=lambda *a, **k: None))
    fake.energy_target = lambda: Session.energy_target(fake)
    fake._live_energy = lambda: live_energy
    return fake


def test_the_session_turns_tool_calls_into_a_target():
    s = _session(5.0)
    assert Session.energy_tool(s, "nudge_energy", {"delta": 1})[0]
    assert s.energy_target() == 6.0
    assert Session.energy_tool(s, "nudge_energy", {"delta": 1})[0]
    assert s.energy_target() == 7.0  # from the target, not the playing track
    assert Session.energy_tool(s, "set_target_energy", {"level": 6, "jump": True})[0]
    assert (s.energy_target(), s.energy_jump) == (6.0, True)
    applied, reply = Session.energy_tool(s, "nudge_energy", {"delta": 0})
    assert not applied and reply.startswith("Rejected")
    assert s.energy_target() == 6.0  # a rejected call changes nothing
    assert Session.energy_tool(s, "plan_energy_curve",
                               {"points": [{"minutes": 30, "energy": 9}]})[0]
    assert energy.target_at(s.energy_plan, time.time() + 3600) == 9.0
