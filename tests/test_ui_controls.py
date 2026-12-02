"""The booth's hands-on controls: a move reaches the engine, and the feed says so.

THREADING CONTEXT: main thread (pytest) drives the audio callback and, for the
page tests, a real browser; uvicorn serves from its daemon thread. No audio
device. A control counts as working only when the server accepts the message
AND the next state frame carries the new value, so every test here checks
both ends.
"""

from __future__ import annotations

import math

import pytest

from djai.commands import IMMEDIATE, StartTransition
from djai.deck import SAMPLE_RATE
from tests.test_engine import drive
from tests.test_ui_page import booth, browser  # noqa: F401 - fixtures
from tests.test_ui_server import ui  # noqa: F401 - a fixture
from tests.test_integration import session as _session_fixture

session = _session_fixture


# --- master fader -----------------------------------------------------------------


def _past_next_beat(session):
    """Run the clock past the next beat, ticking the scheduler as its thread would."""
    for _ in range(4):
        drive(session.engine, 30)
        session.scheduler.tick(session.engine.frames_played)
    drive(session.engine, 2)


def test_the_master_fader_sets_the_level_and_the_feed_reports_it(ui):
    server, _client, session = ui
    out = server.handle_action({"type": "master", "db": -6.0})
    assert out["type"] == "ack" and out["ok"], out
    assert 20 * math.log10(session.master_level) == pytest.approx(-6.0)
    _past_next_beat(session)
    assert server.state()["engine"]["master_level"] == pytest.approx(10 ** (-6 / 20), abs=1e-3)
    # Back to full is accepted too.
    assert server.handle_action({"type": "master", "db": 0.0})["ok"]
    _past_next_beat(session)
    assert server.state()["engine"]["master_level"] == pytest.approx(1.0)


@pytest.mark.parametrize("db", [None, "loud", float("nan")])
def test_the_master_fader_refuses_what_is_not_a_level(ui, db):
    server, _client, session = ui
    out = server.handle_action({"type": "master", "db": db})
    assert not out["ok"]
    assert session.master_level == 1.0


# --- CUE, as on a CDJ ---------------------------------------------------------------


def test_a_track_cues_at_its_mix_in_until_a_cue_point_is_set(ui):
    server, _client, session = ui
    deck = server.state()["decks"][session.live_deck]
    assert deck["cue_s"] == pytest.approx(deck["mix_in_s"], abs=0.01)


def test_cue_on_a_paused_deck_sets_the_cue_point_at_the_playhead(ui):
    server, _client, session = ui
    live = session.live_deck
    assert server.handle_action({"type": "transport", "deck": live, "playing": False})["ok"]
    drive(session.engine, 4)
    here = session.engine.deck(live).position
    out = server.handle_action({"type": "cue", "deck": live})
    assert out["ok"] and out["set"]
    assert server.state()["decks"][live]["cue_s"] == pytest.approx(here / SAMPLE_RATE, abs=0.01)
    assert not session.engine.deck_state(live).playing


def test_cue_on_a_playing_deck_goes_back_to_the_cue_point_and_stops(ui):
    server, _client, session = ui
    live = session.live_deck
    server.handle_action({"type": "transport", "deck": live, "playing": False})
    drive(session.engine, 4)
    server.handle_action({"type": "cue", "deck": live})
    cue = server.state()["decks"][live]["cue_s"]
    server.handle_action({"type": "transport", "deck": live, "playing": True})
    drive(session.engine, 200)
    assert session.engine.deck_state(live).playing
    out = server.handle_action({"type": "cue", "deck": live})
    assert out["ok"] and not out["set"]
    drive(session.engine, 4)
    st = server.state()["decks"][live]
    assert not st["playing"]
    assert st["position_s"] == pytest.approx(cue, abs=0.02)
    assert server.automation_held


def test_cue_refuses_an_empty_deck(ui):
    server, _client, session = ui
    idle = "b" if session.live_deck == "a" else "a"
    assert not server.handle_action({"type": "cue", "deck": idle})["ok"]


# --- EQ values at the trust boundary ------------------------------------------------


@pytest.mark.parametrize("bad", ["loud", float("nan"), float("inf")])
def test_an_eq_value_that_is_not_a_number_never_reaches_the_deck(ui, bad):
    server, _client, session = ui
    before = session.engine.queue.qsize()
    out = server.handle_action({"type": "eq", "deck": "a", "low": bad})
    assert not out["ok"]
    assert session.engine.queue.qsize() == before


def test_an_eq_value_is_held_to_the_knobs_travel(ui):
    server, _client, session = ui
    assert server.handle_action({"type": "eq", "deck": "a", "high": 9.0})["ok"]
    assert server.handle_action({"type": "eq", "deck": "a", "low": -3.0})["ok"]
    drive(session.engine, 200)
    low, _mid, high = server.state()["decks"]["a"]["eq"]
    assert high == pytest.approx(2.0, abs=1e-3)
    assert low == pytest.approx(0.0, abs=1e-3)


def _blend_a_into_b(server, session):
    engine = session.engine
    server.load_deck("b", "mid")
    drive(engine, 2)
    server.set_transport("b", True)
    drive(engine, 2)
    engine.submit(StartTransition(
        from_deck="a", to_deck="b", total_frames=SAMPLE_RATE * 20,
        execute_at=IMMEDIATE, origin="test",
    ))
    drive(engine, 20)
    assert engine.transition_active
    assert engine.deck_state("b").eq[0] < 1.0


def test_an_eq_move_takes_an_in_flight_blend_over_and_holds_the_levels(ui):
    """The blend rewrote the low band every block, undoing the knob."""
    server, _client, session = ui
    engine = session.engine
    _blend_a_into_b(server, session)
    levels = {d: engine.deck(d).gain.target for d in ("a", "b")}

    out = server.handle_action({"type": "eq", "deck": "a", "low": 0.3})
    assert out["ok"]
    drive(engine, 60)

    assert not engine.transition_active
    assert out["handed_over"]
    # The knob stands, and the other deck's bass is not left half-swapped.
    assert engine.deck_state("a").eq[0] == pytest.approx(0.3, abs=0.02)
    assert engine.deck_state("b").eq[0] == pytest.approx(1.0, abs=0.02)
    # Ending the blend moved neither level.
    for d, g in levels.items():
        assert engine.deck_state(d).gain == pytest.approx(g, abs=0.03)
    assert server.automation_held
    # And it stays: nothing rewrites it on later blocks.
    drive(engine, 200)
    assert engine.deck_state("a").eq[0] == pytest.approx(0.3, abs=0.02)


def test_a_filter_move_takes_an_in_flight_blend_over_and_holds_the_levels(ui):
    server, _client, session = ui
    engine = session.engine
    _blend_a_into_b(server, session)
    levels = {d: engine.deck(d).gain.target for d in ("a", "b")}

    out = server.handle_action({"type": "filter", "deck": "b", "position": -0.6})
    assert out["ok"]
    drive(engine, 60)

    assert not engine.transition_active
    assert out["handed_over"]
    assert engine.deck_state("b").filter == pytest.approx(-0.6, abs=0.02)
    for d, g in levels.items():
        assert engine.deck_state(d).gain == pytest.approx(g, abs=0.03)
    assert server.automation_held


def test_a_refused_filter_move_leaves_the_blend_running(ui):
    server, _client, session = ui
    _blend_a_into_b(server, session)
    out = server.handle_action({"type": "filter", "deck": "b", "position": 3.0})
    assert not out["ok"] and not out["handed_over"]
    drive(session.engine, 10)
    assert session.engine.transition_active


def test_an_eq_move_outside_a_blend_hands_nothing_over(ui):
    server, _client, session = ui
    assert not session.engine.transition_active
    out = server.handle_action({"type": "eq", "deck": "a", "low": 0.5})
    assert out["ok"] and not out["handed_over"]
    assert not server.automation_held


# --- the page, with a real mouse -----------------------------------------------------


def _drag(page, sel, dx, dy):
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    # Nothing sits over the control: it takes its own click.
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [sel, x, y])
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=10)
    page.mouse.up()


def _wait_engine(page, session, js, timeout_s=4.0):
    """Run the audio callback until the page's own state frame satisfies `js`."""
    import time

    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        drive(session.engine, 10)
        if page.evaluate(js):
            return
        page.wait_for_timeout(30)
    raise AssertionError(f"the feed never showed: {js}")


def test_dragging_a_knob_moves_the_engine_and_marks_the_deck_manual(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    _drag(page, f"#in-low-{live}", 0, 80)   # down: cut the low
    _wait_engine(page, session, f"() => state.decks.{live}.eq[0] < 0.75")
    assert session.engine.deck(live).eq_low.target < 0.75
    assert "manual" in page.locator(f'.strip[data-deck="{live}"]').get_attribute("class")
    _wait_engine(page, session, "() => state.automation_held")
    # Double-click puts it back on the detent, and the engine follows.
    box = page.locator(f"#in-low-{live}").bounding_box()
    page.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    _wait_engine(page, session, f"() => Math.abs(state.decks.{live}.eq[0] - 1) < 0.002")
    assert not errors


def test_dragging_the_channel_fader_sets_the_deck_gain(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    _drag(page, f"#fader-{live}", 0, 40)
    _wait_engine(page, session, f"() => state.decks.{live}.gain < 0.9")
    assert session.engine.deck(live).gain.target < 0.9
    # The handle shows what the engine plays, not where the hand let go.
    page.wait_for_timeout(800)
    assert page.evaluate(
        f"() => Math.abs(+document.getElementById('fader-{live}').value - state.decks.{live}.gain) < 0.011")
    assert not errors


def test_play_and_cue_sit_on_the_deck_and_pause_takes_it_over(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    # On screen without a takeover, and nothing covers them.
    assert page.locator(f"#play-{live}").is_visible() and page.locator(f"#cuept-{live}").is_visible()
    assert page.locator(f"#ctl-{live}").is_hidden()
    page.wait_for_function(f"() => document.getElementById('play-{live}').classList.contains('on')")
    box = page.locator(f"#play-{live}").bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    _wait_engine(page, session, f"() => !state.decks.{live}.playing")
    assert page.locator(f"#ctl-{live}").is_visible()  # MANUAL
    assert page.locator(f"#play-{live}").inner_text().lower() == "play"
    assert not errors


def test_a_track_dropped_on_a_waveform_lane_loads_that_deck(booth):
    _server, page, session, errors = booth
    idle = "b" if session.live_deck == "a" else "a"
    playing = session.engine.deck(session.live_deck).track.analysis.track_id
    track = next(t for t in session.crate if t.track_id != playing)
    page.wait_for_function("() => document.querySelectorAll('#lib-rows li').length > 0")
    page.drag_and_drop(f"#lib-rows li:has-text('{track.title}')", f'.wave[data-deck="{idle}"]')
    _wait_engine(page, session, f"() => state.decks.{idle}.title === {track.title!r}", timeout_s=8.0)
    assert not errors


def test_the_gain_knob_says_the_engine_has_no_gain_stage(booth):
    _server, page, _session, _errors = booth
    for d in ("a", "b"):
        assert page.locator(f"#k-trim-{d} input").is_disabled()
        assert "Not supported by the engine yet" in page.locator(f"#k-trim-{d}").get_attribute("title")


def test_a_stem_pad_takes_its_part_out_and_the_feed_says_so(booth):
    import dataclasses

    import numpy as np

    _server, page, session, errors = booth
    live = session.live_deck
    idle = "b" if live == "a" else "a"
    deck = session.engine.deck(live)
    # The test crate has no stem cache: give the live deck's buffer its parts.
    n = deck.track.audio.shape[0]
    deck.track = dataclasses.replace(deck.track, parts=np.zeros((n, 8), np.float16))
    sel = f"#stem-vocals-{live}"
    _wait_engine(page, session, f"() => !document.querySelector('{sel}').disabled")
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    assert box["height"] >= 44
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [sel, x, y])
    page.mouse.click(x, y)
    _wait_engine(page, session, f"() => state.decks.{live}.stems[0] === 0")
    assert deck.stem_gain[0].target == 0.0
    assert page.locator(sel).get_attribute("aria-checked") == "false"
    assert page.locator(f"#ctl-{live}").is_visible()  # MANUAL
    page.mouse.click(x, y)
    _wait_engine(page, session, f"() => state.decks.{live}.stems[0] === 1")
    # A deck whose track has no stems: the pads cannot act, and say why.
    if session.engine.deck(idle).track is not None:
        pad = page.locator(f"#stem-drums-{idle}")
        assert pad.is_disabled() and "stems" in pad.get_attribute("title")
    assert not errors


# --- beat jumps and the needle search ---------------------------------------------------


def _wait_ticked(page, session, js, timeout_s=6.0):
    """As _wait_engine, ticking the scheduler too: a jump waits for the next beat."""
    import time

    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        drive(session.engine, 10)
        session.scheduler.tick(session.engine.frames_played)
        if page.evaluate(js):
            return
        page.wait_for_timeout(30)
    raise AssertionError(f"the feed never showed: {js}")


def test_seek_goes_to_the_nearest_bar_and_keeps_the_deck_in_its_track(ui):
    server, _client, session = ui
    live = session.live_deck
    deck = session.engine.deck(live)
    a = deck.track.analysis
    bar_s = 4 * a.beat_period
    # Paused, a jump is immediate, so what it moved is all the jump's.
    assert server.handle_action({"type": "transport", "deck": live, "playing": False})["ok"]
    drive(session.engine, 4)
    for target in (30.0, a.duration_s + 60.0, -10.0):
        before = deck.position
        out = server.handle_action({"type": "perform", "deck": live, "op": "seek", "value": target})
        assert out["ok"], out
        _past_next_beat(session)
        moved = (deck.position - before) / SAMPLE_RATE
        assert moved / bar_s == pytest.approx(round(moved / bar_s), abs=0.1), "whole bars"
        assert 0 <= deck.position < a.duration_s * SAMPLE_RATE
        if target == 30.0:
            assert abs(deck.position / SAMPLE_RATE - 30.0) < bar_s
    assert not server.handle_action(
        {"type": "perform", "deck": live, "op": "seek", "value": float("nan")})["ok"]


def test_a_jump_button_and_a_click_on_the_overview_move_the_deck(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    deck = session.engine.deck(live)
    a = deck.track.analysis
    bar_s = 4 * a.beat_period
    sel = f"#deck-{live} .jump[data-bars='4']"
    _wait_engine(page, session, f"() => !document.querySelector(\"{sel}\").disabled")
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    assert box["height"] >= 44
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [sel, x, y])
    before = deck.position / SAMPLE_RATE
    page.mouse.click(x, y)
    _wait_ticked(page, session, f"() => state.decks.{live}.position_s > {before + 3.5 * bar_s}")
    assert page.locator(f"#ctl-{live}").is_visible()  # MANUAL

    # The overview strip: a click four fifths along goes to that bar.
    ov = f"#ov-{live}"
    box = page.locator(ov).bounding_box()
    x, y = box["x"] + box["width"] * 0.8, box["y"] + box["height"] / 2
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [ov, x, y])
    page.mouse.click(x, y)
    want = 0.8 * a.duration_s
    _wait_ticked(page, session,
                 f"() => Math.abs(state.decks.{live}.position_s - {want}) < {1.5 * bar_s}")
    assert not errors


def test_dragging_the_waveform_left_pulls_the_track_forward(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    a = session.engine.deck(live).track.analysis
    bar_s = 4 * a.beat_period
    page.wait_for_function(f"() => waves.{live} && waves.{live}.duration_s > 0")
    sel = f"#wave-{live}"
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] * 0.6, box["y"] + box["height"] / 2
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [sel, x, y])
    # A quarter of a 16-bar view: four bars.
    bars = page.evaluate("() => BAR_STEPS[zoomI]")
    dx = box["width"] * 4 / bars
    before = session.engine.deck(live).position / SAMPLE_RATE
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - dx, y, steps=12)
    # While the hand is on it, the view moves and the deck does not.
    assert page.evaluate(f"() => scrub.{live} && scrub.{live}.offset") == pytest.approx(4 * bar_s, rel=0.05)
    # And the label says, before letting go, which way and where to.
    said = page.evaluate(f"() => scrubReadout('{live}')")
    assert said["text"].startswith("Ahead ") and said["bars"] in (3, 4, 5), said
    page.mouse.up()
    _wait_ticked(page, session, f"() => state.decks.{live}.position_s > {before + 3.5 * bar_s}")
    assert session.engine.deck(live).position / SAMPLE_RATE < before + 6 * bar_s
    assert page.locator(f"#ctl-{live}").is_visible()  # MANUAL
    # The status line confirms where it landed, in the server's words.
    page.wait_for_function("() => document.getElementById('status').textContent.includes(' bars)')",
                           timeout=4000)
    assert f"(+{said['bars']} bars)" in page.locator("#status").inner_text()
    # The view lets go once the feed carries the jump.
    page.wait_for_function(f"() => scrub.{live} === null", timeout=4000)
    # A click that does not drag moves nothing.
    at = session.engine.deck(live).position
    page.mouse.click(x, y)
    page.wait_for_timeout(200)
    assert page.evaluate(f"() => scrub.{live}") is None
    assert not [c for c in session.scheduler.pending() if getattr(c, "origin", "") == "manual:seek"]
    assert session.engine.deck(live).position == at
    assert not errors


def test_dragging_right_goes_back_and_says_so_down_to_the_start(booth):
    """The operator's report (2026-11-30): repeated drags to the right walked a
    fresh track back to its start with nothing on screen saying which way the
    drag went. Right is back, like pulling a record; the label says so, and a
    drag past the start says it stops there."""
    _server, page, session, errors = booth
    live = session.live_deck
    deck = session.engine.deck(live)
    bar_s = 4 * deck.track.analysis.beat_period
    page.wait_for_function(f"() => waves.{live} && waves.{live}.duration_s > 0")
    box = page.locator(f"#wave-{live}").bounding_box()
    x, y = box["x"] + box["width"] * 0.3, box["y"] + box["height"] / 2
    bars_view = page.evaluate("() => BAR_STEPS[zoomI]")

    def hold(px):
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + px, y, steps=10)
        return page.evaluate(f"() => scrubReadout('{live}')")

    def let_go_and_settle():
        page.mouse.up()
        page.wait_for_function(f"() => scrub.{live} === null", timeout=6000)

    # At the very start, a drag back cannot go anywhere, and says so.
    assert deck.position / SAMPLE_RATE < bar_s
    said = hold(box["width"] * 2 / bars_view)
    assert said["text"] == "Already at the start", said
    page.mouse.up()
    page.wait_for_function(
        "() => document.getElementById('status').textContent.includes('already there')", timeout=4000)

    # Ten bars in: two bars to the right is back two bars, said before letting go.
    _wait_ticked(page, session, f"() => state.decks.{live}.position_s > {10 * bar_s}", timeout_s=20.0)
    said = hold(box["width"] * 2 / bars_view)
    assert said["text"].startswith("Back ") and said["bars"] in (-1, -2, -3), said
    before = deck.position / SAMPLE_RATE
    page.mouse.up()
    _wait_ticked(page, session, f"() => state.decks.{live}.position_s < {before - 0.5 * bar_s}")
    page.wait_for_function(
        f"() => document.getElementById('status').textContent.includes('({said['bars']:+d} bars)')",
        timeout=4000)
    page.wait_for_function(f"() => scrub.{live} === null", timeout=6000)

    # A drag further back than the track has played stops at the start, and the
    # label says the start rather than a bar count it cannot reach.
    played_bars = deck.position / SAMPLE_RATE / bar_s
    assert played_bars < bars_view * 0.65
    said = hold(box["width"] * 0.68)
    assert said["text"].startswith("Back to the start"), said
    assert said["to"] < bar_s
    page.mouse.up()
    _wait_ticked(page, session, f"() => state.decks.{live}.position_s < {said['to'] + bar_s}")
    assert deck.position >= 0.0
    assert not errors


# --- the floor reading (djai.crowd) ---------------------------------------------------


def test_the_floor_message_is_accepted_and_the_feed_carries_it(ui):
    server, _client, session = ui
    out = server.handle_action({"type": "crowd", "reading": "thinning"})
    assert out["type"] == "ack" and out["ok"] and out["text"].startswith("Floor thinning")
    assert server.state()["crowd"]["reading"] == "thinning"
    assert server.handle_action({"type": "crowd", "reading": "loud"})["ok"] is False
    assert server.state()["crowd"]["reading"] == "thinning"
    assert server.handle_action({"type": "crowd", "reading": ""})["ok"]
    assert server.state()["crowd"] == {"reading": "", "minutes_left": 0.0}


def test_a_floor_button_takes_its_own_click_and_lights_from_the_feed(booth):
    _server, page, session, errors = booth
    sel = '.floor-btn[data-reading="empty"]'
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    # Nothing sits over the control: it takes its own click.
    assert page.evaluate(
        "([s, x, y]) => document.elementFromPoint(x, y) === document.querySelector(s)", [sel, x, y])
    assert page.locator(sel).get_attribute("aria-pressed") == "false"
    page.mouse.click(x, y)
    _wait_engine(page, session, "() => state.crowd.reading === 'empty'")
    assert session.crowd_reading() == "empty"
    page.wait_for_function(
        f"() => document.querySelector('{sel}').getAttribute('aria-pressed') === 'true'")
    assert "min left" in page.locator(sel).get_attribute("title")
    # Only one reading lights.
    assert page.evaluate("() => [...document.querySelectorAll('.floor-btn')]"
                         ".filter(b => b.getAttribute('aria-pressed') === 'true').length") == 1
    # Pressing the lit one clears it, end to end.
    page.mouse.click(x, y)
    _wait_engine(page, session, "() => state.crowd.reading === ''")
    assert session.crowd_reading() == ""
    page.wait_for_function(
        f"() => document.querySelector('{sel}').getAttribute('aria-pressed') === 'false'")
    assert not errors
