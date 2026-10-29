"""The booth page itself, in a real browser: every control reaches the engine.

THREADING CONTEXT: main thread (pytest) drives the browser and, where a test
needs it, the audio callback; uvicorn serves the page from its daemon thread.
No audio device. The engine and the model are mocked where a test checks what
a button calls, so these tests pin the page's wiring; test_ui_server.py pins
what the server then does.

Needs Playwright and a Chromium-family browser (its own, or the system Edge or
Chrome); skipped otherwise.
"""

from __future__ import annotations

import socket
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from djai import cli
from djai.commands import StartTransition
from djai.deck import SAMPLE_RATE
from djai.intent import Intent
from djai.ui_server import UIServer
from tests.test_engine import drive
from tests.test_integration import session as _session_fixture

sync_api = pytest.importorskip("playwright.sync_api")

session = _session_fixture
BLOCK = 512


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        launched = None
        for kwargs in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
            try:
                launched = p.chromium.launch(**kwargs)
                break
            except Exception:  # noqa: BLE001 - try the next browser
                continue
        if launched is None:
            pytest.skip("no Chromium-family browser for Playwright")
        yield launched
        launched.close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def booth(session, browser):
    """The server on a real port, and a booth-sized page with its errors."""
    server = UIServer(session, intent_engine=None, port=_free_port())
    server.start()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    # Tracks without cover art 404 by design; anything else is a fault.
    page.on("response", lambda r: errors.append(f"{r.status} {r.url}")
            if r.status >= 400 and "/api/artwork/" not in r.url else None)
    for _ in range(50):
        try:
            page.goto(server.url)
            break
        except Exception:  # noqa: BLE001 - the server is still binding
            time.sleep(0.1)
    page.wait_for_function("() => typeof state !== 'undefined' && state !== null")
    yield server, page, session, errors
    page.close()
    server.stop()


def _status(page, text):
    page.wait_for_function("t => document.getElementById('status').textContent.includes(t)", arg=text)


# --- launch -------------------------------------------------------------------


def test_the_page_launches_and_draws_the_live_deck_without_errors(booth):
    _server, page, session, errors = booth
    page.wait_for_function("() => waves[state.live_deck] !== null")
    live = session.live_deck
    page.wait_for_function(f"() => /^[1-8]\\/8$/.test(document.getElementById('bar-{live}').textContent)")
    assert page.locator(f"#title-{live}").inner_text() != "Empty"
    for control in ("#btn-panic", "#btn-lock", "#btn-skip", "#btn-redo", "#take-a", "#take-b", "#cmd"):
        box = page.locator(control).bounding_box()
        assert box and box["height"] >= 44 and box["y"] + box["height"] <= 1080, control
    assert not errors, errors


def test_the_library_is_on_screen_without_a_click(booth):
    _server, page, session, _errors = booth
    page.wait_for_function("() => document.querySelectorAll('#lib-rows li').length > 0")
    first = page.locator("#lib-rows li").first
    assert first.is_visible()
    box = first.bounding_box()
    assert box["y"] + box["height"] <= 1080
    assert page.locator("#lib-rows li").count() == len(session.crate)


def test_the_mixer_and_deck_lamps_show_what_the_engine_is_doing(booth):
    _server, page, session, _errors = booth
    from djai.commands import IMMEDIATE, SetEQ

    live = session.live_deck
    session.engine.submit(SetEQ(deck=live, low=0.0, execute_at=IMMEDIATE))
    drive(session.engine, 40, BLOCK)
    # A killed low is a knob turned fully left, lit in the deck colour.
    page.wait_for_function(
        f"() => document.getElementById('k-low-{live}').style.getPropertyValue('--ang') === '-135.0deg'")
    assert "moved" in page.locator(f"#k-low-{live}").get_attribute("class")
    assert "moved" not in page.locator(f"#k-mid-{live}").get_attribute("class")
    # The live deck sets the clock and plays: its lamp is lit and its meter moves.
    master = session.engine.master_deck
    assert "on" in page.locator(f"#master-{master}").get_attribute("class")
    page.wait_for_function(
        f"() => parseFloat(document.getElementById('meter-{live}').style.getPropertyValue('--lvl')) > 0")
    assert page.locator(f"#tempo-{live}").inner_text().endswith("%")


# --- overrides ----------------------------------------------------------------


def test_lock_calls_freeze_on_the_session(booth):
    _server, page, session, _errors = booth
    with mock.patch.object(session, "freeze", return_value="Locked.") as freeze:
        page.click("#btn-lock")
        _status(page, "Locked.")
    freeze.assert_called_once_with(True)


def test_skip_pins_a_different_next_track(booth):
    _server, page, session, _errors = booth
    live = session.engine.deck(session.live_deck).track.analysis.track_id
    with mock.patch.object(session, "force_next", return_value="Next: skipped.") as force:
        page.click("#btn-skip")
        _status(page, "Next: skipped.")
    force.assert_called_once()
    assert force.call_args.args[0] != live


def test_redo_drops_the_armed_blend(booth):
    _server, page, session, _errors = booth
    assert session.cue_next(origin="test")
    drive(session.engine, 4, BLOCK)
    assert session.arm_transition(origin="test") is not None
    with mock.patch.object(session, "abort_armed_transition") as abort:
        page.click("#btn-redo")
        _status(page, "plan it again")
    abort.assert_called_once_with(trigger="operator: redo")


@pytest.mark.parametrize("deck", ["a", "b"])
def test_take_over_holds_the_automation_and_opens_that_decks_controls(booth, deck):
    _server, page, session, _errors = booth
    with mock.patch.object(session, "freeze", return_value="Held.") as freeze:
        page.click(f"#take-{deck}")
        page.wait_for_selector(f"#ctl-{deck}", state="visible")
        for _ in range(50):
            if freeze.called:
                break
            time.sleep(0.05)
    freeze.assert_called_once_with(True)
    assert page.locator(f"#ctl-{'b' if deck == 'a' else 'a'}").is_hidden()


# --- PANIC --------------------------------------------------------------------


def test_panic_holds_the_track_and_the_autopilot_makes_no_further_move(booth):
    _server, page, session, _errors = booth
    engine = session.engine
    assert session.cue_next(origin="test")
    drive(engine, 4, BLOCK)
    assert session.arm_transition(origin="test") is not None

    page.click("#btn-panic")
    page.wait_for_function("() => document.body.classList.contains('panicking')")
    assert "PANIC" in page.locator("#held-text").inner_text()
    assert session.frozen and not session._transition_armed and len(session.scheduler) == 0

    # Run the autopilot and the audio well past where the blend was due.
    with mock.patch.object(engine, "submit", wraps=engine.submit) as submit:
        for _ in range(20):
            session._autopilot_tick()
            drive(engine, 50, BLOCK)
    started = [c for c in submit.call_args_list if isinstance(c.args[0], StartTransition)]
    assert not started, "nothing automated may start after PANIC"
    assert not engine.transition_active and not session._transition_armed
    assert engine.deck(session.live_deck).playing, "PANIC keeps the current track"


# --- command bar ----------------------------------------------------------------


@pytest.fixture
def model(booth, monkeypatch):
    """A stand-in for the Ollama layer, and the intents it was asked to apply."""
    server = booth[0]
    asked, applied = [], []

    def interpret(text, _state):
        asked.append(text)
        return Intent(action="energy", params={"energy": 0.5}, reply=f"On it: {text.lower()}.")

    server.intent_engine = SimpleNamespace(available=True, model="stub", base_url="", interpret=interpret)
    monkeypatch.setattr(cli, "apply_intent", lambda _session, intent: applied.append(intent))
    return asked, applied


def test_typed_text_goes_to_the_model_and_its_reply_is_the_status_line(booth, model):
    _server, page, _session, _errors = booth
    asked, applied = model
    page.fill("#cmd", "more energy please")
    page.press("#cmd", "Enter")
    _status(page, "On it: more energy please.")
    assert asked == ["more energy please"] and applied[0].action == "energy"
    assert page.locator("#cmd").input_value() == ""


def test_the_energy_chips_answer_at_once_without_the_model(booth, model):
    """The model took 4-11 s a request on this machine, and once read
    "Raise energy" as no change. The chips build the intent themselves."""
    _server, page, _session, _errors = booth
    asked, applied = model
    page.click(".chip >> text=Bring it down")
    _status(page, "Bring it down: Bringing the energy down.")
    assert asked == [], "a chip must not wait on the model"
    assert applied[-1].action == "set_energy" and applied[-1].energy_direction == -1.0


def test_mix_now_sends_go(booth, monkeypatch):
    _server, page, session, _errors = booth
    monkeypatch.setattr(session, "force_transition", lambda: "Blending into Mid in 8 bars.")
    page.click(".chip >> text=Mix now")
    _status(page, "Mix now: Blending into Mid in 8 bars.")


def test_the_status_line_keeps_trouble_and_news_and_drops_terminal_chatter(booth):
    _server, page, session, _errors = booth
    status = page.locator("#status")
    session.notify("[preview] revised in 7401 ms - revised: length_bars 24.0->30.0")
    session.notify("[design] shape accepted: riser 8 bars")
    page.wait_for_timeout(500)
    assert "revised" not in status.inner_text() and "shape" not in status.inner_text()

    # The arm notice names the technique, so the booth shows it as news.
    page.evaluate("() => { saidAt = -1e9; }")
    session.notify("[autopilot] beat repeat into Animals in 15 bars")
    _status(page, "beat repeat into Animals in 15 bars")
    assert "quiet" in status.get_attribute("class")

    session.notify("[autopilot] WARNING: no next track cued - crate exhausted")
    _status(page, "WARNING: no next track cued - crate exhausted")
    assert "err" in status.get_attribute("class") and "[" not in status.inner_text()

    page.evaluate("() => { saidAt = -1e9; }")  # let the alarm age out
    session.notify("[cue] Animals in 8 bars")
    _status(page, "Animals in 8 bars")
    assert "quiet" in status.get_attribute("class")

    # A startup warning is replaced once the safety net arms, not left red.
    session.notify("[fallback] nothing decoded yet - safety net NOT armed")
    _status(page, "safety net NOT armed")
    page.evaluate("() => { saidAt = -1e9; }")
    session.notify("[fallback] armed: Animals")
    _status(page, "armed: Animals")
    assert "quiet" in status.get_attribute("class")


def test_a_pending_request_holds_the_line_and_its_reply_names_it(booth, monkeypatch):
    server, page, session, _errors = booth
    gate = __import__("threading").Event()

    def slow(text, _state):
        gate.wait(10)
        return Intent(action="energy", reply="Increasing energy.")

    server.intent_engine = SimpleNamespace(available=True, model="stub", base_url="", interpret=slow)
    monkeypatch.setattr(cli, "apply_intent", lambda _s, _i: None)
    page.fill("#cmd", "more drums please")
    page.press("#cmd", "Enter")
    _status(page, "Asking the AI: more drums please")
    # News that arrives while the model thinks must not take the line.
    page.evaluate("() => { saidAt = -1e9; }")
    session.notify("[autopilot] beat repeat into Animals in 15 bars")
    page.wait_for_timeout(600)
    assert "Asking the AI: more drums please" in page.locator("#status").inner_text()
    gate.set()
    _status(page, "more drums please: Increasing energy.")


def test_a_takeover_does_not_light_lock_but_lock_does(booth):
    _server, page, _session, _errors = booth
    page.click("#take-a")
    page.wait_for_function("() => state.automation_held")
    assert page.locator("#btn-lock").inner_text() == "Lock track"
    page.click("#btn-resume-auto")
    page.wait_for_function("() => !state.frozen")
    page.click("#btn-lock")
    page.wait_for_function("() => document.getElementById('btn-lock').textContent === 'Locked'")
    _status(page, "until you press Resume AI")


def test_cue_is_off_on_the_live_deck_while_it_plays(booth):
    _server, page, session, _errors = booth
    live = session.live_deck
    idle = "b" if live == "a" else "a"
    page.click(f"#take-{live}")
    page.wait_for_selector(f"#ctl-{live}", state="visible")
    page.wait_for_function(f"() => document.getElementById('cuept-{live}').disabled")
    page.click(f"#take-{idle}")
    page.wait_for_selector(f"#ctl-{idle}", state="visible")
    assert not page.locator(f"#cuept-{idle}").is_disabled()


def test_play_is_off_on_an_empty_deck_and_says_why(booth):
    # A Play that silently ignored the click read as a dead button.
    _server, page, session, _errors = booth
    idle = "b" if session.live_deck == "a" else "a"
    page.click(f"#take-{idle}")
    page.wait_for_selector(f"#ctl-{idle}", state="visible")
    page.wait_for_function(f"() => document.getElementById('play-{idle}').disabled")
    assert "drag one here" in page.locator(f"#play-{idle}").get_attribute("title")


# --- loading a deck by dragging -------------------------------------------------


def _other_track(session):
    playing = session.engine.deck(session.live_deck).track.analysis.track_id
    return next(t for t in session.crate if t.track_id != playing)


def test_dragging_a_library_track_onto_the_empty_deck_loads_it(booth):
    # The redesign left the rows draggable but no deck accepted a drop.
    _server, page, session, _errors = booth
    idle = "b" if session.live_deck == "a" else "a"
    track = _other_track(session)
    page.wait_for_function("() => document.querySelectorAll('#lib-rows li').length > 0")
    page.drag_and_drop(f"#lib-rows li:has-text('{track.title}')", f"#deck-{idle}")
    for _ in range(100):
        if session.engine.deck(idle).track is not None:
            break
        drive(session.engine, 1, BLOCK)
        time.sleep(0.05)
    assert session.engine.deck(idle).track.analysis.track_id == track.track_id
    page.wait_for_function(f"t => document.getElementById('title-{idle}').textContent === t", arg=track.title)


def test_a_drop_on_the_playing_deck_asks_before_it_replaces_the_music(booth):
    server, page, session, _errors = booth
    live = session.live_deck
    track = _other_track(session)
    page.wait_for_function("() => document.querySelectorAll('#lib-rows li').length > 0")
    reply = {"ok": True, "deck": live, "when": "next phrase", "title": track.title}
    with mock.patch.object(server, "load_deck", return_value=reply) as load:
        page.drag_and_drop(f"#lib-rows li:has-text('{track.title}')", f"#deck-{live}")
        page.wait_for_selector(f"#deck-{live} .load-ask", state="visible")
        assert not load.called
        page.click(f"#deck-{live} .load-ask .yes")
        _status(page, "loads next phrase")
    load.assert_called_once_with(live, track.track_id)


# --- the audio thread ----------------------------------------------------------


def test_a_slow_model_and_a_busy_page_never_hold_up_the_audio_callback(booth):
    server, page, session, _errors = booth
    released = []

    def slow(text, _state):
        time.sleep(3.0)  # Ollama on a cold model
        released.append(text)
        return Intent(action="none", reply="late")

    server.intent_engine = SimpleNamespace(available=True, model="stub", base_url="", interpret=slow)
    page.fill("#cmd", "raise the energy")
    page.press("#cmd", "Enter")

    # The audio callback, timed block by block while the model is thinking
    # and the page is drawing and taking the 20 Hz feed.
    budget = BLOCK / SAMPLE_RATE
    feed_before = page.evaluate("() => stateAt")
    buf = __import__("numpy").zeros((BLOCK, 2), dtype="float32")
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        session.engine.callback(buf, BLOCK, None, None)
        times.append(time.perf_counter() - t0)
        time.sleep(budget / 2)
    assert not released, "the model was meant to still be thinking"
    p99 = sorted(times)[int(0.99 * len(times))]
    assert p99 < budget, f"p99 {p99 * 1000:.2f} ms against a {budget * 1000:.1f} ms block"
    # The feed kept flowing: the model's wait is on a worker, not the loop.
    assert page.evaluate("() => stateAt") > feed_before
