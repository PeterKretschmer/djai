"""Load lock (to-do 5.2): a drop on a playing deck warns it will cut the live
track, Keep leaves the deck alone, Replace loads. Real mouse, real feed."""

from __future__ import annotations

import time

from tests.test_engine import drive
from tests.test_integration import session  # noqa: F401 - the booth's fixture
from tests.test_ui_page import _status, booth, browser  # noqa: F401 - fixtures


def _wait(page, session, js, timeout_s=8.0):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        drive(session.engine, 10)
        if page.evaluate(js):
            return
        page.wait_for_timeout(30)
    raise AssertionError(f"the feed never showed: {js}")


def test_a_drop_on_the_playing_deck_warns_keep_cancels_and_replace_loads(booth):
    _server, page, session, errors = booth
    live = session.live_deck
    playing = session.engine.deck(live).track.analysis.track_id
    title = session.engine.deck(live).track.analysis.title
    track = next(t for t in session.crate if t.track_id != playing)
    page.wait_for_function("() => document.querySelectorAll('#lib-rows li').length > 0")
    _wait(page, session, f"() => state.decks.{live}.playing")

    page.drag_and_drop(f"#lib-rows li:has-text('{track.title}')", f"#deck-{live}")
    ask = page.locator(f"#deck-{live} .load-ask")
    ask.wait_for(state="visible")
    assert "This will cut the live track" in ask.inner_text()

    # Keep: nothing changes, on screen or in the engine.
    box = page.locator(f"#deck-{live} .load-ask .no").bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    ask.wait_for(state="hidden")
    drive(session.engine, 40)
    assert session.engine.deck(live).track.analysis.track_id == playing
    assert page.evaluate(f"() => state.decks.{live}.title") == title

    # Replace: the server takes the load, to swap in at the next phrase.
    page.drag_and_drop(f"#lib-rows li:has-text('{track.title}')", f"#deck-{live}")
    ask.wait_for(state="visible")
    box = page.locator(f"#deck-{live} .load-ask .yes").bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    ask.wait_for(state="hidden")
    _status(page, "loads next phrase")
    assert not errors
