"""A track dragged onto a deck starts from its very beginning."""

from __future__ import annotations

from tests.test_engine import drive
from tests.test_ui_server import BLOCK, session, ui  # noqa: F401 - fixtures


def test_a_track_dropped_on_a_stopped_deck_sits_at_its_first_frame(ui):  # noqa: F811
    server, _client, session = ui  # noqa: F811
    assert session.crate[1].mix_in > 1.0, "the mix-in is not the start"
    server.load_deck("b", "mid")
    drive(session.engine, 2, BLOCK)
    deck = session.engine.deck("b")
    assert deck.track.analysis.track_id == "mid" and not deck.playing
    assert deck.position == 0
    # And the next state frame says so.
    assert server.state()["decks"]["b"]["position_s"] == 0.0


def test_a_track_dropped_on_a_playing_deck_replaces_it_from_its_first_frame(ui):  # noqa: F811
    server, _client, session = ui  # noqa: F811
    engine = session.engine
    server.load_deck("a", "banger")
    session.scheduler.tick(engine.frames_played + 10**9)  # let it land
    drive(engine, 2, BLOCK)
    deck = engine.deck("a")
    assert deck.track.analysis.track_id == "banger" and deck.playing
    # Two blocks in from the top, not from the mix-in (seconds into the track).
    assert deck.position <= BLOCK * 2 * deck.rate + 1
