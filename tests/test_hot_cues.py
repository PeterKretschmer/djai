"""Hot cues: stored markers inside a track that playback can jump to.

THREADING CONTEXT: main thread (pytest). The audio callback is driven directly.

Note the naming, which is load-bearing throughout: a `hot_cue` is a position
inside a track; the `cue_output` is the headphone monitor. They are different
features and share no code, and these tests assert that separation holds at the
edges where the two words meet.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from djai import analysis as an
from djai.commands import IMMEDIATE, StartTransition
from djai.deck import SAMPLE_RATE
from djai.ui_server import UIServer
from tests.test_engine import drive
from tests.test_integration import log_events, make_analysis
from tests.test_integration import session as _session_fixture

session = _session_fixture

BLOCK = 512


def run(session, blocks):
    """Drive the engine AND the scheduler, the way the two threads would.

    A jump on a playing deck is scheduled for that deck's next downbeat, so a
    test that only drives the callback never sees it land.
    """
    for _ in range(blocks):
        session.scheduler.tick(session.engine.frames_played)
        drive(session.engine, 1, BLOCK)


@pytest.fixture
def ui(session):
    return UIServer(session, intent_engine=None), session


# --- the schema ---------------------------------------------------------------


def test_the_schema_version_was_bumped_for_hot_cues():
    assert an.ANALYSIS_VERSION >= 4


def test_a_cue_round_trips_through_seconds_and_samples():
    cue = an.make_hot_cue(3, 12.5, "drop")
    assert cue == {"index": 3, "sample_position": int(12.5 * an.HOT_CUE_SR),
                   "label": "drop"}
    assert an.cue_seconds(cue) == pytest.approx(12.5)


def test_hot_cue_positions_are_in_deck_frames():
    """A cue that has to be converted before use is one that gets converted
    wrongly. The stored rate is the deck's."""
    assert an.HOT_CUE_SR == SAMPLE_RATE


# --- auto-population ----------------------------------------------------------


def test_cue_one_and_two_are_always_the_mix_points():
    ta = make_analysis("t", 128.0, "8A", 0.5, Path("x.wav"))
    cues = an.auto_hot_cues(ta)
    assert cues[0]["index"] == 1 and cues[0]["label"] == "mix in"
    assert cues[1]["index"] == 2 and cues[1]["label"] == "mix out"
    assert an.cue_seconds(cues[0]) == pytest.approx(ta.mix_in, abs=0.01)
    assert an.cue_seconds(cues[1]) == pytest.approx(ta.mix_out, abs=0.01)


def test_a_flat_track_gets_no_structural_cues():
    """Constant energy has no boundaries, so only the mix points are stored."""
    ta = make_analysis("flat", 128.0, "8A", 0.5,
                       Path("x.wav"))
    assert len(an.auto_hot_cues(ta)) == 2


def test_a_step_in_energy_on_a_downbeat_becomes_a_cue():
    ta = make_analysis("stepped", 120.0, "8A", 0.5,
                       Path("x.wav"))
    # A clean doubling of energy, on a downbeat, well inside the track.
    rms = list(ta.beat_rms)
    step = (len(rms) // 2) // 4 * 4          # land it on a downbeat
    for i in range(step, len(rms)):
        rms[i] = rms[i] * 3.0
    ta.beat_rms = rms
    ta.hot_cues = []

    cues = an.auto_hot_cues(ta)
    assert len(cues) > 2, "the boundary should have been detected"
    detected = [c for c in cues if c["label"] in ("drop", "break")]
    assert detected, "a rise in energy is a drop"
    at = an.cue_seconds(detected[0])
    assert min(abs(at - d) for d in ta.downbeats) < 0.01, "must land on a downbeat"


def test_no_more_than_the_documented_ceiling_of_cues():
    ta = make_analysis("busy", 120.0, "8A", 0.5,
                       Path("x.wav"))
    rms = list(ta.beat_rms)
    for i in range(0, len(rms), 32):          # a boundary every 8 bars
        for j in range(i, min(i + 32, len(rms))):
            rms[j] = 0.2 if (i // 32) % 2 else 1.0
    ta.beat_rms = rms
    ta.hot_cues = []
    cues = an.auto_hot_cues(ta)
    assert len(cues) <= 6, "two mix points plus at most four detected"
    assert len(cues) <= an.MAX_HOT_CUES


# --- vocal cues (Phase 7b) ----------------------------------------------------


def _busy(name="sung"):
    ta = make_analysis(name, 120.0, "8A", 0.5, Path("x.wav"))
    rms = list(ta.beat_rms)
    for i in range(0, len(rms), 32):          # an energy boundary every 8 bars
        for j in range(i, min(i + 32, len(rms))):
            rms[j] = 0.2 if (i // 32) % 2 else 1.0
    ta.beat_rms = rms
    return ta


def test_vocal_cues_follow_the_mix_points_and_energy_fills_what_is_left():
    ta = _busy()
    ta.vocal_cues = {"v": 1, "entry": 20.0, "exit": 200.0, "hook": 47.5, "hook_label": "lyric"}
    cues = an.auto_hot_cues(ta)
    labels = [c["label"] for c in cues]
    assert labels[:5] == ["mix in", "mix out", "vocal in", "vocal out", "lyric"]
    assert [c["index"] for c in cues] == list(range(1, len(cues) + 1))
    assert len(cues) == an.MAX_HOT_CUES, "the energy boundaries take the 3 slots left"
    assert an.cue_seconds(cues[4]) == pytest.approx(47.5, abs=1e-4), "a lyric cue sits on its beat"


def test_a_vocal_cue_on_a_mix_point_is_that_mix_point():
    ta = make_analysis("t", 128.0, "8A", 0.5, Path("x.wav"))
    ta.vocal_cues = {"v": 1, "entry": ta.mix_in, "exit": 150.0}
    assert [c["label"] for c in an.auto_hot_cues(ta)] == ["mix in", "mix out", "vocal out"]


def test_only_cues_the_machine_made_are_rebuilt():
    ta = _busy()
    ta.hot_cues = an.auto_hot_cues(ta)
    assert an.hot_cues_are_auto(ta)
    mine = ta.hot_cues + [an.make_hot_cue(len(ta.hot_cues) + 1, 30.0, "cue 7")]
    assert not an.hot_cues_are_auto(dataclasses.replace(ta, hot_cues=mine))
    imported = [an.make_hot_cue(1, 2.0, "Intro")] + ta.hot_cues[1:]
    assert not an.hot_cues_are_auto(dataclasses.replace(ta, hot_cues=imported))
    ta.grid_manually_corrected = True
    assert not an.hot_cues_are_auto(ta), "a corrected grid's cues are a person's"


def test_the_hook_is_the_phrase_that_comes_back():
    import types

    import numpy as np

    rng = np.random.default_rng(7)
    chroma = rng.random((48, 12))
    chorus = rng.random((8, 12))
    chroma[16:24] = chorus
    chroma[32:40] = chorus + 0.01 * rng.random((8, 12))
    ta = types.SimpleNamespace(vocal_bars=[[4, 44]])
    assert an._hook_bar(ta, chroma, 0, lambda bar, bars: "") == 16
    assert an._hook_bars(ta, chroma, 0, lambda bar, bars: "") == [16, 32], "every return of it (D27)"


def test_no_repeat_no_hook():
    import types

    import numpy as np

    chroma = np.random.default_rng(3).random((48, 12))
    ta = types.SimpleNamespace(vocal_bars=[[4, 44]])
    assert an._hook_bar(ta, chroma, 0, lambda bar, bars: "") is None


def test_sung_words_move_the_vocal_cues_onto_the_words(tmp_path):
    """Entry on the bar line at or before the first word (a pickup moves it a
    bar early); the hook becomes a lyric cue on the beat of its first word
    (Q4: the nearest beat, not the downbeat). A person's cues stay theirs."""
    import json

    import numpy as np

    from djai import stems as stems_mod
    from tests.test_phase3_stems import write_stems, write_words

    ta = make_analysis("sung", 120.0, "8A", 0.5, tmp_path / "x.wav")   # 2 s bars
    ta.vocal_bars = [[4, 60]]
    ta.hot_cues = an.auto_hot_cues(ta)
    manifest = write_stems(ta, tmp_path)   # steady tones: every phrase alike
    words = [{"w": f"w{i}", "s": 8.0 + 4.0 * i - 0.5, "e": 8.0 + 4.0 * i, "p": 1.0, "l": i}
             for i in range(27)]           # a word ending on every other bar line from bar 4
    write_words(ta, tmp_path, manifest, words)
    assert an.apply_vocal_cues(ta, tmp_path)
    vc = ta.vocal_cues
    assert vc["entry"] == pytest.approx(6.0), "first word at 7.5 s: its bar starts at 6 s"
    assert vc["exit"] == pytest.approx(112.0), "last word ends on the bar line at 112 s"
    assert vc["hook_label"] == "lyric"
    beats = np.asarray(ta.beats)
    assert np.min(np.abs(beats - vc["hook"])) < 1e-9, "on a beat"
    assert abs(vc["hook"] - vc["word_s"]) <= 0.25 + 1e-9
    assert "lyric" in [c["label"] for c in ta.hot_cues]

    person = dataclasses.replace(ta, vocal_cues={},
                                 hot_cues=[an.make_hot_cue(1, 3.0, "my intro")])
    an.apply_vocal_cues(person, tmp_path)
    assert person.hot_cues == [an.make_hot_cue(1, 3.0, "my intro")]
    assert json.loads(json.dumps(person.vocal_cues)) == person.vocal_cues


def test_singing_from_the_top_puts_the_entry_at_the_start_not_before_it(tmp_path):
    """Fire Burning: the bar line before its first word was -0.93 s."""
    from tests.test_phase3_stems import write_stems, write_words

    ta = make_analysis("top", 120.0, "8A", 0.5, tmp_path / "x.wav")
    ta.downbeats = [d + 1.0 for d in ta.downbeats]      # first bar line at 1 s
    ta.beats = [b + 1.0 for b in ta.beats]
    ta.vocal_bars = [[0, 40]]
    manifest = write_stems(ta, tmp_path)
    write_words(ta, tmp_path, manifest, [{"w": "a", "s": 0.3, "e": 0.6, "p": 1.0, "l": 0},
                                         {"w": "b", "s": 70.0, "e": 70.5, "p": 1.0, "l": 1}])
    an.apply_vocal_cues(ta, tmp_path)
    assert ta.vocal_cues["entry"] == 0.0


def test_an_instrumental_is_measured_once_and_left_without_vocal_cues(tmp_path):
    ta = make_analysis("inst", 120.0, "8A", 0.5, tmp_path / "x.wav")
    ta.vocal_bars = [[10, 14]]
    assert an.needs_vocal_cues(ta, tmp_path)
    assert not an.apply_vocal_cues(ta, tmp_path)
    assert ta.vocal_cues == {"v": 1, "words": False, "stems": False}
    assert not an.needs_vocal_cues(ta, tmp_path)


def test_cues_measured_before_the_stems_are_measured_again_once_they_arrive(tmp_path):
    """Phase 7c: the hook is read from the vocals stem; cues from before it had none."""
    from tests.test_phase3_stems import write_stems
    ta = make_analysis("late", 120.0, "8A", 0.5, tmp_path / "x.wav")
    ta.vocal_bars = [[0, 40]]
    an.apply_vocal_cues(ta, tmp_path)
    assert ta.vocal_cues["stems"] is False and not an.needs_vocal_cues(ta, tmp_path)
    write_stems(ta, tmp_path)
    assert an.needs_vocal_cues(ta, tmp_path), "stems arrived: measure again"
    an.apply_vocal_cues(ta, tmp_path)
    assert ta.vocal_cues["stems"] is True and not an.needs_vocal_cues(ta, tmp_path)


def test_cues_from_before_the_stems_key_are_judged_by_their_hook(tmp_path):
    from tests.test_phase3_stems import write_stems
    ta = make_analysis("old", 120.0, "8A", 0.5, tmp_path / "x.wav")
    ta.vocal_bars = [[0, 40]]
    write_stems(ta, tmp_path)
    ta.vocal_cues = {"v": 1, "words": True, "entry": 0.0, "exit": 80.0}            # no hook
    assert an.needs_vocal_cues(ta, tmp_path)
    ta.vocal_cues = {"v": 1, "words": True, "entry": 0.0, "exit": 80.0, "hook": 8.0}
    assert not an.needs_vocal_cues(ta, tmp_path)


# --- persistence --------------------------------------------------------------


def test_cues_persist_across_a_restart(session, tmp_path):
    session.cache_dir = tmp_path
    deck = session.live_deck
    analysis = session.engine.deck(deck).track.analysis

    session.set_hot_cue(deck, 5, "my marker")
    sidecar = tmp_path / f"{analysis.track_id}.json"
    assert sidecar.exists(), "setting a cue must write the sidecar"
    assert sidecar.with_suffix(".npz").exists(), "and its array file"

    # Reload the way a later run would.
    reloaded = an.load_cached(analysis.track_id, tmp_path)
    assert reloaded is not None, "the saved entry must load back"
    stored = next(c for c in reloaded.hot_cues if c["index"] == 5)
    assert stored["label"] == "my marker"
    assert stored["sample_position"] > 0


def test_clearing_a_cue_persists_too(session, tmp_path):
    session.cache_dir = tmp_path
    deck = session.live_deck
    session.set_hot_cue(deck, 4, "temp")
    session.clear_hot_cue(deck, 4)
    analysis = session.engine.deck(deck).track.analysis
    sidecar = tmp_path / f"{analysis.track_id}.json"
    stored = json.loads(sidecar.read_text(encoding="utf-8"))
    assert all(c["index"] != 4 for c in stored["hot_cues"])


def test_setting_a_cue_twice_replaces_rather_than_duplicates(session, tmp_path):
    session.cache_dir = tmp_path
    deck = session.live_deck
    session.set_hot_cue(deck, 3, "first")
    drive(session.engine, 40, BLOCK)
    session.set_hot_cue(deck, 3, "second")
    cues = [c for c in session.hot_cues(deck) if c["index"] == 3]
    assert len(cues) == 1 and cues[0]["label"] == "second"


# --- jumping ------------------------------------------------------------------


def test_a_jump_snaps_to_the_nearest_downbeat(session, tmp_path):
    session.cache_dir = tmp_path
    engine = session.engine
    deck_name = session.live_deck
    deck = engine.deck(deck_name)
    analysis = deck.track.analysis

    # A cue deliberately off the grid, between two downbeats.
    off_grid = analysis.downbeats[8] + 0.31
    analysis.hot_cues = [an.make_hot_cue(6, off_grid, "off grid")]

    session.jump_to_hot_cue(deck_name, 6)

    # Catch the playhead on the block the jump actually lands, rather than
    # wherever it has played on to afterwards.
    seq = deck.load_seq
    landed = None
    for _ in range(600):
        session.scheduler.tick(engine.frames_played)
        drive(engine, 1, BLOCK)
        if deck.load_seq != seq:
            landed = deck.position / SAMPLE_RATE
            break

    assert landed is not None, "the jump never landed"
    nearest = min(analysis.downbeats, key=lambda d: abs(d - off_grid))
    assert abs(landed - nearest) < 0.05, (
        f"landed at {landed:.3f}s, nearest downbeat {nearest:.3f}s "
        f"(cue was at {off_grid:.3f}s)"
    )


def test_a_jump_is_refused_during_a_transition_and_logged(session):
    engine = session.engine
    deck_name = session.live_deck
    analysis = engine.deck(deck_name).track.analysis
    analysis.hot_cues = [an.make_hot_cue(2, analysis.mix_out, "mix out")]

    engine.deck("b").attach(engine.deck("a").track, 0)
    engine.arm_transition_plan("bass_swap", SAMPLE_RATE * 20, 125.0)
    engine.submit(
        StartTransition(
            from_deck="a", to_deck="b", total_frames=SAMPLE_RATE * 20,
            execute_at=IMMEDIATE, origin="test",
        )
    )
    drive(engine, 4, BLOCK)
    assert engine.transition_active

    before = engine.deck(deck_name).position
    reply = session.jump_to_hot_cue(deck_name, 2)
    drive(engine, 6, BLOCK)

    assert "Refused" in reply
    assert engine.deck(deck_name).position > before, "the deck kept playing"
    events = [e for e in log_events(session) if e["event"] == "hot_cue_refused"]
    assert events, "a refused jump must be logged"
    assert "transition" in events[-1]["action"]


def test_a_jump_on_a_playing_deck_keeps_it_playing(session, tmp_path):
    session.cache_dir = tmp_path
    engine = session.engine
    deck_name = session.live_deck
    deck = engine.deck(deck_name)
    deck.track.analysis.hot_cues = [
        an.make_hot_cue(7, deck.track.analysis.downbeats[12], "later")
    ]
    seq = deck.load_seq
    session.jump_to_hot_cue(deck_name, 7)
    run(session, 600)
    assert deck.load_seq != seq, "the jump should have landed"
    assert deck.playing, "a cue jump must not stop the deck"


def test_jumping_to_a_cue_that_does_not_exist_says_so(session):
    assert "no hot cue" in session.jump_to_hot_cue(session.live_deck, 8).lower()


def test_an_empty_deck_refuses_every_hot_cue_operation(session):
    idle = session.cued_deck()
    for reply in (
        session.jump_to_hot_cue(idle, 1),
        session.set_hot_cue(idle, 1),
        session.clear_hot_cue(idle, 1),
    ):
        assert "empty" in reply.lower()


# --- the UI surface -----------------------------------------------------------


def test_the_state_feed_carries_hot_cues_separately_from_the_cue_output(ui):
    server, session = ui
    state = server.state()
    deck = state["decks"][session.live_deck]
    assert "hot_cues" in deck, "markers live on the deck"
    assert "cue" in state and "mode" in state["cue"], "the monitor is separate"
    # The two must never be conflated: the monitor has no notion of an index.
    assert "index" not in state["cue"]
    json.dumps(state)


def test_the_ui_can_set_jump_and_clear_a_hot_cue(ui, tmp_path):
    server, session = ui
    session.cache_dir = tmp_path
    deck = session.live_deck

    out = server.hot_cue(deck, 4, "set", "ui marker")
    assert out["ok"]
    assert any(c["index"] == 4 for c in session.hot_cues(deck))

    assert server.hot_cue(deck, 4, "jump")["ok"]
    assert server.hot_cue(deck, 4, "clear")["ok"]
    assert not any(c["index"] == 4 for c in session.hot_cues(deck))


def test_the_ui_refuses_an_unknown_hot_cue_operation(ui):
    server, session = ui
    out = server.hot_cue(session.live_deck, 1, "scratch")
    assert out["ok"] is False and "unknown hot cue op" in out["error"]


# --- the style request --------------------------------------------------------


def test_the_supervisor_rejects_an_invented_transition_style(session):
    reply = session.set_transition_style("beat_juggle")
    assert reply.startswith("Rejected")
    assert session.transition_style == "auto", "a bad name must not take effect"
    events = [
        e for e in log_events(session) if e["event"] == "transition_style_rejected"
    ]
    assert events


def test_every_known_style_is_accepted(session):
    from djai import transition as tr

    for style in tr.STYLE_CHOICES:
        assert not session.set_transition_style(style).startswith("Rejected")
        assert session.transition_style == style

