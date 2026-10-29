"""Round 3: fixes from the operator's listening (docs/round3-progress.md)."""

from __future__ import annotations

import numpy as np
import pytest

from djai import config
from djai import transition as tr
from djai.deck import SAMPLE_RATE

BLOCK = 512


def _env(style, bpm=128.0):
    frames = int(round(tr.style_bars(style) * 4 * 60.0 / bpm * SAMPLE_RATE))
    return tr.build_envelope(style, frames, BLOCK, bpm, SAMPLE_RATE)


# --- T1/T3: loop roll and backspin cut into deck B's drop --------------------------


@pytest.mark.parametrize("style", sorted(tr.CUT_STYLES))
def test_the_gesture_plays_alone_then_cuts_straight_to_deck_b(style):
    env = _env(style)
    last = env.shape[0] - 1
    # Round 4: under the backspin's last beat deck B is already running.
    lead = int(round((60.0 / 128.0 + tr.BACKSPIN_LEAD_S) * SAMPLE_RATE / BLOCK)) if style == "backspin" else 0
    assert np.all(env[:last - 1 - lead, tr.TO_GAIN] == 0.0), "deck B silent through the gesture"
    assert np.all(env[last - 1 - lead:, tr.TO_GAIN] == 1.0)
    assert env[last - 1, tr.TO_GAIN] == 1.0, "then full, at once"
    assert np.all(env[:, tr.TO_LOW] == 1.0) and np.all(env[:last, tr.FROM_LOW] == 1.0), "no EQ band steps"
    assert env[last - 1, tr.FROM_GAIN] == 0.0, "deck A out on the same block"
    assert env[1, tr.FROM_GAIN] == pytest.approx(1.0), "the gesture at full, not under deck B"


def test_the_roll_is_silent_before_its_loop_is_released():
    env = _env("loop_roll_out")
    released = int(np.argmax(env[:, tr.LOOP_LEN] == 0.0))
    assert released == env.shape[0] - 1, "the loop holds to the last row"
    assert env[released - 1, tr.FROM_GAIN] == 0.0, "and deck A is already silent there"


def test_the_flag_restores_deck_b_under_the_gesture(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_CUT_INTO_DROP", False)
    env = _env("backspin")
    assert env[env.shape[0] // 2, tr.TO_GAIN] > 0.3


# --- T4: a swap three bars short of a 4-bar line stays where it is --------------------


@pytest.mark.parametrize("swap, length, expect", [(9, 16, None), (21, 28, None), (10, 16, 12), (11, 16, 12),
                                                  (8, 16, None), (13, 24, None), (18, 24, 20)])
def test_a_swap_one_bar_past_a_line_stays(swap, length, expect):
    p = tr.TransitionParams(length_bars=length, curve="equal_power", low_swap_bar=swap)
    q, note = tr.phrase_swap(p)
    assert q.low_swap_bar == (swap if expect is None else expect)
    assert q.low_swap_bar >= swap, "never earlier"


def test_the_swap_rounding_is_idempotent():
    """It runs twice -- when arming and when the envelope is built."""
    for swap in range(1, 15):
        p = tr.TransitionParams(length_bars=16, curve="equal_power", low_swap_bar=swap)
        once = tr.phrase_swap(p)[0]
        assert tr.phrase_swap(once)[0].low_swap_bar == once.low_swap_bar, swap


def test_the_flag_restores_the_4_bar_line(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_SWAP_NEAR_LINE", False)
    p = tr.TransitionParams(length_bars=16, curve="equal_power", low_swap_bar=9)
    assert tr.phrase_swap(p)[0].low_swap_bar == 12


# --- Round 4 U3: the roll engages on the beat a word starts ---------------------------


@pytest.mark.parametrize("beats", [0, 1, 3])
def test_the_roll_starts_on_the_delayed_beat(beats):
    bpm = 128.0
    frames = int(round(tr.style_bars("loop_roll_out") * 4 * 60.0 / bpm * SAMPLE_RATE))
    env = tr.build_envelope("loop_roll_out", frames, BLOCK, bpm, SAMPLE_RATE, loop_delay_beats=beats)
    engaged = np.nonzero(env[:, tr.LOOP_LEN] > 0)[0]
    beat = 60.0 / bpm * SAMPLE_RATE
    assert env[engaged[0], tr.LOOP_START] == pytest.approx(beats * beat, abs=1.0)
    assert np.all(env[engaged[0]:-1, tr.LOOP_START] == env[engaged[0], tr.LOOP_START]), "one start, held"
    assert max(0, engaged[0] - 1) * BLOCK >= beats * beat - 1e-6, "not engaged before its beat"


# --- Round 5 V2: the roll loops one word, nothing sung after it ----------------------


def test_a_word_roll_loops_the_slice_then_halves_it():
    bpm = 128.0
    frames = int(round(tr.style_bars("loop_roll_out") * 4 * 60.0 / bpm * SAMPLE_RATE))
    plain = tr.build_envelope("loop_roll_out", frames, BLOCK, bpm, SAMPLE_RATE)
    word = tr.build_envelope("loop_roll_out", frames, BLOCK, bpm, SAMPLE_RATE, loop_word_beats=1.0)
    beat = 60.0 / bpm * SAMPLE_RATE
    lengths = sorted({round(float(x) / beat, 3) for x in word[:, tr.LOOP_LEN] if x > 0}, reverse=True)
    assert lengths == [1.0, 0.5, 0.25], "one beat -- the word -- then a half and a quarter of it"
    assert np.all(word[:, tr.LOOP_START] == plain[:, tr.LOOP_START]), "the same start"


def _roll(monkeypatch, words, start_s=100.0, beat_s=0.5):
    import types

    from djai import cli
    fake = types.SimpleNamespace(cache_dir=None, ROLL_WORD_SLACK_BEATS=cli.Session.ROLL_WORD_SLACK_BEATS,
                                 ROLL_WORD_SEARCH_BEATS=cli.Session.ROLL_WORD_SEARCH_BEATS,
                                 WORD_MARGIN_S=cli.Session.WORD_MARGIN_S)
    fake._word_across = lambda ws, frame: cli.Session._word_across(fake, ws, frame)
    monkeypatch.setattr(cli.stems_mod, "words", lambda tid, cache: words)
    a = types.SimpleNamespace(track_id="a", beat_period=beat_s)
    return cli.Session._roll_on_a_word(fake, a, start_s * SAMPLE_RATE)


def test_the_roll_picks_a_word_with_nothing_sung_after_it_in_its_beat(monkeypatch):
    words = [{"s": 100.0, "e": 100.2, "w": "show"}, {"s": 100.3, "e": 100.45, "w": "me"},   # beat 1: two words
             {"s": 101.0, "e": 101.3, "w": "low"}, {"s": 101.05, "e": 101.35, "w": "lo"},   # beat 3: one, read twice
             {"s": 101.6, "e": 101.8, "w": "low"}]
    assert _roll(monkeypatch, words) == (2, 1.0)


def test_without_such_a_word_the_roll_keeps_round_4s_beat(monkeypatch):
    words = [{"s": 100.5, "e": 100.7, "w": "a"}, {"s": 100.8, "e": 100.95, "w": "b"}]
    assert _roll(monkeypatch, words) == (1, 0.0)
    assert _roll(monkeypatch, []) == (0, 0.0)
