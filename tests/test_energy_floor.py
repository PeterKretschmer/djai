"""The energy floor reads each deck's bass (to-do 4.9)."""

from __future__ import annotations

import types

import numpy as np

from djai import cli, config
from djai import transition as tr
from djai.deck import SAMPLE_RATE

BLOCK = 512


def _floor_case():
    """16 bars, deck B's bass held out for 8, deck A filtered away from the start."""
    p = tr.TransitionParams(length_bars=16, curve="equal_power", low_swap_bar=None,
                            filter_sweep="hp_out", filter_resonance=0.3,
                            deck_b_low_delay_bars=8, intensity=0.8, name="llm")
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=16)
    return p, frames


def test_repair_floor_counts_a_deck_only_where_its_music_has_bass():
    p, frames = _floor_case()
    plain, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE)
    # Deck A's music has no bass from bar 1: only deck B can hold the floor
    # there, so its bass must come in sooner than the faders alone suggest.
    a_bass = [True] + [False] * 15
    aware, note = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE,
                                  a_bass=a_bass, b_bass=[True] * 16)
    assert aware.deck_b_low_delay_bars < plain.deck_b_low_delay_bars
    assert "incoming bass delay" in note


def test_the_bass_aware_repair_never_adds_a_bar_of_two_basslines():
    p, frames = _floor_case()
    b_bass = [True] * 16
    for a_bass in ([True, False, False, False] + [True] * 12,
                   [True] * 3 + [False] * 2 + [True] * 11,
                   [True] + [False] * 15):
        plain, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE)
        aware, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE,
                                   a_bass=a_bass, b_bass=b_bass)

        def doubled(q):
            env = tr.build_envelope_from_params(q, frames, BLOCK, 128.0, SAMPLE_RATE)
            return tr.bass_overlap_bars(env, 16, a_bass, b_bass)

        assert doubled(aware) <= doubled(plain), a_bass


def test_bass_overlap_bars_counts_both_decks_playing_a_bassline():
    env = np.zeros((16, tr.N_COLS), dtype=np.float32)
    env[:, [tr.FROM_GAIN, tr.FROM_LOW, tr.TO_GAIN, tr.TO_LOW]] = 1.0
    assert tr.bass_overlap_bars(env, 16) == 16
    assert tr.bass_overlap_bars(env, 16, b_bass=[False] * 8 + [True] * 8) == 8
    env[:, tr.FROM_FILTER] = 0.9          # deck A high-passed far above the bass
    assert tr.bass_overlap_bars(env, 16) == 0


def test_the_flag_makes_the_floor_ignore_bass(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_FLOOR_READS_BASS", False)
    p, frames = _floor_case()
    plain, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE)
    ignored, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE,
                                 a_bass=[True] + [False] * 15, b_bass=[True] * 16)
    assert ignored == plain


def test_the_stem_move_floor_passes_the_bass_to_floor_bars(monkeypatch):
    """Session._keep_the_floor (the "_floor_stem_moves" of BLOCKERS.md)."""
    seen = {}

    def fake_floor_bars(env, bars, a_mixes=(), b_mixes=(), a_bass=None, b_bass=None):
        seen["bass"] = (a_bass, b_bass)
        return []

    monkeypatch.setattr(tr, "floor_bars", fake_floor_bars)
    bass = ([True] * 16, [False] * 16)
    fake = types.SimpleNamespace(
        live_deck="a", session_log=types.SimpleNamespace(write=lambda *a, **k: None),
        _envelope_for=lambda params, frames, bpm: np.zeros((8, tr.N_COLS), dtype=np.float32),
        _bass_bars=lambda *a, **k: bass,
    )
    monkeypatch.setattr(cli.phrase, "frame_at_bar", lambda t, bar: 0.0)
    monkeypatch.setattr(cli.phrase, "bar_at_frame", lambda t, f: 0.0)
    a = types.SimpleNamespace(bpm=128.0)
    b = types.SimpleNamespace(beat_period=60.0 / 128.0)
    plan = types.SimpleNamespace(entry_frame_b=0.0)
    move = {"deck": "a", "deck_frame": 0.0, "mix": "vocals", "reason": "x"}
    cli.Session._keep_the_floor(fake, [move], a, b, plan, 16, 0.0, "b", None, 1000, 128.0)
    assert seen["bass"] == bass

    seen.clear()
    monkeypatch.setattr(config, "TRANSITION_FLOOR_READS_BASS", False)
    cli.Session._keep_the_floor(fake, [move], a, b, plan, 16, 0.0, "b", None, 1000, 128.0)
    assert seen["bass"] == (None, None)


def test_a_break_in_deck_bs_own_bass_does_not_cancel_the_repair():
    """Round 6 (#11, Rock My Body -> I'm Good: "some dead zone between tracks").
    Deck A's bass is gone for 16 bars of its build, deck B's low band was held
    to bar 15, and deck B's own last bar has no bass. Chasing that last bar
    walked the swap to bar 0, which the repair then refused, leaving 10 bars of
    neither deck's bass. Now the swap comes in where deck A's bass ends."""
    p = tr.TransitionParams(length_bars=24, curve="equal_power", low_swap_bar=15,
                            filter_sweep="lp_in", filter_resonance=0.3, intensity=0.6, name="llm")
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=24)
    a_bass = [True] * 6 + [False] * 16 + [True] * 2
    b_bass = [True] * 23 + [False]
    q, note = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE, a_bass=a_bass, b_bass=b_bass)
    assert 0 < q.low_swap_bar <= 6, note
    env = tr.build_envelope_from_params(q, frames, BLOCK, 128.0, SAMPLE_RATE)
    assert tr.floor_bars(env, 24.0, a_bass=a_bass, b_bass=b_bass) == [23], "only deck B's own break"
    assert tr.bass_overlap_bars(env, 24.0, a_bass, b_bass) == 0


def test_deck_b_carries_where_deck_a_loses_its_bass_early():
    """Round 7 (#11: "still some dead space"): deck A's build has no bass from
    bar 6 of 24; deck B, low-passed on a slow rise, was holding back the only
    music there was. It arrives early and unfiltered instead."""
    p = tr.TransitionParams(length_bars=24, curve="equal_power", low_swap_bar=5,
                            filter_sweep="lp_in", intensity=0.6, name="gen_lp_blend")
    a_bass = [True] * 6 + [False] * 16 + [True] * 2
    q, note = tr.carry_when_a_thins(p, a_bass, [True] * 24)
    assert (q.curve, q.filter_sweep) == ("fast_in", "none") and "bar 6" in note
    late = [True] * 14 + [False] * 10                        # a gap after the middle
    assert tr.carry_when_a_thins(p, late, [True] * 24) == (p, None)
    held = tr.TransitionParams(length_bars=24, curve="equal_power", filter_sweep="lp_in",
                               deck_a_hold_bars=16, name="gen_lp_blend")
    assert tr.carry_when_a_thins(held, a_bass, [True] * 24) == (held, None), "a held build keeps its tension"
    assert tr.carry_when_a_thins(p, a_bass, [False] * 24) == (p, None), "deck B has nothing to carry"
    # Deck A whole until its voice hands over (bar 21), within its bass gap (to 22).
    q, _ = tr.carry_when_a_thins(p, a_bass, [True] * 24, voice_exit_bar=21.0)
    assert q.deck_a_hold_bars == 21
    q, _ = tr.carry_when_a_thins(p, a_bass, [True] * 24, voice_exit_bar=23.5)
    assert q.deck_a_hold_bars == 22, "never past the gap: deck A's bass would come back under deck B's"


def test_a_shortened_blend_is_re_laid_not_squeezed():
    """Round 8 (#11): 24 design bars squeezed into 8 put the bass swap at bar 1.7."""
    p = tr.TransitionParams(length_bars=24, curve="equal_power", low_swap_bar=15, low_swap_bars=2,
                            deck_b_low_delay_bars=6, echo_bars=2, name="gen_lp_blend")
    q = tr.fit_to_bars(p, 8.0)
    assert (q.length_bars, q.low_swap_bar, q.low_swap_bars, q.deck_b_low_delay_bars, q.echo_bars) == (8.0, 5, 2, 2, 2)
    assert tr.fit_to_bars(p, 24.0) is p


def test_a_blend_ends_before_deck_a_loses_its_bass(monkeypatch):
    """Round 8 (#11: "the transition needs to happen faster"): Rock My Body's
    bass goes at bar 6 of a 24-bar blend; the blend ends on the 4-bar line, 8."""
    fake = types.SimpleNamespace(BREAK_RUN_BARS=cli.Session.BREAK_RUN_BARS)
    a_bass = [True] * 6 + [False] * 16 + [True] * 2
    bass = {"a": a_bass, "b": [True] * 28}
    monkeypatch.setattr(cli.an, "bass_present", lambda t, first, n: bass[t][:n])
    monkeypatch.setattr(cli.phrase, "bar_at_frame", lambda t, f: 0.0)
    assert cli.Session._end_before_the_break(fake, "a", 0, 24.0, "b", 0) == 8
    bass["b"] = [True] * 6 + [False] * 22                     # deck B has nothing to take over with
    assert cli.Session._end_before_the_break(fake, "a", 0, 24.0, "b", 0) == 0
    bass["b"], bass["a"] = [True] * 28, [True] * 24           # no break
    assert cli.Session._end_before_the_break(fake, "a", 0, 24.0, "b", 0) == 0
    monkeypatch.setattr(config, "TRANSITION_END_BEFORE_BREAK", False)
    bass["a"] = a_bass
    assert cli.Session._end_before_the_break(fake, "a", 0, 24.0, "b", 0) == 0


def test_deck_a_stays_up_where_only_its_music_has_bass(monkeypatch):
    """Eval pair 6 (There She Goes -> She Makes Me Go): deck A's fader was
    under the floor two bars before deck B's bass arrived, and deck B's
    levers cannot fill bars where its music has none. Deck A stays up
    (hold_out) -- only once its voice has gone, or it sings over deck B (pair 15)
    -- and deck B still arrives on time: slow_in held it down too, and She
    Makes Me Go came in "a bit weak" (D39)."""
    p = tr.TransitionParams(length_bars=24, curve="linear", low_swap_bar=21,
                            filter_sweep="none", intensity=0.6, name="gen_filter_blend")
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=24)
    a_bass, b_bass = [True] * 24, [False] * 21 + [True] * 3

    def holes(q):
        env = tr.build_envelope_from_params(q, frames, BLOCK, 128.0, SAMPLE_RATE)
        return len(tr.floor_bars(env, 24.0, a_bass=a_bass, b_bass=b_bass))

    sung, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE, a_bass=a_bass, b_bass=b_bass)
    assert sung.curve == "linear", "deck A still sings: not kept up"
    q, note = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE,
                              a_bass=a_bass, b_bass=b_bass, a_voice_until=12.0)
    assert q.curve == "hold_out" and "deck A carries longer" in note
    assert holes(q) < holes(p)
    a_mid, b_mid = tr._curve_pair("hold_out", 0.5)
    assert a_mid > tr._curve_pair("s_curve", 0.5)[0]
    assert b_mid == tr._curve_pair("s_curve", 0.5)[1] > tr._curve_pair("slow_in", 0.5)[1]
    monkeypatch.setattr(config, "TRANSITION_FLOOR_HOLDS_A", False)
    off, _ = tr.repair_floor(p, frames, BLOCK, 128.0, SAMPLE_RATE,
                             a_bass=a_bass, b_bass=b_bass, a_voice_until=12.0)
    assert off.curve == "linear"


def test_deck_a_is_high_passed_only_once_the_bass_has_changed_hands(monkeypatch):
    """Eval pair 6: hp_out started at the swap's first bar, so deck A lost its
    bass to the filter while deck B's low band was still ramping up."""
    p = tr.TransitionParams(length_bars=24, curve="equal_power", low_swap_bar=16, low_swap_bars=3,
                            filter_sweep="hp_out", intensity=0.8, name="gen_filter_blend")
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=24)

    def filter_at(bar):
        env = tr.build_envelope_from_params(p, frames, BLOCK, 128.0, SAMPLE_RATE)
        return float(env[int(bar / 24 * (env.shape[0] - 1)), tr.FROM_FILTER])

    assert filter_at(18.5) == 0.0, "mid-ramp: deck A keeps its bass"
    assert filter_at(21.0) > 0.0
    monkeypatch.setattr(config, "TRANSITION_HP_AFTER_SWAP", False)
    assert filter_at(18.5) > 0.0


def test_a_late_swap_is_not_high_passed_early():
    """Eval pair 6 again: the swap moved to bar 21 of 24 and the sweep's old
    0.85 cap (bar 20.4) started it before the swap."""
    p = tr.TransitionParams(length_bars=24, curve="slow_in", low_swap_bar=21, low_swap_bars=2,
                            filter_sweep="hp_out", intensity=0.8, name="gen_filter_blend")
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=24)
    env = tr.build_envelope_from_params(p, frames, BLOCK, 128.0, SAMPLE_RATE)
    row = int(22.5 / 24 * (env.shape[0] - 1))
    assert float(env[row, tr.FROM_FILTER]) == 0.0
