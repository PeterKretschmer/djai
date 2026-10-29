"""How the named transitions sound (to-do Section 4), as envelope shapes.

Each change ships on by default and has a config flag that restores the old
shape; each test checks both.
"""

from __future__ import annotations

import numpy as np
import pytest

from djai import config
from djai import transition as tr
from djai.deck import SAMPLE_RATE, filter_cutoff_hz

BLOCK = 512


def env_for(style, bars, bpm=126.0):
    frames = int(round(bars * 4 * 60.0 / bpm * SAMPLE_RATE))
    return tr.build_envelope(style, frames, BLOCK, bpm, SAMPLE_RATE), frames


# --- 4.2 filter_sweep ---------------------------------------------------------


def test_filter_sweep_holds_deck_b_bass_until_deck_a_has_cleared_the_bass_range():
    env, frames = env_for("filter_sweep", tr.FILTER_SWEEP_BARS)
    rows = env[:-1]
    cutoff = np.array([filter_cutoff_hz(k) if k > 0 else 0.0 for k in rows[:, tr.FROM_FILTER]])
    b_low = rows[:, tr.TO_LOW]
    assert b_low[0] == 0.0 and b_low[-1] == 1.0
    # Wherever B's bass plays, A's high-pass has already taken A's away.
    assert np.all(cutoff[b_low > 0] >= tr.FLOOR_HP_HZ)
    # And it arrives in one step, on a bar line.
    first = int(np.argmax(b_low > 0))
    assert np.all(b_low[first:] == 1.0)
    bar = first * BLOCK / frames * tr.FILTER_SWEEP_BARS
    assert bar == pytest.approx(round(bar), abs=BLOCK / frames * tr.FILTER_SWEEP_BARS)


def test_the_flag_restores_a_full_range_entry(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_FILTER_SWEEP_BASS_HOLD", False)
    env, _ = env_for("filter_sweep", tr.FILTER_SWEEP_BARS)
    assert np.all(env[:, tr.TO_LOW] == 1.0)


# --- 4.3 double_drop ----------------------------------------------------------


def test_double_drop_plays_deck_a_whole_drop_with_only_deck_b_bassline():
    env, frames = env_for("double_drop", tr.DOUBLE_DROP_BARS)
    rows = env[:-1]
    assert config.TRANSITION_DOUBLE_DROP_WHOLE and tr.DOUBLE_DROP_BARS == 16.0
    assert tr.DOUBLE_DROP_HEADROOM == pytest.approx(0.8)
    assert rows[1, tr.FROM_GAIN] == pytest.approx(0.8)
    assert rows[1, tr.TO_GAIN] == pytest.approx(0.8 * tr.DOUBLE_DROP_B_SHARE)
    # Deck A is still at its level in the 15th bar: it leaves over the last.
    bar15 = int(14.5 / 16 * frames / BLOCK)
    assert rows[bar15, tr.FROM_GAIN] == pytest.approx(0.8)
    assert np.all(rows[:, tr.FROM_LOW] == 0.0) and np.all(rows[:, tr.TO_LOW] == 1.0)


def test_the_flags_restore_the_older_double_drops(monkeypatch):
    import importlib
    try:
        monkeypatch.setenv("TRANSITION_DOUBLE_DROP_WHOLE", "0")
        importlib.reload(config)
        importlib.reload(tr)
        assert (tr.DOUBLE_DROP_BARS, tr.DOUBLE_DROP_HEADROOM) == (12.0, pytest.approx(0.69))
        monkeypatch.setenv("TRANSITION_DOUBLE_DROP_LOUDER", "0")
        importlib.reload(config)
        importlib.reload(tr)
        assert tr.DOUBLE_DROP_HEADROOM == pytest.approx(0.62)
    finally:
        monkeypatch.delenv("TRANSITION_DOUBLE_DROP_WHOLE", raising=False)
        monkeypatch.delenv("TRANSITION_DOUBLE_DROP_LOUDER", raising=False)
        importlib.reload(config)
        importlib.reload(tr)


# --- 4.4 echo_out -------------------------------------------------------------


def test_echo_out_closes_its_send_on_the_bar_line_and_lets_the_tail_ring():
    env, frames = env_for("echo_out", tr.ECHO_OUT_BARS)
    rows = env[:-1]
    t = np.arange(rows.shape[0]) * BLOCK / frames
    send, dry = rows[:, tr.ECHO_SEND], rows[:, tr.FROM_GAIN]
    assert send.max() > 0.5, "deck A is thrown into the echo"
    assert np.all(send[t >= 0.75] < 1e-6), "the send is shut by three quarters"
    assert np.all(dry[t >= 0.75] < 1e-6), "and so is deck A's fader: the rest is tail"
    assert np.all(np.abs(np.diff(send)) < 0.1), "and it never steps"
    assert tr.echo_settings("echo_out") == (1.0, tr.ECHO_OUT_FEEDBACK, tr.ECHO_OUT_RETURN)
    assert tr.echo_settings("filter_echo") == (tr.ECHO_DELAY_BEATS, tr.ECHO_FEEDBACK, tr.ECHO_RETURN)
    assert tr.ECHO_OUT_BARS == 4.0 and tr.ECHO_OUT_RETURN == 0.9, "round 2 longer; round 3 a touch less"
    # Repeats on the beat, still audible two bars after the send closes.
    assert tr.ECHO_OUT_FEEDBACK ** 8 > 10 ** (-36 / 20)


def test_the_engine_arms_echo_out_with_its_own_delay_and_feedback():
    from djai.engine import Engine
    engine = Engine(stretch=False)
    engine.arm_transition_plan("echo_out", SAMPLE_RATE * 4, 120.0)
    plan = engine._armed_plan
    assert plan[3] == tr.echo_delay_frames(120.0, SAMPLE_RATE, 1.0) == SAMPLE_RATE // 2
    assert plan[-3:] == (tr.ECHO_OUT_FEEDBACK, tr.echo_ring_repeats(tr.ECHO_OUT_FEEDBACK),
                         tr.ECHO_OUT_RETURN)
    engine.arm_transition_plan("filter_echo", SAMPLE_RATE * 4, 120.0)
    assert engine._armed_plan[-3] == tr.ECHO_FEEDBACK and engine._armed_plan[-1] == tr.ECHO_RETURN


def test_the_flag_restores_the_old_echo_out(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_ECHO_OUT_TAIL", False)
    env, frames = env_for("echo_out", tr.ECHO_OUT_BARS)
    t = np.arange(env.shape[0] - 1) * BLOCK / frames
    assert env[:-1, tr.ECHO_SEND][(t > 0.5) & (t < 0.9)].max() > 0.0, "the old send fades with the window"
    assert tr.echo_settings("echo_out")[:2] == (tr.ECHO_DELAY_BEATS, tr.ECHO_FEEDBACK)


# --- 4.5 backspin -------------------------------------------------------------


def test_backspin_is_yanked_into_reverse_and_spins_down():
    bpm = 128.0
    env, frames = env_for("backspin", tr.SHORT_GESTURE_BARS, bpm)
    rate = env[:-1, tr.RATE_A]
    spinning = np.nonzero(rate < 1.0 - 1e-6)[0]
    seconds = (spinning[-1] - spinning[0] + 2) * BLOCK / SAMPLE_RATE
    assert 1.2 < seconds < 1.6, f"{seconds:.2f} s: about 1.4 s at 128 BPM (round 2)"
    assert rate.min() == pytest.approx(tr.BACKSPIN_PEAK_RATE, abs=0.1)
    # Yanked through zero within the first tenth, peak by the first fifth.
    reverse = np.nonzero(rate < 0.0)[0]
    span = spinning[-1] - spinning[0]
    assert reverse[0] - spinning[0] <= span / 10 + 2
    assert int(np.argmin(rate)) - spinning[0] <= span / 5 + 2
    assert rate[-1] == pytest.approx(tr.BACKSPIN_COAST_RATE, abs=0.15), "spun down by the end"


def test_the_flag_restores_the_bar_long_linear_spin(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_BACKSPIN_FAST", False)
    bpm = 128.0
    env, frames = env_for("backspin", tr.SHORT_GESTURE_BARS, bpm)
    spinning = np.nonzero(env[:-1, tr.RATE_A] < 1.0 - 1e-6)[0]
    assert (spinning[-1] - spinning[0]) * BLOCK / SAMPLE_RATE > 1.5


# --- 4.6 noise_riser ----------------------------------------------------------


def test_the_riser_gate_pulses_on_the_beat_and_quickens():
    from djai.engine import riser_gate
    beat = 0.5 * SAMPLE_RATE           # 120 BPM
    n = int(32 * beat)                 # 8 bars
    gate = riser_gate(n, beat)

    def onsets(lo, hi):
        g = gate[int(lo * n):int(hi * n)]
        return int(np.count_nonzero((g[1:] > 0.5) & (g[:-1] <= 0.5)))

    # 16 beats of quarters, 8 beats of eighths, 8 beats of sixteenths.
    assert onsets(0.0, 0.5) == pytest.approx(16, abs=1)
    assert onsets(0.5, 0.75) == pytest.approx(16, abs=1)
    assert onsets(0.75, 1.0) == pytest.approx(32, abs=1)
    # Each pulse starts on its beat: full a few ms after the downbeat, faded
    # before the next.
    k = int(beat)
    assert gate[k + int(0.006 * SAMPLE_RATE)] > 0.9
    assert gate[k - 1] < 0.02
    # An offset shifts the pattern with the transition's own downbeat.
    shifted = riser_gate(n, beat, offset=int(beat / 2))
    assert shifted[int(beat / 2) + int(0.006 * SAMPLE_RATE)] > 0.9


def test_the_engine_renders_a_gated_riser_and_the_flag_a_continuous_one(monkeypatch):
    from djai.engine import Engine
    engine = Engine(stretch=False)
    frames = int(8 * 4 * 0.5 * SAMPLE_RATE)
    engine.arm_transition_plan("noise_riser", frames, 120.0)
    gated = engine._armed_plan[5]
    monkeypatch.setattr(config, "TRANSITION_RISER_GATED", False)
    engine.arm_transition_plan("noise_riser", frames, 120.0)
    plain = engine._armed_plan[5]
    assert gated.shape == plain.shape

    def silent_share(buf):
        level = np.abs(buf[: buf.shape[0] // 2]).mean(axis=1)
        return float(np.mean(level < 0.01))

    assert silent_share(gated) > 3 * silent_share(plain), "gaps between the pulses"


# --- 4.7 drop_swap, beat_repeat_in, loop_roll_out -----------------------------


@pytest.mark.parametrize("style, held_until", [
    ("drop_swap", 0.75), ("beat_repeat_in", 0.75),
])
def test_deck_b_is_held_out_of_deck_a_gesture(style, held_until):
    env, frames = env_for(style, tr.style_bars(style))
    rows = env[:-1]
    t = np.arange(rows.shape[0]) * BLOCK / frames
    before = t < held_until - 0.01
    assert np.all(rows[before, tr.TO_GAIN] == 0.0), "silent before the gesture's last stretch"
    rising = (t > held_until + 0.02) & (t < 0.9)
    assert np.all(rows[rising, tr.TO_FILTER] < 0.0), "and low-passed while it comes up"
    assert env[-1, tr.TO_FILTER] == 0.0 and env[-1, tr.TO_GAIN] == 1.0, "open and full at the end"
    assert rows[-1, tr.TO_FILTER] > -0.01, "the low-pass is all but open by the last block"


def test_the_flag_restores_a_rise_across_the_whole_window(monkeypatch):
    monkeypatch.setattr(config, "TRANSITION_HOLD_INCOMING", False)
    monkeypatch.setattr(config, "TRANSITION_CUT_INTO_DROP", False)   # round 3's cut too
    for style in ("drop_swap", "beat_repeat_in", "loop_roll_out"):
        env, frames = env_for(style, tr.style_bars(style))
        quarter = int(0.25 * frames / BLOCK)
        assert env[quarter, tr.TO_GAIN] > 0.3, style
        assert np.all(env[:, tr.TO_FILTER] == 0.0), style


# --- 4.8 bass_swap ------------------------------------------------------------


@pytest.mark.parametrize("length, swap", [(24, 16), (16, 8), (32, 16), (20, 8), (12, 8), (8, 4)])
def test_bass_swap_hands_over_on_a_phrase_line(length, swap):
    assert tr.bass_swap_bar(length) == swap
    assert tr.preset_params("bass_swap", length).low_swap_bar == swap


def test_the_default_blend_swaps_on_bar_16_and_the_flag_restores_bar_12(monkeypatch):
    def swap_bar():
        env, frames = env_for("bass_swap", tr.TRANSITION_BARS)
        first = int(np.argmax(env[:, tr.TO_LOW] > 0.5))
        return first * BLOCK / frames * tr.TRANSITION_BARS

    assert tr.TRANSITION_BARS == 24
    assert swap_bar() == pytest.approx(16.0, abs=0.05)
    monkeypatch.setattr(config, "TRANSITION_BASS_SWAP_ON_PHRASE", False)
    assert swap_bar() == pytest.approx(12.0, abs=0.05)
