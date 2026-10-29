"""Phase 6b-2: tempo glides and rides at original pitch (djai.deck.render_ramp,
djai.engine._RampWorker). Skipped where the `keylock` extra (pylibrb) is absent,
except the tests of what happens without it."""

from __future__ import annotations

import time

import numpy as np
import pytest

from djai import analysis as an
from djai import deck as dk
from djai.commands import SetKeyLock, SetPitch
from djai.deck import CHANNELS, SAMPLE_RATE, LoadedTrack
from djai.engine import Engine

needs_ramps = pytest.mark.skipif(not dk.ramps_available(), reason="keylock extra not installed")

BPM = 128.0
BAR = int(round(240.0 / BPM * SAMPLE_RATE))
BLOCK = 512


def _tone_track(seconds: float = 40.0, hz: float = 440.0) -> LoadedTrack:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = (0.4 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    audio = np.zeros((x.size + 2, CHANNELS), dtype=np.float32)
    audio[:-2] = x[:, None]
    beats = list(np.arange(0.0, seconds, 60.0 / BPM))
    ta = an.TrackAnalysis(
        track_id="tone", path="tone.wav", title="tone", duration_s=seconds, bpm=BPM,
        beats=beats, downbeats=beats[::4], key_name="A minor", camelot="8A",
        beat_rms=[0.1] * len(beats), energy=0.5, grid_confidence=1.0,
    )
    return LoadedTrack(analysis=ta, audio=audio)


def _glide(start: int, r0: float, n: int = 16) -> list[tuple[int, float]]:
    """As _schedule_master_glide makes them: equal steps, one per bar, to 1.0."""
    return [(start + BAR * i, round(r0 + (1.0 - r0) * i / n, 6)) for i in range(1, n + 1)]


def _cents(y: np.ndarray, hz: float = 440.0) -> np.ndarray:
    """Fundamental per 50 ms hop over 200 ms windows, in cents from ``hz``."""
    win, hop, out = int(0.2 * SAMPLE_RATE), int(0.05 * SAMPLE_RATE), []
    hann = np.hanning(win)
    for a in range(0, y.size - win, hop):
        spec = np.abs(np.fft.rfft(y[a:a + win] * hann, n=win * 4))
        k = int(np.argmax(spec[1:])) + 1
        al, be, ga = np.log(spec[k - 1:k + 2] + 1e-12)
        k = k + 0.5 * (al - ga) / (al - 2 * be + ga)
        out.append(1200 * np.log2(k * SAMPLE_RATE / (win * 4) / hz))
    return np.array(out)


def _play_glide(ramps: bool, r0: float = 1.05) -> np.ndarray:
    """A key-locked deck on a copy stretched to ``r0`` glides back to 1.0 through
    the real engine callback, steps applied at their frames as the scheduler
    would. Returns the output from the first step to the last."""
    eng = Engine(stretch=True)
    try:
        if not ramps and eng._ramper is not None:
            eng._ramper.stop()
            eng._ramper = None
        src = _tone_track()
        copy = dk.time_stretch(src, r0)
        deck = eng.deck_a
        deck.attach(copy, 2 * SAMPLE_RATE)
        deck.set_rate(r0)
        deck.load_rate = r0
        deck.playing = True
        deck.set_gain(1.0, immediate=True)
        steps = _glide(int(deck.position) + BAR, r0)
        if ramps:
            assert eng.request_ramp("a", steps)
            deadline = time.time() + 30
            while eng._ramps["a"] is None and time.time() < deadline:
                time.sleep(0.05)
            assert eng._ramps["a"] is not None, "ramp rendered"
        buf = np.zeros((BLOCK, CHANNELS), dtype=np.float32)
        pending, out, recording = list(steps), [], False
        while deck.position < steps[-1][0] + BAR // 2:
            while pending and deck.position >= pending[0][0]:
                eng._apply(SetPitch(deck="a", rate=pending.pop(0)[1]))
                recording = True
            eng.callback(buf, BLOCK, None, None)
            if recording:
                out.append(buf[:, 0].copy())
        return np.concatenate(out)
    finally:
        eng.stop()


@needs_ramps
def test_a_glide_holds_pitch_through_the_engine():
    c = _cents(_play_glide(ramps=True))
    within = float(np.mean(np.abs(c) <= 5.0))
    print(f"\n    glide with ramps: {within:.1%} of windows within 5 c, worst {np.abs(c).max():.1f} c")
    assert within >= 0.99 and np.abs(c).max() <= 10.0


def test_without_ramps_the_glide_drifts_which_is_what_the_fix_is_for():
    """The regression check has teeth: today's path drifts by most of the glide."""
    c = _cents(_play_glide(ramps=False))
    assert np.abs(c).max() > 50.0


@needs_ramps
def test_a_ramp_map_is_continuous_and_covers_its_steps():
    src = _tone_track()
    steps = _glide(5 * SAMPLE_RATE, 1.04)
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.04, steps, steps[-1][0] + 2 * BAR)
    segs = ramp.segments
    assert segs.shape == (len(steps) + 1, 3) and ramp.is_stretched
    assert ramp.source is src and ramp.source_frames == src.source_frames
    for (f0, b0, r0), (f1, b1, _r1) in zip(segs[:-1], segs[1:]):
        assert b1 == pytest.approx(b0 + (f1 - f0) / r0)  # no jump at a step
    assert ramp.window_end > steps[-1][0]
    # the map agrees with itself either side of every boundary
    for f, _r in steps:
        assert ramp.buffer_pos(f - 1e-3)[0] == pytest.approx(ramp.buffer_pos(f)[0], abs=1e-2)


@needs_ramps
@pytest.mark.parametrize("leave", ["loop", "reverse", "window"])
def test_a_deck_leaves_a_ramp_for_its_source(leave):
    src = _tone_track()
    steps = _glide(5 * SAMPLE_RATE, 1.04)
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.04, steps, steps[-1][0] + 2 * BAR)
    deck = dk.Deck("a")
    deck.attach(ramp, 6 * SAMPLE_RATE)
    deck.set_rate(ramp.buffer_pos(6 * SAMPLE_RATE)[1])  # the rate it was rendered at
    deck.playing = True
    deck.read(BLOCK)
    assert deck.track is ramp
    if leave == "loop":
        deck.set_loop(deck.position, BAR)
    elif leave == "reverse":
        deck.set_reverse(True)
    else:
        deck.position = ramp.window_end - 10
    out = deck.read(BLOCK)
    assert deck.track is src and np.all(np.isfinite(out))


@needs_ramps
def test_leaving_a_ramp_takes_the_rides_final_copy_when_the_rate_matches():
    src = _tone_track()
    steps = [(5 * SAMPLE_RATE, 1.02), (7 * SAMPLE_RATE, 1.04)]
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, steps, steps[-1][0] + 2 * BAR)
    final = LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.04, source=src)
    deck = dk.Deck("a")
    deck.attach(ramp, 8 * SAMPLE_RATE)
    deck.set_rate(1.04)
    deck.playing = True
    deck.ramp_exit = final
    deck.position = ramp.window_end - 10
    deck.read(BLOCK)
    assert deck.track is final


def test_a_rides_final_copy_waits_for_its_rate():
    eng = Engine(stretch=False)
    try:
        src = _tone_track(5.0)
        final = LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.04, source=src)
        deck = eng.deck_a
        deck.attach(src, 0)
        deck.set_rate(1.02)
        deck.key_lock = True
        eng._apply(SetKeyLock(deck="a", on=True, track=final, origin="ride_final"))
        assert deck.track is src, "not at the copy's rate yet: parked"
        eng._apply(SetPitch(deck="a", rate=1.04))
        assert deck.track is final
    finally:
        eng.stop()


def test_without_the_extra_nothing_is_requested(monkeypatch):
    monkeypatch.setattr("djai.engine.ramps_available", lambda: False)
    eng = Engine(stretch=True)
    try:
        assert not eng.ramps_available
        eng.deck_a.attach(_tone_track(5.0), 0)
        assert eng.request_ramp("a", [(SAMPLE_RATE, 1.01)]) is False
    finally:
        eng.stop()


def test_key_lock_off_never_asks_for_a_ramp():
    eng = Engine(stretch=True)
    try:
        eng.deck_a.attach(_tone_track(5.0), 0)
        eng.deck_a.key_lock = False
        assert eng.request_ramp("a", [(SAMPLE_RATE, 1.01)]) is False
        assert eng.request_final("a", 1.03) is False
    finally:
        eng.stop()


@needs_ramps
def test_a_ramp_keeps_its_last_steps_and_hands_over_only_at_unity():
    """Found in the soak: steps inside the stretch deadband (|rate-1| < 0.002)
    tripped the 'back to the source' rule and ping-ponged the deck off its ramp."""
    eng = Engine(stretch=False)
    try:
        src = _tone_track()
        steps = [(5 * SAMPLE_RATE, 0.999), (6 * SAMPLE_RATE, 1.0)]
        ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 0.998, steps, 7 * SAMPLE_RATE)
        deck = eng.deck_a
        deck.attach(ramp, int(5.2 * SAMPLE_RATE))
        deck.set_rate(0.999)
        eng._apply(SetPitch(deck="a", rate=0.999))
        assert deck.track is ramp, "a step inside the deadband stays on the ramp"
        eng._apply(SetPitch(deck="a", rate=1.0))
        assert deck.track is src, "landing on 1.0 hands over to the source"
    finally:
        eng.stop()


# --- found by /review (2026-09-25) ---------------------------------------------------


def test_a_ride_copy_arriving_after_key_lock_went_off_leaves_it_off():
    eng = Engine(stretch=False)
    try:
        src = _tone_track(5.0)
        final = LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.04, source=src)
        deck = eng.deck_a
        deck.attach(src, 0)
        deck.set_rate(1.04)
        deck.key_lock = False
        eng._apply(SetKeyLock(deck="a", on=True, track=final, origin="ride_final"))
        assert deck.key_lock is False and deck.track is src
        assert eng._finals["a"] is None
    finally:
        eng.stop()


@needs_ramps
def test_a_deck_whose_rate_stops_matching_its_ramp_leaves_it():
    """A cancelled step (or a jump) must not let the ramp pitch-step at bar lines."""
    src = _tone_track()
    steps = [(5 * SAMPLE_RATE, 1.02), (6 * SAMPLE_RATE, 1.04)]
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, steps, 8 * SAMPLE_RATE)
    deck = dk.Deck("a")
    deck.attach(ramp, int(5.5 * SAMPLE_RATE))
    deck.set_rate(1.02)
    deck.playing = True
    while deck.position < 6 * SAMPLE_RATE + 3 * BLOCK * 1.02:  # the 1.04 step never comes
        deck.read(BLOCK)
    assert deck.track is src


@needs_ramps
def test_a_pitch_move_that_is_not_the_ramps_step_does_not_swap_it_in():
    eng = Engine(stretch=True)
    try:
        src = _tone_track()
        deck = eng.deck_a
        deck.attach(src, int(4.5 * SAMPLE_RATE))
        deck.key_lock = True
        eng._ramps["a"] = dk.render_ramp(
            src, 4 * SAMPLE_RATE, 1.0, [(5 * SAMPLE_RATE, 1.02)], 8 * SAMPLE_RATE)
        eng._apply(SetPitch(deck="a", rate=1.035))   # a hand on the fader
        assert deck.track is src
    finally:
        eng.stop()


@needs_ramps
def test_leaving_a_ramp_at_its_end_does_not_dip_at_small_blocks():
    """The end fade starts 1244 buffer frames from a ramp's end; at 512-frame
    blocks the old exit (2 blocks) came after it had started."""
    src = _tone_track()
    steps = [(5 * SAMPLE_RATE, 1.03)]
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, steps, 7 * SAMPLE_RATE)
    deck = dk.Deck("a")
    deck.attach(ramp, int(6 * SAMPLE_RATE))
    deck.set_rate(1.03)
    deck.set_gain(1.0, immediate=True)
    deck.playing = True
    out = []
    while deck.track is ramp:
        out.append(deck.read(BLOCK)[:, 0].copy())
    for _ in range(4):
        out.append(deck.read(BLOCK)[:, 0].copy())
    y = np.concatenate(out)
    rms = [float(np.sqrt(np.mean(y[i:i + BLOCK] ** 2))) for i in range(0, y.size - BLOCK, BLOCK)]
    assert min(rms) > 0.95 * np.median(rms), f"level dipped to {min(rms) / np.median(rms):.2f}"


@needs_ramps
def test_jumping_out_of_a_ramp_does_not_thump():
    src = _tone_track()
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, [(5 * SAMPLE_RATE, 1.02)], 8 * SAMPLE_RATE)
    deck = dk.Deck("a")
    deck.attach(ramp, int(5.5 * SAMPLE_RATE))
    deck.set_rate(1.02)
    deck.set_gain(1.0, immediate=True)
    deck.playing = True
    deck.read(BLOCK)
    deck.jump(float(20 * SAMPLE_RATE))   # far past the ramp's window
    y = np.concatenate([deck.read(BLOCK)[:, 0].copy() for _ in range(4)])
    assert deck.track is src
    assert np.abs(y).max() > 0.3, "audible, so the check below means something"
    assert np.abs(np.diff(y, 2)).max() < 5e-3


@needs_ramps
def test_a_superseded_ramp_render_never_lands():
    eng = Engine(stretch=True)
    try:
        deck = eng.deck_a
        deck.attach(_tone_track(), 2 * SAMPLE_RATE)
        deck.key_lock = True
        deck.set_rate(1.02)
        first = [(3 * SAMPLE_RATE, 1.01)]
        second = [(4 * SAMPLE_RATE, 1.0)]
        assert eng.request_ramp("a", first) and eng.request_ramp("a", second)
        deadline = time.time() + 30
        while eng._ramper._queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.05)
        while eng._ramps["a"] is None and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        assert eng._ramps["a"] is not None
        assert eng._ramps["a"].seg_frames[-1] == float(4 * SAMPLE_RATE), "the newer plan's ramp"
    finally:
        eng.stop()


def test_all_silent_stems_flag_no_bar_sung(tmp_path):
    import json
    import soundfile as sf
    from djai import stems

    folder = stems.stems_dir("silent", tmp_path)
    folder.mkdir(parents=True)
    zero = np.zeros((8 * SAMPLE_RATE, 2), dtype=np.float32)
    for name in stems.STEM_NAMES:
        sf.write(str(folder / f"{name}.flac"), zero, SAMPLE_RATE)
    (folder / "stems.json").write_text(json.dumps({"model": stems.MODEL_NAME}), encoding="utf-8")
    ratio = stems.vocal_ratio_per_bar("silent", tmp_path, np.arange(0, 8.5, 1.0))
    assert np.all(np.isneginf(ratio))


# --- Phase 7a step 4c: a short-lead blend starts in tune --------------------------------


def _window_engine(monkeypatch):
    """An engine whose whole-track stretch never finishes, as when a cue arms
    5 s before its blend and Rubber Band needs 14-20 s."""
    from djai.commands import LoadTrack

    e = Engine(blocksize=BLOCK)
    monkeypatch.setattr(e._stretcher, "request", lambda *a, **k: None)
    src = _tone_track(40.0)
    e.submit(LoadTrack(deck="a", track=_tone_track(40.0, 220.0), master=True))
    return e, src, LoadTrack


def _wait_window(e, name="b", timeout=30.0):
    end = time.time() + timeout
    while e._load_windows.get(name) is None and time.time() < end:
        time.sleep(0.02)
    return e._load_windows.get(name)


@needs_ramps
def test_a_short_lead_load_starts_on_the_blend_window_in_tune(monkeypatch):
    e, src, LoadTrack = _window_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        assert e.request_load_window("b", src, 1.04, start - BAR, start + 16 * BAR)
        assert _wait_window(e) is not None
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04))
        e.deck_b.gain.jump(1.0)
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track.segments is not None and e.window_loads == 1
        # The deck alone: its read output over the first bar.
        d = e.deck_b
        d.position = float(start)
        y = np.concatenate([d.read(BLOCK)[:, 0].copy() for _ in range(int(BAR / BLOCK))])
        assert float(np.percentile(np.abs(_cents(y)), 99)) < 5.0
    finally:
        e.stop()


@needs_ramps
def test_a_start_outside_the_window_does_not_use_it(monkeypatch):
    e, src, LoadTrack = _window_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_load_window("b", src, 1.04, start - BAR, start + 4 * BAR)
        assert _wait_window(e) is not None
        e.submit(LoadTrack(deck="b", track=src, start_frame=start + 8 * BAR, rate=1.04))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track is src and e.window_loads == 0
    finally:
        e.stop()


@needs_ramps
def test_the_whole_track_copy_takes_over_from_the_window(monkeypatch):
    e, src, LoadTrack = _window_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_load_window("b", src, 1.04, start - BAR, start + 16 * BAR)
        window = _wait_window(e)
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track is window
        copy = dk.LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.04, source=src)
        e.submit(SetKeyLock(deck="b", on=True, track=copy, origin="load_stretch"))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track is copy
    finally:
        e.stop()


# --- Phase 7a step 8: key-shift rescue ----------------------------------------------------

SEMI = 2 ** (1 / 12)


def _shift_engine(monkeypatch):
    from djai.commands import LoadTrack

    e = Engine(blocksize=BLOCK)
    monkeypatch.setattr(e._stretcher, "request", lambda *a, **k: None)
    e.submit(LoadTrack(deck="a", track=_tone_track(40.0, 220.0), master=True))
    return e, _tone_track(40.0), LoadTrack


def _wait(e, slot, name="b", timeout=40.0):
    end = time.time() + timeout
    while getattr(e, slot).get(name) is None and time.time() < end:
        time.sleep(0.02)
    return getattr(e, slot).get(name)


@needs_ramps
def test_a_planned_shift_plays_a_semitone_up_in_tune(monkeypatch):
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        assert e.request_key_shift("b", src, 1.04, SEMI, start - BAR)
        assert _wait(e, "_load_windows") is not None
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        d = e.deck_b
        assert d.pitch_scale == pytest.approx(SEMI) and e.key_shifts == 1
        d.position = float(start)
        d.set_gain(1.0, immediate=True)  # the deck gain defaults to 0
        y = np.concatenate([d.read(BLOCK)[:, 0].copy() for _ in range(int(BAR / BLOCK))])
        assert float(np.percentile(np.abs(_cents(y) - 100.0), 99)) < 5.0
    finally:
        e.stop()


@needs_ramps
def test_a_shift_lands_on_a_deck_already_cued_with_the_same_record(monkeypatch):
    """The real order: the track is cued (paused) first, then the blend's load
    arrives with the shift. The deck must know its key, or the glide after the
    blend renders unshifted and jumps back (ear check, 7_after_keyshift)."""
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, play=False))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        e.request_key_shift("b", src, 1.04, SEMI, start - BAR)
        _wait(e, "_load_windows")
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.pitch_scale == pytest.approx(SEMI)
        assert e.deck_b.track.pitch_scale == pytest.approx(SEMI)
    finally:
        e.stop()


@needs_ramps
def test_a_shift_that_misses_its_load_plays_unshifted_and_is_counted(monkeypatch):
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        e.submit(LoadTrack(deck="b", track=src, start_frame=10 * SAMPLE_RATE, rate=1.04,
                           pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.pitch_scale == 1.0 and e.key_shift_misses == 1
    finally:
        e.stop()


@needs_ramps
def test_the_glide_home_keeps_the_shift(monkeypatch):
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_key_shift("b", src, 1.04, SEMI, start - BAR)
        _wait(e, "_load_windows")
        home = _wait(e, "_shift_home")
        assert home is not None and home.stretch_rate == 1.0
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        e.submit(SetPitch(deck="b", rate=1.0))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track is home, "at its own tempo, still in the shifted key"
    finally:
        e.stop()


@needs_ramps
def test_a_late_unshifted_copy_never_replaces_a_shift(monkeypatch):
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_key_shift("b", src, 1.04, SEMI, start - BAR)
        _wait(e, "_load_windows")
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        shifted = e.deck_b.track
        copy = dk.LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.04, source=src)
        e.submit(SetKeyLock(deck="b", on=True, track=copy, origin="load_stretch"))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track is shifted
    finally:
        e.stop()


@needs_ramps
def test_key_lock_off_drops_the_shift(monkeypatch):
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_key_shift("b", src, 1.04, SEMI, start - BAR)
        _wait(e, "_load_windows")
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.04, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        e.submit(SetKeyLock(deck="b", on=False))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.pitch_scale == 1.0 and e.deck_b.track is src
    finally:
        e.stop()


@needs_ramps
def test_a_step_a_moment_before_its_segment_still_takes_the_ramp():
    """7a soak: a squeezed glide's step fired a few ms before its segment in
    the new ramp; the swap missed, and the deck played 580 ms off its rate
    until the next step. A segment starting within the look-ahead counts."""
    from djai import engine as engine_mod

    eng = Engine(stretch=True)
    try:
        src = _tone_track()
        deck = eng.deck_a
        deck.key_lock = True
        ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, [(5 * SAMPLE_RATE, 1.02)], 8 * SAMPLE_RATE)
        early = engine_mod.RAMP_SWAP_LOOKAHEAD_S * SAMPLE_RATE / 5
        deck.attach(src, int(5 * SAMPLE_RATE - early))
        eng._ramps["a"] = ramp
        eng._apply(SetPitch(deck="a", rate=1.02))
        assert deck.track is ramp, "a few ms early still lands on the ramp"
        deck.attach(src, int(4.5 * SAMPLE_RATE))  # half a second early: not its step yet
        eng._ramps["a"] = ramp
        eng._apply(SetPitch(deck="a", rate=1.02))
        assert deck.track is src
    finally:
        eng.stop()


@needs_ramps
def test_a_step_landing_just_before_its_segment_stays_on_the_ramp():
    """7a soak: a squeezed glide's step fired 0.34 frames before its segment;
    the deck compared the new rate with the previous segment, left the ramp,
    and played 580 ms off its rate until the next step."""
    src = _tone_track()
    steps = [(5 * SAMPLE_RATE, 1.02), (6 * SAMPLE_RATE, 1.04)]
    ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0, steps, 8 * SAMPLE_RATE)
    deck = dk.Deck("a")
    deck.attach(ramp, int(6 * SAMPLE_RATE) - 1)  # a frame early
    deck.set_rate(1.04)
    deck.playing = True
    for _ in range(4):
        deck.read(BLOCK)
    assert deck.track is ramp


@needs_ramps
def test_a_late_whole_track_copy_does_not_replace_a_glide_ramp():
    """7a soak: a cue's stretch copy (1.0155x) finished while the deck glided
    home on its ramp, still near that rate; it replaced the ramp and the deck
    played off its rate until the next step (1.0-1.6 s). Only a one-rate
    blend window gives way to the whole-track copy."""
    eng = Engine(stretch=True)
    try:
        src = _tone_track()
        deck = eng.deck_a
        deck.key_lock = True
        ramp = dk.render_ramp(src, 4 * SAMPLE_RATE, 1.0155,
                              [(5 * SAMPLE_RATE, 1.0126), (6 * SAMPLE_RATE, 1.0097)], 8 * SAMPLE_RATE)
        deck.attach(ramp, int(5.2 * SAMPLE_RATE))
        deck.set_rate(1.0126)
        copy = LoadedTrack(analysis=src.analysis, audio=src.audio, stretch_rate=1.0155, source=src)
        eng._apply(SetKeyLock(deck="a", on=True, track=copy, origin="load_stretch"))
        assert deck.track is ramp
    finally:
        eng.stop()


@needs_ramps
def test_a_stem_swap_back_to_the_master_keeps_the_shift_at_its_own_tempo(monkeypatch):
    """Round 4 (Low -> Animals echo out, "weird pitch change"): a shifted deck
    at 1.0x went back from its instrumental to the raw source, a semitone down."""
    from djai.commands import SwapStems
    e, src, LoadTrack = _shift_engine(monkeypatch)
    try:
        start = 10 * SAMPLE_RATE
        e.request_key_shift("b", src, 1.0, SEMI, start - BAR)
        _wait(e, "_load_windows")
        e.submit(LoadTrack(deck="b", track=src, start_frame=start, rate=1.0, pitch_scale=SEMI))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track.pitch_scale == pytest.approx(SEMI)
        e.submit(SwapStems(deck="b", mix="original", track=src))
        e.callback(np.zeros((BLOCK, CHANNELS), np.float32), BLOCK, None, None)
        assert e.deck_b.track.pitch_scale == pytest.approx(SEMI), "still in the shifted key"
    finally:
        e.stop()
