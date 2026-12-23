"""Phase 3: separated stems, cached offline, swapped in on a bar line.

THREADING CONTEXT: main thread (pytest). No separation runs here -- the model
is a 300 MB download and minutes of GPU time -- so the cache is written with
known synthetic stems and every number is checked against what was written.
One test does run the real model, and skips when it is not installed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from djai import cli, phrase
from djai import stems as stems_mod
from djai import transition as tr
from djai.commands import StartTransition, SwapStems
from djai.deck import SAMPLE_RATE, LoadedTrack
from djai.engine import Engine
from tests.test_engine import drive, loud_track
from tests.test_integration import log_events, make_analysis, seek_near_mix_out
from tests.test_integration import session as _session_fixture

session = _session_fixture

BLOCK = 512


def write_stems(analysis, cache_dir, gain=1.0, seconds=None, level=None):
    """A cache entry whose four stems are one steady tone each."""
    seconds = seconds or analysis.duration_s
    level = level or {"drums": 0.4, "bass": 0.3, "other": 0.2, "vocals": 0.1}
    folder = stems_mod.stems_dir(analysis.track_id, cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    manifest = {"model": stems_mod.MODEL_NAME, "track_id": analysis.track_id,
                "title": analysis.title, "sample_rate": SAMPLE_RATE,
                "duration_s": seconds, "gain": gain, "stems": {}}
    for i, name in enumerate(stems_mod.STEM_NAMES):
        wave = (level[name] * np.sin(2 * np.pi * (110 * (i + 1)) * t)).astype(np.float32)
        data = np.stack([wave, wave], axis=1)
        path = folder / f"{name}.flac"
        sf.write(str(path), data * gain, SAMPLE_RATE, subtype="PCM_16")
        manifest["stems"][name] = {"peak": float(level[name]), "bytes": path.stat().st_size}
    (folder / "stems.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def loaded(analysis, seconds=None):
    base = loud_track(300.0, analysis.bpm, seconds or analysis.duration_s)
    return LoadedTrack(analysis=analysis, audio=base.audio)


@pytest.fixture
def track(tmp_path):
    p = tmp_path / "t.wav"
    p.write_bytes(b"placeholder")
    return make_analysis("stemmy", 128.0, "8A", 0.5, p)


# --- the cache ------------------------------------------------------------------


def test_stems_are_found_by_the_tracks_content_hash(track, tmp_path):
    assert stems_mod.cached(track.track_id, tmp_path) is None
    write_stems(track, tmp_path)
    manifest = stems_mod.cached(track.track_id, tmp_path)
    assert manifest is not None and set(manifest["stems"]) == set(stems_mod.STEM_NAMES)


def test_a_cache_entry_from_another_model_is_not_used(track, tmp_path):
    write_stems(track, tmp_path)
    path = stems_mod.manifest_path(track.track_id, tmp_path)
    manifest = json.loads(path.read_text())
    manifest["model"] = "something-else"
    path.write_text(json.dumps(manifest))
    assert stems_mod.cached(track.track_id, tmp_path) is None


def test_a_missing_stem_file_invalidates_the_entry(track, tmp_path):
    write_stems(track, tmp_path)
    (stems_mod.stems_dir(track.track_id, tmp_path) / "bass.flac").unlink()
    assert stems_mod.cached(track.track_id, tmp_path) is None


# --- sung words (Phase 7b) -------------------------------------------------------


def write_words(analysis, cache_dir, manifest, words, **stamp):
    out = {"stems_created": manifest.get("created"),
           "vocals_bytes": manifest["stems"]["vocals"]["bytes"], "words": words}
    out.update(stamp)
    (stems_mod.stems_dir(analysis.track_id, cache_dir) / "words.json").write_text(
        json.dumps(out), encoding="utf-8")


def test_words_made_from_the_stems_on_disk_are_read(track, tmp_path):
    manifest = write_stems(track, tmp_path)
    assert stems_mod.words(track.track_id, tmp_path) is None  # never transcribed
    word = {"w": "love", "s": 12.34, "e": 12.71, "p": 0.9, "l": 0}
    write_words(track, tmp_path, manifest, [word])
    assert stems_mod.words(track.track_id, tmp_path) == [word]


def test_words_from_other_stems_are_ignored_not_trusted(track, tmp_path):
    manifest = write_stems(track, tmp_path)
    write_words(track, tmp_path, manifest, [{"w": "x", "s": 1.0, "e": 1.2, "p": 1.0, "l": 0}],
                vocals_bytes=manifest["stems"]["vocals"]["bytes"] + 1)
    assert stems_mod.words(track.track_id, tmp_path) is None
    write_words(track, tmp_path, manifest, [], stems_created="2020-01-01T00:00:00+00:00")
    assert stems_mod.words(track.track_id, tmp_path) is None


def test_words_that_failed_their_timing_check_are_not_used(track, tmp_path):
    """A misread language or a vocal chop: words far from the sung audio."""
    manifest = write_stems(track, tmp_path)
    word = {"w": "x", "s": 1.0, "e": 1.2, "p": 1.0, "l": 0}
    write_words(track, tmp_path, manifest, [word], trusted=False)
    assert stems_mod.words(track.track_id, tmp_path) is None
    write_words(track, tmp_path, manifest, [word], trusted=True)
    assert stems_mod.words(track.track_id, tmp_path) == [word]


def test_an_unreadable_words_file_means_no_words(track, tmp_path):
    write_stems(track, tmp_path)
    (stems_mod.stems_dir(track.track_id, tmp_path) / "words.json").write_text("{not json")
    assert stems_mod.words(track.track_id, tmp_path) is None


# --- building a mix --------------------------------------------------------------


def from_stems(analysis, cache_dir, residual: float = 0.0) -> LoadedTrack:
    """The track as a deck would hold it: its own stems summed, plus what no
    stem carries (a quiet noise floor standing in for reverb tails and air)."""
    folder = stems_mod.stems_dir(analysis.track_id, cache_dir)
    gain = float(stems_mod.cached(analysis.track_id, cache_dir)["gain"])
    total = sum(sf.read(str(folder / f"{n}.flac"), dtype="float32", always_2d=True)[0]
                for n in stems_mod.STEM_NAMES) / gain
    if residual:
        total = total + residual * np.random.default_rng(0).standard_normal(total.shape)
    audio = np.vstack([total, np.zeros((2, 2))]).astype(np.float32)
    return LoadedTrack(analysis=analysis, audio=audio)


def energy_at(audio, freq):
    seg = audio[SAMPLE_RATE: 2 * SAMPLE_RATE, 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, 1 / SAMPLE_RATE)
    return float(spec[np.argmin(np.abs(freqs - freq))])


def test_a_mix_is_the_original_minus_the_stems_it_removes(track, tmp_path):
    """Phase 7a D11: the rewritten summing test. Same separation as before --
    the vocals tone (440 Hz) in the acapella and not the instrumental, the drums
    tone (110 Hz) the other way -- and now the instrumental keeps what no stem
    carries, and adds back up to the original."""
    write_stems(track, tmp_path, seconds=30.0)
    full = from_stems(track, tmp_path, residual=0.01)
    instrumental = stems_mod.load_mix(full, tmp_path, "instrumental")
    acapella = stems_mod.load_mix(full, tmp_path, "acapella")

    assert instrumental is not None and acapella is not None
    assert energy_at(acapella.audio, 440.0) > 10 * energy_at(instrumental.audio, 440.0)
    assert energy_at(instrumental.audio, 110.0) > 10 * energy_at(acapella.audio, 110.0)

    # Reconstruction, from the cached files as load_mix reads them: mix plus
    # its removed stem is the original within -60 dB.
    vocals = stems_mod.load_mix(full, tmp_path, "acapella").audio
    back = instrumental.audio + vocals
    err = back[:-2] - full.audio[:-2]
    ratio_db = 10 * np.log10(np.mean(err ** 2) / np.mean(full.audio[:-2] ** 2))
    assert ratio_db < -60.0, f"reconstruction {ratio_db:.1f} dB"

    # The residual survives: the old summed instrumental had none of it.
    noise = full.audio[:-2, 0] - sum(
        sf.read(str(stems_mod.stems_dir(track.track_id, tmp_path) / f"{n}.flac"),
                dtype="float32", always_2d=True)[0][:, 0] for n in stems_mod.STEM_NAMES)
    kept = float(np.corrcoef(instrumental.audio[:-2, 0] - sum(
        sf.read(str(stems_mod.stems_dir(track.track_id, tmp_path) / f"{n}.flac"),
                dtype="float32", always_2d=True)[0][:, 0] for n in ("drums", "bass", "other")),
        noise)[0, 1])
    assert kept > 0.99


def test_a_multi_stem_mix_leaves_no_inverted_residue(track, tmp_path):
    """D6: vocals_and_other removes drums and bass, both from one model -- no
    trace of either survives, upright or upside down."""
    write_stems(track, tmp_path, seconds=30.0)
    full = from_stems(track, tmp_path)
    mix = stems_mod.load_mix(full, tmp_path, "vocals_and_other")
    for freq in (110.0, 220.0):  # drums, bass
        assert energy_at(mix.audio, freq) < 0.01 * energy_at(full.audio, freq)
    for freq in (330.0, 440.0):  # other, vocals: untouched
        assert energy_at(mix.audio, freq) == pytest.approx(energy_at(full.audio, freq), rel=0.02)


def test_stems_from_two_models_are_summed_not_subtracted(track, tmp_path):
    """D6: if vocals came from another separator, drums_only (which removes
    vocals and other) is summed from the drums stem as before."""
    write_stems(track, tmp_path, seconds=30.0)
    path = stems_mod.manifest_path(track.track_id, tmp_path)
    manifest = json.loads(path.read_text())
    manifest["stems"]["vocals"]["source_model"] = "roformer"
    path.write_text(json.dumps(manifest))
    full = from_stems(track, tmp_path, residual=0.01)
    assert not stems_mod._one_model(manifest, ["bass", "other", "vocals"])
    assert stems_mod._one_model(manifest, ["drums", "bass"])
    drums = stems_mod.load_mix(full, tmp_path, "drums_only")
    only = sf.read(str(stems_mod.stems_dir(track.track_id, tmp_path) / "drums.flac"),
                   dtype="float32", always_2d=True)[0]
    assert np.allclose(drums.audio[:only.shape[0]], only, atol=1e-6), "the drums stem, summed"


def test_a_mix_plays_at_the_decks_loudness(tmp_path):
    """A stem comes back at the level the deck plays the track at: the file's
    level times its loudness-normalisation gain, not the file's raw level."""
    loud = make_analysis("normalised", 128.0, "8A", 0.5, tmp_path / "n.wav")
    object.__setattr__(loud, "track_gain_db", -6.0)
    write_stems(loud, tmp_path, seconds=30.0)
    raw = from_stems(loud, tmp_path)
    deck_audio = LoadedTrack(analysis=loud, audio=raw.audio * np.float32(10 ** (-6 / 20)))
    acapella = stems_mod.load_mix(deck_audio, tmp_path, "acapella")
    assert energy_at(acapella.audio, 440.0) == pytest.approx(
        energy_at(deck_audio.audio, 440.0), rel=0.02)


def test_the_stored_gain_is_undone_so_levels_come_back(track, tmp_path):
    write_stems(track, tmp_path, gain=1.0)
    plain = stems_mod.load_mix(loaded(track), tmp_path, "acapella")
    write_stems(track, tmp_path, gain=0.5)
    scaled = stems_mod.load_mix(loaded(track), tmp_path, "acapella")
    a = float(np.max(np.abs(plain.audio)))
    b = float(np.max(np.abs(scaled.audio)))
    assert b == pytest.approx(a, rel=0.02), "a stem written with headroom plays as loud"


def test_a_mix_is_never_louder_than_the_master_it_came_from(track, tmp_path):
    """Stems can be far louder than the limited mix they came from: one track's
    drums peaked at 14.2, another spends 14.5 s above 1.0. Handing that to the
    limiter would be a level the track never had, and the swap would jump."""
    write_stems(track, tmp_path, level={"drums": 3.0, "bass": 2.0,
                                        "other": 1.0, "vocals": 0.5}, gain=0.25)
    full = loaded(track)
    original_peak = float(np.max(np.abs(full.audio)))
    mix = stems_mod.load_mix(full, tmp_path, "instrumental")
    assert float(np.max(np.abs(mix.audio))) <= original_peak * 1.001


def test_a_quieter_mix_is_left_quiet(track, tmp_path):
    """An acapella is quieter than the master, and must stay that way."""
    write_stems(track, tmp_path, level={"drums": 0.5, "bass": 0.5,
                                        "other": 0.5, "vocals": 0.05})
    full = loaded(track)
    mix = stems_mod.load_mix(full, tmp_path, "acapella")
    assert float(np.max(np.abs(mix.audio))) < 0.2 * float(np.max(np.abs(full.audio)))


def test_a_mix_keeps_the_tracks_own_analysis_so_a_deck_will_take_it(track, tmp_path):
    write_stems(track, tmp_path)
    full = loaded(track)
    mix = stems_mod.load_mix(full, tmp_path, "no_bass")
    assert mix.analysis is full.analysis
    assert mix.audio.shape == full.audio.shape
    assert mix.audio.dtype == np.float32


def test_no_stems_means_no_mix(track, tmp_path):
    assert stems_mod.load_mix(loaded(track), tmp_path, "instrumental") is None


def test_an_unknown_mix_is_a_programming_error(track, tmp_path):
    write_stems(track, tmp_path)
    with pytest.raises(ValueError, match="unknown stem mix"):
        stems_mod.load_mix(loaded(track), tmp_path, "just_the_triangle")


# --- the swap ---------------------------------------------------------------------


def test_the_engine_swaps_a_stem_mix_under_the_playhead(track, tmp_path):
    write_stems(track, tmp_path)
    engine = Engine(blocksize=BLOCK)
    full = loaded(track, seconds=30.0)
    engine.submit(cli.LoadTrack(deck="a", track=full, master=True))
    engine.deck_a.gain.jump(1.0)
    drive(engine, 4, BLOCK)
    position = engine.deck_a.position
    mix = stems_mod.load_mix(full, tmp_path, "acapella")

    engine.submit(SwapStems(deck="a", mix="acapella", track=mix))
    drive(engine, 4, BLOCK)

    assert engine.deck_a.track is mix, "the deck is playing the stem mix"
    assert engine.deck_a.position > position, "and the playhead carried on"
    assert engine.deck_a.track.analysis is track
    engine.stop()


def test_a_mix_of_another_track_is_refused(track, tmp_path):
    other = make_analysis("elsewhere", 124.0, "9A", 0.5, tmp_path / "o.wav")
    engine = Engine(blocksize=BLOCK)
    mine = loaded(track, seconds=30.0)
    engine.submit(cli.LoadTrack(deck="a", track=mine, master=True))
    drive(engine, 2, BLOCK)

    engine.submit(SwapStems(deck="a", mix="acapella", track=loaded(other, seconds=30.0)))
    drive(engine, 2, BLOCK)

    assert engine.deck_a.track is mine, "a mix for other music must not land"
    engine.stop()


# --- Phase 7a step 1: a stem mix follows its deck's tempo and pitch -----------------

from djai import deck as dk  # noqa: E402
from tests.test_keylock_ramps import _cents, _tone_track, needs_ramps  # noqa: E402

STRETCHED = 1.04  # a 4% match: 68 cents off if a mix plays resampled


def _clicks(seconds: float = 40.0, bpm: float = 128.0) -> LoadedTrack:
    """A mix that is one click per beat, for timing the render."""
    base = _tone_track(seconds)
    audio = np.zeros_like(base.audio)
    for t in np.arange(0.0, seconds - 0.1, 60.0 / bpm):
        a = int(t * SAMPLE_RATE)
        audio[a:a + 32] = 0.8
    return LoadedTrack(analysis=base.analysis, audio=audio)


def _play_window(window: LoadedTrack, at: int, rate: float, blocks: int) -> np.ndarray:
    deck = dk.Deck("a")
    deck.attach(window, at)
    deck.set_rate(rate)
    deck.set_gain(1.0, immediate=True)
    deck.playing = True
    return np.concatenate([deck.read(BLOCK)[:, 0].copy() for _ in range(blocks)]), deck


@needs_ramps
def test_a_render_transposes_by_its_pitch_scale():
    """D4: a key-shifted deck's mix is rendered in the shifted key."""
    src = _tone_track(12.0)
    up = dk.render_ramp(src, 0, 1.0, [], 10 * SAMPLE_RATE, pitch_scale=2 ** (1 / 12))
    cents = _cents(up.audio[SAMPLE_RATE: 8 * SAMPLE_RATE, 0])
    assert abs(float(np.median(cents)) - 100.0) < 5.0
    assert up.pitch_scale == pytest.approx(2 ** (1 / 12))


@needs_ramps
def test_a_mix_rendered_at_the_decks_tempo_keeps_its_pitch_and_its_tail():
    """SC1/D3: on a key-locked deck at 1.04 the mix plays at its own pitch, for
    the whole window it was rendered for -- no resampling, no trimmed tail."""
    mix = _tone_track(40.0)
    start, end = 4 * SAMPLE_RATE, 30 * SAMPLE_RATE
    window = dk.render_ramp(mix, start, STRETCHED, [], end)
    assert window.window_end >= end - 2 * SAMPLE_RATE * STRETCHED, "the tail is covered"
    out, deck = _play_window(window, start + SAMPLE_RATE, STRETCHED, 1500)
    cents = _cents(out[SAMPLE_RATE:])
    assert float(np.percentile(np.abs(cents), 99)) < 5.0
    assert deck.track is window, "it stayed on the render the whole way"


@needs_ramps
def test_a_rendered_mix_keeps_the_beat_within_2_ms():
    mix = _clicks(40.0)
    start, end = 4 * SAMPLE_RATE, 30 * SAMPLE_RATE
    window = dk.render_ramp(mix, start, STRETCHED, [], end)
    at = start + SAMPLE_RATE
    out, _ = _play_window(window, at, STRETCHED, 1200)
    period = 60.0 / 128.0 * SAMPLE_RATE
    errors = []
    for k in range(int(np.ceil(at / period)), int((at + out.size * STRETCHED) / period) - 1):
        want = (k * period - at) / STRETCHED  # output frame where beat k should land
        a, b = int(want) - 400, int(want) + 400
        if a < 0 or b > out.size:
            continue
        got = a + int(np.argmax(np.abs(out[a:b])))
        errors.append(abs(got - want) / SAMPLE_RATE * 1000.0)
    assert errors and max(errors) < 2.0, f"worst beat {max(errors):.2f} ms"


@needs_ramps
def test_a_supervisor_nudge_does_not_throw_the_deck_off_a_rendered_mix():
    """The drift monitor bends the rate up to 0.5%; a flat window takes that."""
    mix = _tone_track(40.0)
    window = dk.render_ramp(mix, 4 * SAMPLE_RATE, STRETCHED, [], 30 * SAMPLE_RATE)
    _, deck = _play_window(window, 5 * SAMPLE_RATE, STRETCHED * 1.004, 400)
    assert deck.track is window


@needs_ramps
def test_the_stem_worker_renders_on_its_own_thread_and_hands_the_window_back():
    """D12: stem renders run on their own worker, not the glide/ride one."""
    import threading
    import time

    engine = Engine(blocksize=BLOCK)
    try:
        assert engine.stem_renders_available
        got, where = [], []
        mix = _tone_track(20.0)
        ok = engine.request_stem_render(
            mix, 2 * SAMPLE_RATE, STRETCHED, 12 * SAMPLE_RATE, 1.0,
            on_ready=lambda w: (got.append(w), where.append(threading.current_thread().name)),
        )
        assert ok
        deadline = time.time() + 30.0
        while not got and time.time() < deadline:
            time.sleep(0.05)
        assert got and got[0].segments is not None and got[0].stretch_rate == STRETCHED
        assert where == ["djai-stem-render"]
        assert engine._ramper.completed == 0, "the glide/ride worker was not used"
    finally:
        engine.stop()


def test_back_to_the_full_track_on_a_key_locked_deck_is_the_stretched_copy():
    """The "original" move at a blend's end used to put the raw source back,
    which a key-locked deck at 1.04 plays resampled."""
    from tests.test_stretch import musical, wait_for_stretch

    engine = Engine(blocksize=BLOCK)
    try:
        track = musical(seconds=8.0)
        engine.submit(cli.LoadTrack(deck="a", track=track, rate=STRETCHED, master=True))
        copy = wait_for_stretch(engine, track, STRETCHED, timeout=60.0)
        assert copy is not None
        drive(engine, 2, BLOCK)
        mix = LoadedTrack(analysis=track.analysis, audio=track.audio * 0.5)
        engine.submit(SwapStems(deck="a", mix="acapella", track=mix))
        drive(engine, 2, BLOCK)
        engine.submit(SwapStems(deck="a", mix="original", track=track))
        drive(engine, 2, BLOCK)
        assert engine.deck_a.track is copy
    finally:
        engine.stop()


def _move(session, deck_frame_s: float, rate: float = STRETCHED) -> dict:
    return {"deck": session.live_deck, "mix": "no_bass",
            "deck_frame": float(session.engine.deck(session.live_deck).position
                                + deck_frame_s * SAMPLE_RATE),
            "end_frame": float(session.engine.deck(session.live_deck).position
                               + (deck_frame_s + 30.0) * SAMPLE_RATE),
            "rate": rate, "reason": "test"}


@pytest.fixture
def renders(session, tmp_path, monkeypatch):
    """The session's engine with stem renders stubbed: records each request and
    answers it as the test says (landed, failed, or no slot)."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    monkeypatch.setattr(type(session.engine), "stem_renders_available",
                        property(lambda self: True))
    calls = {"mode": "land", "requests": []}

    def fake(mix, start, rate, end, pitch_scale, on_ready, on_failed=None):
        calls["requests"].append((start, rate, end, pitch_scale))
        if calls["mode"] == "full":
            return False
        if calls["mode"] == "fail":
            on_failed()
        else:
            on_ready(LoadedTrack(analysis=mix.analysis, audio=mix.audio,
                                 stretch_rate=rate))
        return True

    monkeypatch.setattr(session.engine, "request_stem_render", fake)
    return calls


def test_a_move_on_a_stretched_key_locked_deck_is_rendered_first(session, renders):
    live = session.engine.deck(session.live_deck)
    assert live.key_lock
    move = _move(session, 10.0)
    session._run_stem_moves([move], {session.live_deck: live.track})
    assert len(renders["requests"]) == 1
    start, rate, end, _ = renders["requests"][0]
    assert rate == STRETCHED and start < move["deck_frame"] < end
    swaps = [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]
    assert swaps and swaps[0].track.stretch_rate == STRETCHED


def test_a_move_at_the_decks_own_tempo_is_not_rendered(session, renders):
    live = session.engine.deck(session.live_deck)
    session._run_stem_moves([_move(session, 10.0, rate=1.0)], {session.live_deck: live.track})
    assert renders["requests"] == []
    assert [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]


@pytest.mark.parametrize("mode, why", [
    ("full", "no stem render slot"),
    ("fail", "could not be rendered"),
])
def test_a_move_that_cannot_be_rendered_is_skipped_and_logged(session, renders, mode, why):
    renders["mode"] = mode
    live = session.engine.deck(session.live_deck)
    session._run_stem_moves([_move(session, 10.0)], {session.live_deck: live.track})
    assert not [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]
    skipped = [e for e in log_events(session) if e["event"] == "stem_move_skipped"]
    assert skipped and why in skipped[-1]["action"]


def test_a_render_that_lands_too_late_is_skipped(session, renders):
    live = session.engine.deck(session.live_deck)
    session._run_stem_moves([_move(session, 0.1)], {session.live_deck: live.track})
    assert not [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]
    skipped = [e for e in log_events(session) if e["event"] == "stem_move_skipped"]
    assert skipped and "not ready in time" in skipped[-1]["action"]


# --- transitions ------------------------------------------------------------------


def stem_all(session, cache_dir):
    for analysis in session.crate:
        write_stems(analysis, cache_dir, seconds=analysis.duration_s)


def test_a_vocal_clash_becomes_a_stem_move_not_a_cut(session, tmp_path, monkeypatch):
    """The brief's rule: vocals that would clash are moved out by stem, and the
    blend survives."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    for analysis in session.crate:
        object.__setattr__(analysis, "vocal_bars", [[0, int(analysis.mix_out_bar)]])
        object.__setattr__(analysis, "vocal_fraction", 0.9)

    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    assert session.arm_transition() is not None

    events = [e["event"] for e in log_events(session)]
    assert "vocal_clash_avoided" in events
    assert "vocal_clash_fallback" not in events, "no cut"
    assert session.last_transition_choice[0] != "cut"
    moves = [m for m in session.stem_moves if m["mix"] == "instrumental"]
    assert moves and moves[0]["deck"] == session.live_deck


def test_an_acapella_goes_over_the_incoming_instrumental(session, tmp_path):
    """Deck A is singing, deck B has no vocals of its own: the voice carries
    over the incoming track rather than both playing full."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    live = session.engine.deck(session.live_deck).track.analysis
    object.__setattr__(live, "vocal_bars", [[0, int(live.mix_out_bar)]])
    object.__setattr__(live, "vocal_fraction", 0.9)
    for analysis in session.crate:
        if analysis is not live:
            object.__setattr__(analysis, "vocal_bars", [])
            object.__setattr__(analysis, "vocal_fraction", 0.0)

    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    assert session.arm_transition() is not None

    # 7a D7: over a 16-bar blend the bare acapella would run far past 4 bars,
    # which sounds watery with any separator, so the pair is not planned and
    # deck A plays its whole track. (Short acapellas: test_a_short_acapella_*.)
    moves = {(m["deck"], m["mix"]) for m in session.stem_moves}
    assert (session.live_deck, "acapella") not in moves
    assert (session.cued_deck(), "instrumental") not in moves
    skipped = [e for e in log_events(session) if e["event"] == "stem_move_skipped"
               and e.get("trigger") == "acapella"]
    assert skipped and "watery" in skipped[0]["action"]


def test_the_planned_moves_reach_the_scheduler_as_bar_aligned_swaps(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    for analysis in session.crate:  # both sing: a vocal handoff moves stems
        object.__setattr__(analysis, "vocal_bars", [[0, 400]])
        object.__setattr__(analysis, "vocal_fraction", 0.9)
    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    session.arm_transition()
    assert session.stem_moves, "a vocal clash is handed over with stems"

    # The worker decodes four FLACs per mix, which takes seconds of wall time,
    # so this waits on the clock rather than on a tight loop that never yields.
    import time

    deadline = time.monotonic() + 30.0
    swaps: list = []
    while time.monotonic() < deadline:
        swaps = [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]
        if len(swaps) >= len(session.stem_moves):
            break
        time.sleep(0.1)
    assert swaps, "no stem swap was queued"
    swap = next(c for c in session.scheduler.pending() if isinstance(c, StartTransition))
    for cmd in swaps:
        assert cmd.track is not None and not cmd.is_immediate
        assert cmd.execute_at >= swap.execute_at, "a move lands inside the blend"
    kinds = {c.mix for c in swaps}
    assert "instrumental" in kinds, f"expected a vocal handoff, got {kinds}"


def test_the_bass_hand_over_mix_has_no_bass(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    live = session.engine.deck(session.live_deck)
    # The track as its stems make it: a mix is now the original minus what it
    # removes, so an original unrelated to its stems would leave that tone in.
    mix = stems_mod.load_mix(from_stems(live.track.analysis, tmp_path), tmp_path, "no_bass")
    seg = mix.audio[SAMPLE_RATE: 2 * SAMPLE_RATE, 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, 1 / SAMPLE_RATE)
    bass_bin = float(spec[np.argmin(np.abs(freqs - 220.0))])   # the bass stem's tone
    drums_bin = float(spec[np.argmin(np.abs(freqs - 110.0))])  # the drums stem's tone
    assert drums_bin > 10 * bass_bin


def test_without_stems_a_transition_is_planned_exactly_as_before(session, tmp_path):
    """Stems are an improvement to reach for, never a dependency."""
    session.cache_dir = tmp_path  # empty: no stems for anything
    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)

    assert session.arm_transition() is not None
    assert session.stem_moves == []
    assert not [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]


def test_stems_can_be_turned_off(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.stems_enabled = False
    assert not session.stems_ready(session.crate[0])
    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    session.arm_transition()
    assert session.stem_moves == []


# --- the real model ----------------------------------------------------------------


@pytest.mark.skipif(not stems_mod.available(), reason="torch/torchaudio not installed")
def test_the_real_model_separates_a_synthetic_track(tmp_path):
    """Slow (GPU), and the only test that loads the 319 MB model."""
    from tests import synth

    path = synth.render_track(tmp_path / "real.wav", bpm=128.0, bars=8, seed=4)
    analysis = make_analysis("real", 128.0, "8A", 0.5, path)
    object.__setattr__(analysis, "path", str(path))
    manifest = stems_mod.precompute(analysis, tmp_path)

    assert set(manifest["stems"]) == set(stems_mod.STEM_NAMES)
    assert 0.0 < manifest["gain"] <= 1.0
    folder = stems_mod.stems_dir(analysis.track_id, tmp_path)
    for name in stems_mod.STEM_NAMES:
        data, sr = sf.read(str(folder / f"{name}.flac"), always_2d=True)
        assert sr == 44100 and data.shape[1] == 2
        assert np.max(np.abs(data)) <= 1.0, "stored stems never clip"
    assert stems_mod.cached(analysis.track_id, tmp_path) is not None


# --- Phase 7a step 4a: the acapella never plays over nothing -------------------------


def _acapella_setup(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    live = session.engine.deck(session.live_deck).track.analysis
    object.__setattr__(live, "vocal_bars", [[0, int(live.mix_out_bar)]])
    object.__setattr__(live, "vocal_fraction", 0.9)
    for analysis in session.crate:
        if analysis is not live:
            object.__setattr__(analysis, "vocal_bars", [])
            object.__setattr__(analysis, "vocal_fraction", 0.0)
    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)


def swap_entry(session) -> float:
    load = next(c for c in session.scheduler.pending()
                if isinstance(c, cli.LoadTrack) and c.deck == session.cued_deck())
    return float(load.start_frame)


def swap_start(session, live) -> float:
    load = next(c for c in session.scheduler.pending()
                if isinstance(c, cli.LoadTrack) and c.deck == session.cued_deck())
    return float(load.anchor_frame)


def test_the_acapella_waits_for_the_incoming_low_end(session, tmp_path):
    """Transition #5: the acapella used to start on the blend's first bar, with
    deck B barely in, and the room heard the music cut out."""
    _acapella_setup(session, tmp_path)
    assert session.arm_transition() is not None
    acap = [m for m in session.stem_moves if m["mix"] == "acapella"]
    swap = next(c for c in session.scheduler.pending() if isinstance(c, StartTransition))
    live = session.engine.deck(session.live_deck)
    start = phrase.deck_frame_to_engine_frame(live, session.engine.frames_played,
                                              acap[0]["deck_frame"]) if acap else None
    repaired = [e["action"] for e in log_events(session) if e["event"] == "floor_repaired"]
    assert repaired and "held to bar" in repaired[0], repaired
    # Held past bar 0 of a 16-bar blend, the acapella would still be bare for
    # far more than 4 bars, so D7 drops the pair after the floor holds it.
    assert not acap and not [m for m in session.stem_moves if m.get("pair")]


def test_half_a_pair_that_is_late_takes_the_other_half_with_it(session, tmp_path):
    _acapella_setup(session, tmp_path)
    live = session.engine.deck(session.live_deck)
    cued = session.engine.deck(session.cued_deck())
    moves = [
        {"deck": session.live_deck, "mix": "acapella", "pair": 99, "reason": "t",
         "deck_frame": float(live.position + 20 * SAMPLE_RATE), "rate": 1.0},
        {"deck": session.cued_deck(), "mix": "instrumental", "pair": 99, "reason": "t",
         "deck_frame": float(cued.position), "rate": 1.0},  # its moment is now: late
    ]
    session._run_stem_moves(moves, {session.live_deck: live.track,
                                    session.cued_deck(): cued.track})
    assert not [c for c in session.scheduler.pending() if isinstance(c, SwapStems)]
    skipped = {e["trigger"] for e in log_events(session) if e["event"] == "stem_move_skipped"}
    assert skipped == {"acapella", "instrumental"}


def test_a_pair_on_time_lands_together(session, tmp_path):
    _acapella_setup(session, tmp_path)
    live = session.engine.deck(session.live_deck)
    cued = session.engine.deck(session.cued_deck())
    moves = [
        {"deck": session.live_deck, "mix": "acapella", "pair": 98, "reason": "t",
         "deck_frame": float(live.position + 20 * SAMPLE_RATE), "rate": 1.0},
        {"deck": session.cued_deck(), "mix": "instrumental", "pair": 98, "reason": "t",
         "deck_frame": float(cued.position + 20 * SAMPLE_RATE), "rate": 1.0},
    ]
    session._run_stem_moves(moves, {session.live_deck: live.track,
                                    session.cued_deck(): cued.track})
    from djai.commands import SetStems

    pending = session.scheduler.pending()
    swaps = {c.mix for c in pending if isinstance(c, SwapStems)}
    # D41: the incoming deck carries its live parts, so its instrumental is a
    # level; the acapella has no exact live form and stays a swap.
    levels = [c.levels for c in pending if isinstance(c, SetStems)]
    assert swaps == {"acapella"} and levels == [(0.0, 1.0, 1.0, 1.0)]


def test_incoming_moves_are_timed_on_the_masters_clock(session, tmp_path):
    """Transition #5: the incoming instrumental was skipped as "not ready in
    time" because it was timed on the incoming deck, which sits paused at its
    cue until the blend starts. Timed on the master's clock, it lands. Since
    D41 the move is a level on the deck's live parts, or a swap without them."""
    import time as _time

    from djai.commands import SetStems

    _acapella_setup(session, tmp_path)
    for analysis in session.crate:  # both sing: the vocal handoff moves deck B
        object.__setattr__(analysis, "vocal_bars", [[0, 200]])
        object.__setattr__(analysis, "vocal_fraction", 0.9)
    cued = session.engine.deck(session.cued_deck())
    cued.position = float(cued.track.audio.shape[0] - 10 * SAMPLE_RATE)  # parked past its entry
    assert session.arm_transition() is not None
    swap = next(c for c in session.scheduler.pending() if isinstance(c, StartTransition))
    deadline = _time.monotonic() + 60.0
    incoming = []
    while _time.monotonic() < deadline and not incoming:
        incoming = [c for c in session.scheduler.pending()
                    if isinstance(c, (SetStems, SwapStems)) and c.deck == session.cued_deck()]
        _time.sleep(0.1)
    assert incoming, [e for e in log_events(session) if e["event"] == "stem_move_skipped"]
    assert all(c.execute_at >= swap.execute_at for c in incoming)



def test_incoming_moves_are_timed_from_a_hot_cue_entry(session, tmp_path, monkeypatch):
    """Ear check #2, #4 (7a step 11): the blend entered deck B at a hot cue,
    but its moves were timed from the plan's mix-in, 28 s earlier in the
    track. So they landed 28 s late, off their render window, 69 c sharp."""
    from djai import transition as transition_mod

    _acapella_setup(session, tmp_path)
    for analysis in session.crate:  # both sing: the vocal handoff moves deck B
        object.__setattr__(analysis, "vocal_bars", [[0, 200]])
        object.__setattr__(analysis, "vocal_fraction", 0.9)
    incoming = session.engine.deck(session.cued_deck()).track.analysis
    cue_frame = int(incoming.mix_in * SAMPLE_RATE + 16 * 4 * incoming.beat_period * SAMPLE_RATE)
    object.__setattr__(incoming, "hot_cues", [{"index": 3, "label": "drop",
                                               "sample_position": cue_frame}])
    monkeypatch.setattr(transition_mod.TransitionParams, "hot_cue_index", lambda self: 3)
    assert session.arm_transition() is not None
    load = next(c for c in session.scheduler.pending()
                if isinstance(c, cli.LoadTrack) and c.deck == session.cued_deck())
    assert load.start_frame == cue_frame, "the blend enters at the hot cue"
    swap = next(c for c in session.scheduler.pending() if isinstance(c, StartTransition))
    moves = [m for m in session.stem_moves if m["deck"] == session.cued_deck()]
    assert moves
    for m in moves:
        expected = swap.execute_at + (m["deck_frame"] - load.start_frame) / load.rate
        assert abs(session._stem_execute_at(m["deck"], m) - expected) < SAMPLE_RATE * 0.1, m


def test_an_off_grid_hot_cue_entry_starts_on_the_beat(session, monkeypatch):
    """session_20261014_200847: Levels' cues sit 0.24 beat after its
    hand-corrected grid; deck B entered there 115 ms off and was hard-resynced."""
    from djai import phrase
    from djai import transition as transition_mod

    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    incoming = session.engine.deck(session.cued_deck()).track.analysis
    beat_frames = incoming.beat_period * SAMPLE_RATE
    on_grid = phrase.frame_at_beat(
        incoming, round(phrase.beat_at_frame(incoming, incoming.mix_in * SAMPLE_RATE)) + 64)
    object.__setattr__(incoming, "hot_cues", [{
        "index": 3, "label": "drop", "sample_position": int(on_grid + 0.242 * beat_frames)}])
    monkeypatch.setattr(transition_mod.TransitionParams, "hot_cue_index", lambda self: 3)
    assert session.arm_transition() is not None
    load = next(c for c in session.scheduler.pending()
                if isinstance(c, cli.LoadTrack) and c.deck == session.cued_deck())
    assert abs(load.start_frame - on_grid) <= 1


# --- Phase 7a step 4e: deck A's voice leaves in a breath, or fades ---------------------


def test_a_faded_mix_is_the_original_then_the_mix(track, tmp_path):
    write_stems(track, tmp_path, seconds=30.0)
    full = from_stems(track, tmp_path, residual=0.01)
    inst = stems_mod.load_mix(full, tmp_path, "instrumental")
    start, length = 8 * SAMPLE_RATE, 4 * SAMPLE_RATE
    faded = stems_mod.load_mix(full, tmp_path, "instrumental", fade=(start, length))
    assert np.allclose(faded.audio[:start], full.audio[:start], atol=1e-6), "untouched before"
    assert np.allclose(faded.audio[start + length:-2], inst.audio[start + length:-2], atol=1e-6)
    voice = [energy_at(faded.audio[start + k * SAMPLE_RATE - SAMPLE_RATE:], 440.0)
             for k in (1, 2, 3, 4)]
    assert voice == sorted(voice, reverse=True) and voice[-1] < 0.5 * voice[0], voice


def _clash_plan(session, a_vocals, b_vocals):
    """Deck A live, deck B cued; vocal bars as given, in each track's own bars."""
    from djai.phrase import TransitionPlan

    session.cache_dir = session.cache_dir
    live = session.engine.deck(session.live_deck)
    a = live.track.analysis
    object.__setattr__(a, "vocal_bars", a_vocals)
    b = session._cued.analysis
    object.__setattr__(b, "vocal_bars", b_vocals)
    start_bar = 40.0
    plan = TransitionPlan(start_frame=int(phrase.frame_at_bar(a, start_bar)), bars=16.0,
                          entry_frame_b=int(phrase.frame_at_bar(b, 0.0)))
    return live, a, plan, start_bar


def _breath_at(analysis, cache_dir, bar, beats=2):
    """Silence the vocals stem for the ``beats`` before ``bar``: a phrase end
    (D17: two beats; one is a catch-breath)."""
    path = stems_mod.stems_dir(analysis.track_id, cache_dir) / "vocals.flac"
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    line = int(phrase.frame_at_bar(analysis, bar))
    beat = int(analysis.beat_period * SAMPLE_RATE)
    data[line - beats * beat:line] = 0.0
    sf.write(str(path), data, sr, subtype="PCM_16")


def test_the_voice_hands_over_at_a_breath(session, tmp_path):
    """D3: deck A's singer finishes the line -- here a breath before blend bar
    2 -- fading over that last beat; deck B stays instrumental until then."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    _breath_at(a, tmp_path, start_bar + 2)
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    moves = session._pending_stem_moves
    exit_move = next(m for m in moves if m["deck"] == session.live_deck)
    assert "breath" in note
    fade_start, fade_len = exit_move["fade"]
    beat = a.beat_period * SAMPLE_RATE
    assert fade_len == pytest.approx(beat, rel=1e-6)
    assert phrase.bar_at_frame(a, fade_start + fade_len) == pytest.approx(start_bar + 2, abs=0.01)
    b_moves = [m for m in moves if m["deck"] == session.cued_deck()]
    assert [m["mix"] for m in b_moves] == ["instrumental", "original"]
    b = session._cued.analysis
    back = (b_moves[1]["deck_frame"] - plan.entry_frame_b) / (4 * b.beat_period * SAMPLE_RATE)
    # D10/D14 (ear check #2, #6): half a bar's rest between the two singers.
    assert back == pytest.approx(2.0 + session.VOCAL_GAP_BEATS / 4.0, abs=0.01),         "deck B's voice comes in half a bar after deck A's line ends"


def _sung(a, cache_dir, *spans, lines=None):
    """Give ``a`` a transcript of one word per ``(start_s, end_s)`` span; each
    word its own Whisper line unless ``lines`` gives their line numbers. The
    vocals stem goes quiet in every pause of 0.3 s or more between the words,
    and before the first, as a singer's does (7b: pauses are checked on it)."""
    lines = lines or list(range(len(spans)))
    write_words(a, cache_dir, stems_mod.cached(a.track_id, cache_dir),
                [{"w": f"w{i}", "s": s, "e": e, "p": 1.0, "l": n}
                 for i, ((s, e), n) in enumerate(zip(spans, lines))])
    path = stems_mod.stems_dir(a.track_id, cache_dir) / "vocals.flac"
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    ordered = sorted(spans)
    quiet = [(max(0.0, ordered[0][0] - 0.35), ordered[0][0])] if ordered else []
    quiet += [(e, n) for (_s, e), (n, _e2) in zip(ordered, ordered[1:]) if n - e >= 0.3]
    if ordered:
        quiet.append((ordered[-1][1], ordered[-1][1] + 1.0))
    for t0, t1 in quiet:
        data[int(t0 * sr):int(t1 * sr)] = 0.0
    sf.write(str(path), data, sr, subtype="PCM_16")


def _exit_fade(session, live, plan):
    session._pending_stem_moves = []
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    return note, move["fade"]


def test_a_breath_line_inside_a_word_is_no_phrase_end(session, tmp_path):
    """7b step 3: the stem dips before the line, but the transcript has the
    singer mid-word across it. Leaving there would cut the word."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [])
    _breath_at(a, tmp_path, start_bar + 2)
    line_s = phrase.frame_at_bar(a, start_bar + 2) / SAMPLE_RATE
    _sung(a, tmp_path, (line_s - 0.3, line_s + 0.3))
    note, _ = _exit_fade(session, live, plan)
    assert "breath" not in note


def _live_clash(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    return _clash_plan(session, [[0, 100]], [])


def test_a_fade_never_ends_inside_a_word(session, tmp_path):
    """7b step 3 (7a ear check: "lines cut", "cut off"): a word the exit line
    would cut is dropped whole -- the voice is gone in the gap before it."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    line_s = phrase.frame_at_bar(a, start_bar + 8) / SAMPLE_RATE
    _sung(a, tmp_path, (line_s - 0.9, line_s - 0.4), (line_s - 0.3, line_s + 0.4))
    beat = a.beat_period * SAMPLE_RATE
    start, length = session._vocal_exit(a, start_bar + 8, beat)
    assert length == pytest.approx(beat)
    # djai-perform P1.2: the 0.1 s gap between the two words is not quiet in
    # the vocals stem (the singer runs on), so the fade ends in the silence
    # before the phrase, not in the transcript's gap.
    end = start + length
    assert end / SAMPLE_RATE <= line_s - 0.3 + 1e-3
    assert not stems_mod.voice_at(a.track_id, tmp_path, end)
    assert session._word_across(stems_mod.words(a.track_id, tmp_path), end) is None


def test_a_note_held_over_the_line_is_let_finish(session, tmp_path):
    """More than a bar back to the gap before it: the word ends the voice."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    line_s = phrase.frame_at_bar(a, start_bar + 8) / SAMPLE_RATE
    _sung(a, tmp_path, (line_s - 1.5 * 4 * a.beat_period, line_s + 0.6))
    start, length = session._vocal_exit(a, start_bar + 8, 4 * a.beat_period * SAMPLE_RATE)
    # Ends at the word's end, or just inside the silence after it (P1.2).
    assert line_s + 0.6 - 1e-3 <= (start + length) / SAMPLE_RATE <= line_s + 0.65


def _a_sung_verse(a, cache_dir, start_bar, pauses_at):
    """Words every half second over 16 bars, a 0.6 s pause after each time in ``pauses_at``."""
    t0 = phrase.frame_at_bar(a, start_bar) / SAMPLE_RATE
    t1 = phrase.frame_at_bar(a, start_bar + 16) / SAMPLE_RATE
    spans, t = [], t0
    while t < t1:
        end = t + 0.4
        spans.append((t, end))
        t = end + (0.6 if any(abs(end - p) < 0.25 for p in pauses_at) else 0.1)
    _sung(a, cache_dir, *spans)
    return spans


def test_with_no_breath_the_voice_finishes_its_sung_line(session, tmp_path):
    """7b D26 (ear check #6, #10: "cuts off the vocals"): no breath in the
    stem, but the words show where a line ends -- the voice finishes the line
    ending nearest the middle of the blend and fades over the pause after it."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    object.__setattr__(session._cued.analysis, "vocal_bars", [[0, 40]])
    middle = phrase.frame_at_bar(a, start_bar + 8) / SAMPLE_RATE
    spans = _a_sung_verse(a, tmp_path, start_bar, [middle - 3.0, middle + 0.2])
    note, (fade_start, fade_len) = _exit_fade(session, live, plan)
    assert "end of a sung line" in note
    ends = [e for (_s, e) in spans if any(abs(e - p) < 0.25 for p in (middle - 3.0, middle + 0.2))]
    nearest = min(ends, key=lambda e: abs(e - middle))
    assert fade_start / SAMPLE_RATE == pytest.approx(nearest, abs=1e-3), "the line is sung to its end"
    nxt = min(s0 for (s0, _e) in spans if s0 > nearest)
    assert (fade_start + fade_len) / SAMPLE_RATE <= nxt + 1e-6, "gone before the next line starts"
    b_moves = [m for m in session._pending_stem_moves if m["deck"] == session.cued_deck()]
    assert [m["mix"] for m in b_moves] == ["instrumental", "original"]
    k = phrase.bar_at_frame(a, fade_start + fade_len) - start_bar
    b = session._cued.analysis
    back = (b_moves[1]["deck_frame"] - plan.entry_frame_b) / (4 * b.beat_period * SAMPLE_RATE)
    assert back == pytest.approx(k + session.VOCAL_GAP_BEATS / 4.0, abs=0.01), "a rest between singers"


def test_a_held_singer_leaves_at_the_last_line_end_before_the_hold_ends(session, tmp_path):
    """7b D26 on the hold path (D12): no breath, so the last sung line to end."""
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 14)
    end_line = start_bar + 14
    last = phrase.frame_at_bar(a, end_line - 1.5) / SAMPLE_RATE
    _a_sung_verse(a, tmp_path, start_bar, [last])
    note = session._voice_out_before_the_hold(live, plan, params)
    assert "end of a sung line" in note
    move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    assert move["fade"][0] / SAMPLE_RATE == pytest.approx(last, abs=0.25)


def test_a_transcript_pause_the_stem_still_sings_through_is_no_line_end(session, tmp_path):
    """Ear check #2, #1: Where Them Girls At sang on through 13 s the
    transcript has no words for, and leaving at that "pause" cut it off."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    a = session.crate[0]
    words = [{"w": "x", "s": 10.0, "e": 10.5, "l": 0}, {"w": "y", "s": 14.0, "e": 14.5, "l": 1},
             {"w": "z", "s": 15.0, "e": 15.4, "l": 1}]
    write_words(a, tmp_path, stems_mod.cached(a.track_id, tmp_path), words)
    assert [e for e, _p, _n in session._line_breaks(words)] == [10.5, 14.5, 15.4], "the words alone"
    # The 3.5 s silence the stem sings through is no line end; the 0.5 s pause
    # is trusted (shorter than LONG_PAUSE_S); the last word is followed by song.
    assert [e for e, _p, _n in session._line_breaks(words, a)] == [14.5]
    _sung(a, tmp_path, (10.0, 10.5), (14.0, 14.5), (15.0, 15.4))   # now the stem goes quiet in the gaps
    session.__dict__.pop("_vocal_envelope_cache", None)      # cached per session: stems do not change mid-set
    assert [round(e, 2) for e, _p, _n in session._line_breaks(words, a)] == [10.5, 14.5, 15.4]


@pytest.mark.parametrize("line_start", [False, True])
def test_a_short_exit_keeps_deck_a_whole_and_deck_bs_voice_returns_as_it_leaves(
        session, tmp_path, monkeypatch, line_start):
    """7b D29: under a short spin deck A plays whole (#9 "watery", ear check
    #2); deck B's voice comes back as deck A leaves -- waiting for its next
    line left it out "until later" (ear check #3) -- between two words.
    Round 4 (TRANSITION_VOICE_AT_LINE_START): the word across deck A's exit
    starts a sung line here (silence before it), so the voice comes back at
    that line's start instead, not in the gap after it."""
    from djai import config
    monkeypatch.setattr(config, "TRANSITION_VOICE_AT_LINE_START", line_start)
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    b = session._cued.analysis
    object.__setattr__(b, "vocal_bars", [[0, 40]])
    end = phrase.frame_at_bar(b, 8.0) / SAMPLE_RATE           # the blend's end, in deck B's time
    _sung(b, tmp_path, (end - 0.6, end + 0.3), (end + 0.5, end + 0.9))   # a word across it
    note = session._stem_clash_fix(live, plan, 8.0, session._cued, plan.entry_frame_b, short_exit=True)
    assert "short exit" in note
    assert not [m for m in session._pending_stem_moves if m["deck"] == session.live_deck]
    b_moves = [m for m in session._pending_stem_moves if m["deck"] == session.cued_deck()]
    assert [m["mix"] for m in b_moves] == ["instrumental", "original"]
    # djai-perform P1.2: never before deck A has gone (the blend's end here),
    # and just before a sung line the vocals stem starts after a silence --
    # with stems, the stem decides, whatever the line-start switch says.
    back = b_moves[1]["deck_frame"]
    assert back / SAMPLE_RATE >= end - 0.06
    assert not stems_mod.voice_at(b.track_id, tmp_path, back)
    assert stems_mod.voice_at(b.track_id, tmp_path, back + 0.06 * SAMPLE_RATE)


def test_the_incoming_voice_comes_back_between_two_words(session, tmp_path):
    """Ear check #2, #1 and #9: deck B's voice came back mid-word ("night",
    "ain't"). Within half a bar, it comes back just before the next word."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    b = session._cued.analysis
    frame = phrase.frame_at_bar(b, 6.0)
    t = frame / SAMPLE_RATE
    _sung(b, tmp_path, (t - 0.3, t + 0.2), (t + 0.4, t + 0.8))
    back = session._word_gap_near(b, frame, 2.0 * b.beat_period * SAMPLE_RATE)
    assert back / SAMPLE_RATE == pytest.approx(t + 0.4 - session.VOICE_LEAD_S, abs=1e-3)
    clear = phrase.frame_at_bar(b, 20.0)
    assert session._word_gap_near(b, clear, 2.0 * b.beat_period * SAMPLE_RATE) == clear, "not in a word: as is"


def test_a_line_end_far_before_the_handover_is_not_taken(session, tmp_path):
    """Ear check #2/#3, #1: the only line end before the crossover was at bar
    2 of 16 -- the transcript had no words for the 13 s after it -- and
    leaving there "cut off" the singer. Over 4 bars early: the 4-bar line."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    t = phrase.frame_at_bar(a, start_bar + 2) / SAMPLE_RATE
    _sung(a, tmp_path, (t - 0.5, t), (t + 1.0, t + 1.4))
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    assert "end of a sung line" not in note and "4-bar line" in note


def _with_real_drop(track, bar):
    """``track`` with a real drop at ``bar``: the level triples there, cued."""
    from djai import analysis as an

    rms = list(track.beat_rms)
    beat = int(round(phrase.beat_at_frame(track, phrase.frame_at_bar(track, bar))))
    for i in range(beat, len(rms)):
        rms[i] = rms[i] * 3.0
    object.__setattr__(track, "beat_rms", rms)
    cue = an.make_hot_cue(7, phrase.frame_at_bar(track, bar) / SAMPLE_RATE, "drop")
    object.__setattr__(track, "hot_cues", list(track.hot_cues) + [cue])


def test_deck_as_voice_waits_for_its_drop_in_the_blend(session, tmp_path):
    """7b D31 (ear check #4, #11: "would wait until next drop on the first
    track"): a breath at bar 2 no longer takes the voice out; deck A's real
    drop at bar 12 of the blend is where it hands over."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    _breath_at(a, tmp_path, start_bar + 2)
    _with_real_drop(a, start_bar + 12)
    session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    assert phrase.bar_at_frame(a, move["fade"][0] + move["fade"][1]) == pytest.approx(start_bar + 12, abs=0.3)


def test_over_a_whole_bar_fade_deck_bs_voice_comes_in_as_it_ends(session, tmp_path):
    """7b D32 (ear check #4, #1 0:21-0:23) brought deck B's voice in at the
    fade's middle, because a fade and a wait after it left no voice heard.
    djai-perform P1.2: at the fade's end, with no wait -- two singers over
    half a bar is the overlap the brief rules out."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    object.__setattr__(session._cued.analysis, "vocal_bars", [[0, 40]])
    note, (fade_start, fade_len) = _exit_fade(session, live, plan)
    assert "faded over its last bar" in note
    b = session._cued.analysis
    back = next(m for m in session._pending_stem_moves
                if m["deck"] == session.cued_deck() and m["mix"] == "original")
    k = phrase.bar_at_frame(a, fade_start + fade_len) - start_bar
    b_bar = (back["deck_frame"] - plan.entry_frame_b) / (4 * b.beat_period * SAMPLE_RATE)
    assert b_bar >= k - 0.01


def test_under_a_short_exit_deck_bs_voice_comes_in_once_deck_as_fader_is_low(session, tmp_path):
    """7b D32 (ear check #4, #9 0:24-0:29): waiting for the blend's end left
    deck A's last, quiet bars with no voice heard -- so deck B's voice comes
    in as deck A's fader falls, not at the end. djai-perform P1.2: under
    VOICE_BACK_UNDER (0.25), not half: at half deck A still sings over it."""
    live, a, plan, start_bar = _live_clash(session, tmp_path)
    object.__setattr__(session._cued.analysis, "vocal_bars", [[0, 40]])
    spin = tr.TransitionParams(name="gen_backspin", length_bars=4.0, curve="fast_in",
                               backspin_bars=1.0, intensity=0.9)
    frames = tr.transition_frames(124.0, SAMPLE_RATE, transition_bars=8.0)
    env = tr.build_envelope_from_params(spin, frames, BLOCK, 124.0, SAMPLE_RATE)
    session._stem_clash_fix(live, plan, 8.0, session._cued, plan.entry_frame_b, env, short_exit=True)
    b = session._cued.analysis
    back = next(m for m in session._pending_stem_moves
                if m["deck"] == session.cued_deck() and m["mix"] == "original")
    low = session._fader_under(env, 8.0, session.VOICE_BACK_UNDER)
    assert low is not None and low < 8.0
    b_bar = (back["deck_frame"] - plan.entry_frame_b) / (4 * b.beat_period * SAMPLE_RATE)
    assert low - 0.01 <= b_bar <= 8.0


def test_a_bass_aligned_entry_does_not_start_mid_line(session, tmp_path):
    """7b D30 fix (ear check #4, #3: "second track starts in the middle of a
    line"): the shift goes a bar further to land between deck B's lines."""
    import dataclasses

    live, a, plan, start_bar = _live_clash(session, tmp_path)
    b = session._cued.analysis
    object.__setattr__(b, "bass_bars", {"bar0": 0, "db": [-40.0] * 12 + [0.0] * 90})
    object.__setattr__(a, "bass_bars", {"bar0": 0, "db": [0.0] * 200})
    t = phrase.frame_at_bar(b, 4.0) / SAMPLE_RATE                 # the plain shift's entry
    _sung(b, tmp_path, (t - 0.2, t + 0.3), (t + 0.4, t + 0.6))     # a line running through it
    design = tr.TransitionParams(name="gen_blend", length_bars=16.0, low_swap_bar=8)
    entry = phrase.frame_at_bar(b, 0.0)
    assert session._mid_line(b, phrase.frame_at_bar(b, 4.0))
    assert session._bass_entry_shift(design, a, plan.start_frame, b, entry, 16.0) == 5


def test_with_no_breath_the_voice_hands_over_on_the_next_4_bar_line(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    exit_move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    assert "4-bar line" in note
    fade_start, fade_len = exit_move["fade"]
    assert fade_len == pytest.approx(4 * a.beat_period * SAMPLE_RATE, rel=1e-6), \
        "no breath: the voice fades over the whole bar, not a beat (ear check #4)"
    line = phrase.bar_at_frame(a, fade_start + fade_len)
    assert abs(line - round(line)) < 0.01 and round(line) % 4 == 0 and line > start_bar


def test_with_no_breath_the_voice_holds_until_the_incoming_deck_is_as_loud(session, tmp_path):
    """Ear check round 4, #4: handed over at bar 4 of a long equal-power blend,
    the incoming singer was still quiet and the room heard a space with no
    voice. Without a breath, the handoff waits for the fader crossover."""
    from djai import transition as tr

    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    params = tr.TransitionParams(length_bars=16.0, curve="equal_power", low_swap_bar=8,
                                 name="gen_test")
    frames = tr.transition_frames(a.bpm, SAMPLE_RATE, transition_bars=16.0)
    env = tr.build_envelope_from_params(params, frames, BLOCK, a.bpm, SAMPLE_RATE)
    cross = session._crossover_bar(env, 16.0)
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b, env)
    exit_move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    fade_start, fade_len = exit_move["fade"]
    k = phrase.bar_at_frame(a, fade_start + fade_len) - start_bar
    assert "crossover" in note
    assert cross is not None and 6 <= cross <= 9
    assert abs(k - cross) <= 2.0 and round(start_bar + k) % 4 == 0, (k, cross)


def test_an_incoming_track_without_vocals_is_left_alone(session, tmp_path):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [])
    session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    assert not [m for m in session._pending_stem_moves if m["deck"] == session.cued_deck()]


# --- 7a D7: only short acapellas ---------------------------------------------------------


def _limit(session, tmp_path, held_bar: float, bars: float = 16.0):
    _acapella_setup(session, tmp_path)
    live = session.engine.deck(session.live_deck)
    a = live.track.analysis
    start_bar = 40.0
    moves = [
        {"deck": session.live_deck, "mix": "acapella", "pair": 7, "reason": "t",
         "deck_frame": float(phrase.frame_at_bar(a, start_bar + held_bar))},
        {"deck": session.cued_deck(), "mix": "instrumental", "pair": 7, "reason": "t",
         "deck_frame": 0.0},
        {"deck": session.cued_deck(), "mix": "original", "reason": "t", "deck_frame": 1.0},
    ]
    return session._limit_acapella(moves, a, start_bar, bars, session.cued_deck())


def test_a_short_acapella_is_kept(session, tmp_path):
    """#5: a 4-bar gesture's acapella was PERFECT."""
    kept = _limit(session, tmp_path, held_bar=12.0)
    assert {m["mix"] for m in kept} == {"acapella", "instrumental", "original"}


def test_a_long_bare_acapella_is_dropped_with_its_pair(session, tmp_path):
    """#2: bare for ~7 bars, it sounded watery with both separators."""
    kept = _limit(session, tmp_path, held_bar=9.0)
    assert kept == []


# --- Phase 7a step 8: key-shift planning ----------------------------------------------------


def test_a_semitone_is_seven_steps_round_the_wheel():
    assert cli.Session._shift_camelot("8A", 1) == "3A"   # A minor -> Bb minor
    assert cli.Session._shift_camelot("8A", -1) == "1A"  # A minor -> G# minor
    assert cli.Session._shift_camelot("12B", 1) == "7B"
    assert cli.Session._shift_camelot(None, 1) is None


def _clash(session, monkeypatch, live_key, incoming_key, key_lock=True):
    monkeypatch.setattr(type(session.engine), "ramps_available", property(lambda self: True))
    object.__setattr__(session.engine.deck(session.live_deck).track.analysis, "camelot", live_key)
    live = session.engine.deck(session.live_deck).track.analysis
    incoming = next(t for t in session.crate if t is not live)
    object.__setattr__(incoming, "camelot", incoming_key)
    session.engine.deck(session.cued_deck()).key_lock = key_lock
    return incoming


def test_a_clash_one_semitone_fixes_is_planned_as_a_shift(session, monkeypatch):
    incoming = _clash(session, monkeypatch, "8A", "3A")  # 3A down a semitone is 8A: same
    pitch = session._plan_key_shift(incoming, session.cued_deck())
    assert pitch == pytest.approx(2 ** (-1 / 12))


def test_a_key_lock_off_deck_is_never_planned_a_shift(session, monkeypatch):
    """D5: off-lock decks are never key-shifted."""
    incoming = _clash(session, monkeypatch, "8A", "3A", key_lock=False)
    assert session._plan_key_shift(incoming, session.cued_deck()) == 1.0


def test_no_clash_no_shift(session, monkeypatch):
    incoming = _clash(session, monkeypatch, "8A", "9A")  # adjacent already
    assert session._plan_key_shift(incoming, session.cued_deck()) == 1.0


def test_the_next_pick_hears_the_shifted_key(session, monkeypatch):
    live = session.engine.deck(session.live_deck)
    object.__setattr__(live.track.analysis, "camelot", "8A")
    live.pitch_scale = 2 ** (1 / 12)
    assert session._keyed(session.live_deck).camelot == "3A"
    assert live.track.analysis.camelot == "8A", "the track's own analysis is untouched"


def test_a_stem_move_on_a_shifted_deck_is_rendered_in_its_key(session, renders):
    """A key-shifted deck at its own tempo still needs its mixes transposed."""
    live = session.engine.deck(session.live_deck)
    move = _move(session, 10.0, rate=1.0)
    move["pitch"] = 2 ** (1 / 12)
    session._run_stem_moves([move], {session.live_deck: live.track})
    assert len(renders["requests"]) == 1
    assert renders["requests"][0][3] == pytest.approx(2 ** (1 / 12))


# --- Phase 7a D10: ear check #2 feel notes -----------------------------------------


def test_a_short_blend_does_not_wait_past_the_crossover_for_a_breath(session, tmp_path):
    """Ear check #2, #1: a 4-bar backspin held deck A's singer to bar 3, a
    bar and a half after deck B was the louder deck -- "lets out a little
    late". The voice now leaves by the crossover, on its bar line."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    _breath_at(a, tmp_path, start_bar + 3)
    params = tr.TransitionParams(length_bars=4.0, curve="fast_in", backspin_bars=1.0,
                                 intensity=0.913)  # #1 as designed
    frames = tr.transition_frames(128.0, SAMPLE_RATE, transition_bars=4.0)
    env = tr.build_envelope_from_params(params, frames, BLOCK, 128.0, SAMPLE_RATE)
    cross = session._crossover_bar(env, 4.0)
    assert cross == 2.0, "the decks are level at bar 1; deck B is louder from bar 2"
    note = session._stem_clash_fix(live, plan, 4.0, session._cued, plan.entry_frame_b, env=env)
    exit_move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    fade_start, fade_len = exit_move["fade"]
    gone = phrase.bar_at_frame(a, fade_start + fade_len) - start_bar
    assert gone == pytest.approx(cross, abs=0.01), note
    assert fade_len == pytest.approx(4 * a.beat_period * SAMPLE_RATE, rel=1e-6), "a whole-bar fade"


def test_deck_a_is_never_stripped_to_separated_remainders(session, tmp_path):
    """Retired, Phase 7a (operator A/B on #3 and #5): deck A's bass and drum
    stem moves left it as separated remainders -- no drums, other and vocals --
    which sounded watery; without them #3's kicks did not mask the vocals and
    #5 was clean. The low end changes hands through the EQ swap."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    live = session.engine.deck(session.live_deck).track.analysis
    object.__setattr__(live, "vocal_bars", [])
    object.__setattr__(live, "vocal_fraction", 0.0)
    for analysis in session.crate:
        if analysis is not live:
            object.__setattr__(analysis, "vocal_bars", [[0, 400]])
            object.__setattr__(analysis, "vocal_fraction", 0.9)
    seek_near_mix_out(session, bars_before=40.0)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    assert session.arm_transition() is not None
    for m in session.stem_moves:
        if m["deck"] == session.live_deck:
            kept = stems_mod.MIXES.get(m["mix"], ("drums", "bass"))
            assert "drums" in kept and "bass" in kept, m

def _held_plan(session, tmp_path, hold):
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [])
    return live, a, plan, start_bar, tr.TransitionParams(length_bars=16.0, deck_a_hold_bars=hold)


def test_a_held_singer_leaves_at_the_last_breath_before_the_hold_ends(session, tmp_path):
    """7a D12 (ear check #2, #2): Wild Ones held 15 bars, then its whole exit
    in one bar, chopped its last lines. The voice now finishes at a breath."""
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 14)
    _breath_at(a, tmp_path, start_bar + 12)
    note = session._voice_out_before_the_hold(live, plan, params)
    move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    fade_start, fade_len = move["fade"]
    assert move["mix"] == "instrumental" and "breath" in note
    assert fade_len == pytest.approx(a.beat_period * SAMPLE_RATE, rel=1e-6)
    assert phrase.bar_at_frame(a, fade_start + fade_len) == pytest.approx(start_bar + 12, abs=0.01)


def test_with_no_breath_a_held_singer_fades_over_the_last_held_bar(session, tmp_path):
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 14)
    session._voice_out_before_the_hold(live, plan, params)
    move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    fade_start, fade_len = move["fade"]
    assert fade_len == pytest.approx(4 * a.beat_period * SAMPLE_RATE, rel=1e-6)
    assert phrase.bar_at_frame(a, fade_start + fade_len) == pytest.approx(start_bar + 14, abs=0.01)


def test_a_long_exit_after_a_hold_keeps_the_singer(session, tmp_path):
    """#5 (release): held 10 of 24 bars, More Than Friends' voice came out and
    its separated instrumental played 14 watery bars. A long exit fades the
    whole track instead."""
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 12)
    assert session._voice_out_before_the_hold(live, plan, params) is None
    assert not session._pending_stem_moves


def test_no_voice_move_without_a_hold(session, tmp_path):
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 0)
    assert session._voice_out_before_the_hold(live, plan, params) is None
    assert not session._pending_stem_moves


def test_a_one_beat_breath_is_not_a_phrase_end(session, tmp_path):
    """7a D17 (ear check #2, #6): There She Goes breathes one beat before
    bar 33 and sings straight on. Leaving there cut the singer off; the voice
    now leaves on the whole-bar fade instead, as in #1 and #4."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    _breath_at(a, tmp_path, start_bar + 2, beats=1)
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b)
    exit_move = next(m for m in session._pending_stem_moves if m["deck"] == session.live_deck)
    assert "breath" not in note
    assert exit_move["fade"][1] == pytest.approx(4 * a.beat_period * SAMPLE_RATE, rel=1e-6)


def test_a_singer_held_to_the_drop_keeps_the_voice_to_the_drop(session, tmp_path):
    """Ear check #2 final, #2: held to the drop, fading the build's voice over
    the last bar "cuts off the first track when building tension"."""
    live, a, plan, start_bar, params = _held_plan(session, tmp_path, 16)
    assert session._voice_out_before_the_hold(live, plan, params) is None
    assert not session._pending_stem_moves


def test_a_held_deck_a_keeps_its_voice_and_the_incoming_waits_for_the_drop(session, tmp_path):
    """Ear check #2, #2 (final12): handing over at Animals' quiet vocal chop
    cut Sia four bars before the drop. Held to the drop, deck A sings through
    its build and deck B plays instrumental until the drop."""
    session.cache_dir = tmp_path
    stem_all(session, tmp_path)
    session.cue_next()
    drive(session.engine, 2, BLOCK)
    live, a, plan, start_bar = _clash_plan(session, [[0, 100]], [[0, 40]])
    note = session._stem_clash_fix(live, plan, 16.0, session._cued, plan.entry_frame_b,
                                   swap_at=12.0)
    moves = session._pending_stem_moves
    assert not [m for m in moves if m["deck"] == session.live_deck], "deck A untouched"
    assert [m["mix"] for m in moves if m["deck"] == session.cued_deck()] == ["instrumental"]
    assert "until the drop" in note


def test_nothing_moves_early_under_a_deck_a_held_to_the_drop(session):
    params = tr.TransitionParams(length_bars=16.0, deck_a_hold_bars=16)
    b = session._cued.analysis if session._cued is not None else session.crate[1]
    assert session._swap_before_the_voice(params, b, 0, 16.0, 512 * 100, 128.0) == (params, None)


def test_a_deck_with_live_parts_gets_levels_not_a_swap(session, renders):
    """D41: a plain move on a deck that carries its parts is a live level --
    nothing rendered, nothing swapped -- and an acapella on it keeps the swap."""
    import dataclasses

    from djai.commands import SetStems

    live = session.engine.deck(session.live_deck)
    parted = dataclasses.replace(
        live.track, parts=np.zeros((live.track.audio.shape[0], 8), dtype=np.float16))
    session._run_stem_moves([_move(session, 10.0)], {session.live_deck: parted})
    assert renders["requests"] == []
    pending = session.scheduler.pending()
    assert not [c for c in pending if isinstance(c, SwapStems)]
    assert [c.levels for c in pending if isinstance(c, SetStems)] == [(1.0, 1.0, 0.0, 1.0)]

    session.scheduler.cancel_matching(lambda c: True)
    acapella = dict(_move(session, 10.0, rate=1.0), mix="acapella")
    back = dict(_move(session, 20.0, rate=1.0), mix="original")
    session._run_stem_moves([acapella, back], {session.live_deck: parted})
    pending = session.scheduler.pending()
    assert not [c for c in pending if isinstance(c, SetStems)]
    assert [c.mix for c in pending if isinstance(c, SwapStems)] == ["acapella", "original"]
