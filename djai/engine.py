"""The real-time audio engine: two decks, a master clock, and the callback.

THREADING CONTEXT
-----------------
:meth:`Engine.callback` runs on the **audio thread**, driven by PortAudio via
sounddevice. It is the only genuinely real-time code in the program and it
obeys these rules absolutely:

* no LLM, no network, no file I/O, no logging, no printing
* no locks and no blocking calls
* no large or unbounded allocation
* no exception may escape (an escaping exception kills the stream)

The only channel into it is :attr:`Engine.queue`, a ``queue.Queue`` of
:mod:`djai.commands` drained at the top of every callback. ``get_nowait`` on a
``queue.Queue`` does take a lock, but it is an uncontended CPython mutex held
for a few instructions by producers that are never themselves real-time; the
spec mandates this channel and it is the pragmatic choice in Python.

Everything else here -- ``start``, ``stop``, state snapshots -- is main-thread
API and is safe to call while the stream runs, because it only reads floats
and swaps immutable references.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from djai import config, telemetry
from djai import transition as tr
from djai.commands import (
    CancelTransition,
    Command,
    Cut,
    KillBass,
    LoadTrack,
    Resync,
    BeatJump,
    ExitLoop,
    SetEQ,
    SetFilter,
    SetGain,
    SetKeyLock,
    SetMasterGain,
    SetMasterLevel,
    SetTrim,
    SetReverse,
    SetRiser,
    SwapStems,
    SetStems,
    SetLoop,
    SetPitch,
    SetRate,
    StartTransition,
    Stop,
    SyncDeck,
)
from djai.deck import (
    CHANNELS,
    DTYPE,
    MAX_BLOCK,
    SAMPLE_RATE,
    Deck,
    LoadedTrack,
    ramps_available,
    _rubberband_tempo,
    ramp_renderer,
    render_parts,
    render_ramp,
    time_stretch,
)

log = logging.getLogger(__name__)

#: Reverb delay lengths as multiples of the shortest, which is at least one
#: callback block. Mutually far from integer ratios, so echoes do not stack.
_REVERB_RATIOS: tuple[float, ...] = (
    1.0, 1.1347, 1.2703, 1.4119, 1.5553, 1.7041, 1.8517, 1.9973,
)
#: Wet level of the reverb into the mix, before the per-line normalisation.
REVERB_WET: float = 0.35

#: Frames per callback, from djai.config (AUDIO_BLOCKSIZE, default 2048).
#:
#: 2048 at 44.1 kHz is ~46 ms per block. That is deliberately generous: the LLM
#: now runs locally on this same machine, and an 8B model spikes CPU and GPU
#: hard enough to starve a 512-frame (11.6 ms) callback. A bigger buffer buys
#: the stream time to ride the spike out. It still leaves a panic `cut` at
#: roughly 46 ms, inside the 100 ms budget.
DEFAULT_BLOCKSIZE: int = config.AUDIO_BLOCKSIZE

#: Hard limiter ceiling. Two decks at full gain can exceed 0dBFS during a
#: blend; clipping there is preferable to letting the device wrap.
#: How far ahead of the playhead a glide or ride step may find its segment in
#: a ramp and still swap to it (7a soak): a step's frame is estimated, so it
#: can land a few ms before its segment starts.
RAMP_SWAP_LOOKAHEAD_S: float = 0.1
MASTER_CEILING: float = 0.98

#: Where the master limiter starts working. See :mod:`djai.config`.
MASTER_KNEE: float = config.LIMITER_KNEE
MASTER_SUBBLOCK: int = config.LIMITER_SUBBLOCK

BEATS_PER_BAR: int = 4

#: Host APIs to search when no device is given, best first. PortAudio's default
#: host API is not always the one with working devices -- on some Windows
#: setups MME, DirectSound and WASAPI all enumerate zero devices and only
#: WDM-KS is usable -- so falling back by host API is what makes `play` start.
_HOSTAPI_PREFERENCE = ("WASAPI", "DirectSound", "MME", "WDM-KS")


def list_output_devices() -> list[tuple[int, str, str, int]]:
    """``(index, name, host_api, max_output_channels)`` for every output device."""
    hostapis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] >= CHANNELS:
            out.append(
                (i, d["name"], hostapis[d["hostapi"]]["name"], d["max_output_channels"])
            )
    return out


class _Ring:
    """Single-producer single-consumer float ring. Lock-free by construction.

    THREADING CONTEXT: :meth:`write` is called from the **audio thread** and is
    the only writer; :meth:`read_into` is called from one consumer thread (the
    cue callback, or the recorder's writer thread) and is the only reader.

    Both indices are plain Python ints that only ever increase, and each is
    written by exactly one thread. Under the GIL an int rebind is atomic, so the
    other side may read a stale value but never a torn one -- a stale read makes
    the ring look emptier or fuller than it is by at most one block, which costs
    nothing here. There is no lock, so the audio thread can never be blocked by
    a slow consumer; it overwrites and moves on, and the consumer notices via
    :attr:`dropped`.
    """

    def __init__(self, frames: int, channels: int = CHANNELS) -> None:
        self._buf = np.zeros((frames, channels), dtype=DTYPE)
        self._frames = frames
        self.written: int = 0   # audio thread only
        self.read: int = 0      # consumer thread only
        self.dropped: int = 0   # audio thread only

    @property
    def available(self) -> int:
        """Frames the consumer can take. May undercount by a block; never over."""
        return max(0, self.written - self.read)

    def write(self, block: np.ndarray, n: int) -> None:
        """Append ``n`` frames. AUDIO THREAD. No allocation, never blocks.

        If the consumer has fallen behind by a whole buffer the oldest frames
        are overwritten and counted. Dropping the recording's tail is always
        preferable to stalling the callback.
        """
        if self.written - self.read > self._frames - n:
            self.dropped += n
        start = self.written % self._frames
        end = start + n
        if end <= self._frames:
            np.copyto(self._buf[start:end], block[:n])
        else:
            split = self._frames - start
            np.copyto(self._buf[start:], block[:split])
            np.copyto(self._buf[: end - self._frames], block[split:n])
        self.written += n

    def read_into(self, out: np.ndarray, n: int) -> int:
        """Take up to ``n`` frames into ``out``. CONSUMER THREAD.

        Returns how many frames were actually available; the remainder of
        ``out`` is left untouched for the caller to fill (with silence, for the
        cue stream) or ignore.
        """
        # If the producer has lapped us, the frames our index points at have
        # already been overwritten. Skip to the oldest one that is still really
        # there: returning whatever now occupies those slots would hand back
        # audio spliced from two different points in the set. Only the consumer
        # writes `read`, so moving it here stays single-writer.
        oldest = self.written - self._frames
        if self.read < oldest:
            self.read = oldest

        have = min(n, self.available)
        if have <= 0:
            return 0
        start = self.read % self._frames
        end = start + have
        if end <= self._frames:
            np.copyto(out[:have], self._buf[start:end])
        else:
            split = self._frames - start
            np.copyto(out[:split], self._buf[start:])
            np.copyto(out[split:have], self._buf[: end - self._frames])
        self.read += have
        return have


class SessionRecorder:
    """Writes the master output to a file continuously, off the audio thread.

    THREADING CONTEXT: :meth:`capture` is called from the **audio thread** and
    does nothing but copy into a ring. All file I/O happens on the writer
    thread, which is a plain daemon thread doing blocking writes -- exactly the
    work that must never appear in the callback.

    The format follows the file extension: ``.flac`` for session recordings,
    which is what `play --record` writes, or ``.wav``. Both are 16-bit PCM.

    If the process is killed, a WAV is complete to its last write. A FLAC is
    not quite: its length is never written and the encoder's buffer is lost.
    Measured: an unclosed FLAC reads back in chunks up to its last encoded
    frame and then stops with a seek error, so ffmpeg or any tolerant reader
    recovers it minus about a fifth of a second. Starting a FLAC recording
    applies the retention cap in :data:`djai.config.RECORD_RETENTION`.
    """

    def __init__(self, path: Path, ring_seconds: float | None = None) -> None:
        import soundfile as sf  # local: only a recording session needs it

        self._sf = sf
        self.path = path
        seconds = (
            config.RECORD_RING_SECONDS if ring_seconds is None else ring_seconds
        )
        self._ring = _Ring(max(MAX_BLOCK * 2, int(SAMPLE_RATE * seconds)))
        self._chunk = np.zeros((MAX_BLOCK * 4, CHANNELS), dtype=DTYPE)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.frames_written: int = 0
        self.error: str | None = None

    @property
    def dropped_frames(self) -> int:
        """Frames the writer thread was too slow to take. Audio is unaffected."""
        return self._ring.dropped

    @property
    def seconds_written(self) -> float:
        return self.frames_written / SAMPLE_RATE

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._sf.SoundFile(
            str(self.path),
            mode="w",
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            subtype="PCM_16",
        )
        if self.path.suffix.lower() == ".flac":
            from djai.housekeeping import enforce_recording_retention

            for removed in enforce_recording_retention(
                self.path.parent, config.RECORD_RETENTION, protect=self.path
            ):
                log.info("recording retention: removed %s", removed)
        self._thread = threading.Thread(
            target=self._run, name="djai-recorder", daemon=True
        )
        self._thread.start()

    def capture(self, block: np.ndarray, n: int) -> None:
        """AUDIO THREAD. One ring write; no I/O, no allocation, never blocks."""
        self._ring.write(block, n)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._drain():
                    # Nothing waiting. Sleeping a fraction of the ring keeps the
                    # thread cheap without ever letting it fall a ring behind.
                    time.sleep(0.05)
            self._drain()  # final flush
        except Exception as exc:  # a full disk must not take the set down
            self.error = f"{type(exc).__name__}: {exc}"
            log.error("session recording stopped: %s", self.error)
        finally:
            try:
                self._file.close()
            except Exception:
                pass

    def _drain(self) -> bool:
        took = self._ring.read_into(self._chunk, self._chunk.shape[0])
        if took <= 0:
            return False
        self._file.write(self._chunk[:took])
        self.frames_written += took
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def _device_channels(device: int | str | None) -> int:
    """Output channels a device offers, or 0 if it cannot be queried."""
    try:
        info = sd.query_devices(device, "output")
    except Exception:
        return 0
    return int(info.get("max_output_channels", 0))


def _can_open(device: int | None, blocksize: int) -> bool:
    try:
        stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,
            device=device,
            channels=CHANNELS,
            dtype="float32",
            callback=lambda o, f, t, s: o.fill(0.0),
        )
    except Exception:
        return False
    try:
        stream.start()
        return True
    except Exception:
        return False
    finally:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass


def pick_output_device(blocksize: int = DEFAULT_BLOCKSIZE) -> int | None:
    """Find an output device that actually opens, preferring the system default.

    Returns a device index, or None to let PortAudio choose (only when the
    default already works). Raises RuntimeError if nothing opens at all.
    """
    if _can_open(None, blocksize):
        return None

    candidates = list_output_devices()
    ranked = sorted(
        candidates,
        key=lambda c: (
            _HOSTAPI_PREFERENCE.index(c[2].replace("Windows ", ""))
            if c[2].replace("Windows ", "") in _HOSTAPI_PREFERENCE
            else len(_HOSTAPI_PREFERENCE)
        ),
    )
    for index, _name, _api, _ch in ranked:
        if _can_open(index, blocksize):
            return index

    raise RuntimeError(
        "No usable audio output device found. Devices seen: "
        + (", ".join(f"{i}:{n} [{a}]" for i, n, a, _ in candidates) or "none")
    )


def render_riser(n_frames: int, seed: int = 20260915) -> np.ndarray:
    """A noise riser: white noise through a band-pass swept from 300 Hz to 6 kHz.

    CONTROL THREAD, once per armed transition: all of the riser's DSP happens
    here, and the callback only plays the finished buffer back at the level
    the envelope asks for. Normalised to a peak of 1; the envelope sets level.
    """
    from scipy.signal import butter, sosfilt

    n = max(1, int(n_frames))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, CHANNELS))
    out = np.empty((n, CHANNELS), dtype=np.float64)
    chunk = 1024
    zi = None
    for i in range(0, n, chunk):
        progress = i / n
        low = 300.0 * (6000.0 / 300.0) ** progress
        high = min(low * 3.0, 0.45 * SAMPLE_RATE)
        sos = butter(2, [low, high], btype="band", fs=SAMPLE_RATE, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, CHANNELS))
        out[i:i + chunk], zi = sosfilt(sos, noise[i:i + chunk], axis=0, zi=zi)
    peak = float(np.max(np.abs(out))) or 1.0
    return np.ascontiguousarray(out / peak, dtype=DTYPE)


def riser_gate(n: int, beat_frames: float, offset: int = 0) -> np.ndarray:
    """The riser's rhythm: a pulse per quarter, then eighths, then sixteenths.

    To-do 4.6 (PROGRESS.md: "unsynced noise ... no rhythmic gating"). Over the
    riser's first half a pulse per beat, then per eighth, and per sixteenth
    for the last quarter -- the snare-roll build into a drop. Each pulse
    starts on its division with a 5 ms raised-cosine attack and falls to
    silence exactly at the next, so nothing in it clicks. Starting on the division, sample-
    exact, is how Mixxx's metronome places its clicks (mixxx
    src/effects/backends/builtin/metronomeeffect.cpp); djai's own code.
    """
    pos = np.arange(n, dtype=np.float64) + offset
    total = float(n + offset)
    # The division changes only on a beat line, so no pulse is cut short.
    beat_start = np.floor(pos / beat_frames) * beat_frames
    progress = beat_start / total
    division = np.where(progress < 0.5, 1.0, np.where(progress < 0.75, 0.5, 0.25)) * beat_frames
    into = pos - beat_start - np.floor((pos - beat_start) / division) * division
    attack = min(0.005 * SAMPLE_RATE, 0.25 * float(division.min()))
    rise = np.sin(0.5 * np.pi * np.minimum(1.0, into / attack)) ** 2
    fall = np.clip((division - into) / (division - attack), 0.0, 1.0) ** 3
    return np.where(into < attack, rise, fall)


class _PartsWorker:
    """Renders a finished copy's live stem parts after the copy is delivered.

    THREADING CONTEXT: one daemon thread for the process, shared by every
    engine. A copy goes to its deck as soon as the track itself is rendered --
    a glide's ramp has about two bars -- and its parts (djai.stems.PARTS,
    four more renders) follow here, bound onto it whole when done. Until then
    that copy plays as the track, stem pads or not.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name="djai-parts", daemon=True).start()

    def submit(self, source: LoadedTrack, copy: LoadedTrack, render) -> None:
        if source.parts is not None:
            self._queue.put((source, copy, render))

    def _run(self) -> None:
        while True:
            item = None  # nothing pinned while waiting: these are whole tracks
            item = self._queue.get()
            source, copy, render = item
            try:
                started = time.time()
                render_parts(source, copy, render)
                log.info("live stems for %r rendered in %.1fs", source.title, time.time() - started)
            except Exception as exc:  # noqa: BLE001 - the copy plays on without parts
                log.warning("live stems not rendered for %r: %s", source.title, exc)
            source = copy = render = item = None


_parts_worker: _PartsWorker | None = None
_parts_lock = threading.Lock()


def _parts_later(source: LoadedTrack, copy: LoadedTrack, render) -> None:
    """Queue ``copy``'s live parts on the shared parts worker. Any thread."""
    global _parts_worker
    if source.parts is None:
        return
    with _parts_lock:
        if _parts_worker is None:
            _parts_worker = _PartsWorker()
    _parts_worker.submit(source, copy, render)


class _StretchWorker:
    """Pre-stretches cued tracks on a background thread.

    THREADING CONTEXT: owns one daemon thread. :meth:`request` is called from
    whichever control thread submitted the cue; :meth:`get` is called from the
    **audio thread** and must therefore never block or allocate.

    ``get`` is a plain dict lookup and the worker only ever rebinds whole
    entries, so no lock is needed on either side -- the same reasoning that lets
    the control thread swap ``deck.track`` while the callback reads it.
    """

    def __init__(self, cache_size: int = 4) -> None:
        self._queue: queue.Queue[tuple[str, LoadedTrack, float] | None] = queue.Queue()
        self._ready: dict[str, LoadedTrack] = {}
        self._order: list[str] = []
        self._inflight: set[str] = set()
        #: Called with the finished copy, on this worker's thread. Key lock
        #: uses it to swap a copy in once it exists.
        self._callbacks: dict[str, list] = {}
        self._cache_size = cache_size
        self._lock = threading.Lock()  # control side only; never the callback
        self.requested = 0
        self.completed = 0
        self.failures = 0
        self._thread = threading.Thread(
            target=self._run, name="djai-stretch", daemon=True
        )
        self._thread.start()

    @staticmethod
    def key(track: LoadedTrack, rate: float) -> str:
        return f"{track.analysis.track_id}@{rate:.6f}"

    def request(self, track: LoadedTrack, rate: float, on_ready=None) -> None:
        """Queue a stretch. Returns immediately; never blocks the caller.

        ``on_ready(copy)``, if given, is called once the copy exists -- at once
        if it already does, otherwise from the worker thread when it is done.
        A failed stretch never calls it.
        """
        k = self.key(track, rate)
        with self._lock:
            ready = self._ready.get(k)
            if ready is None and on_ready is not None:
                self._callbacks.setdefault(k, []).append(on_ready)
            queue_it = ready is None and k not in self._inflight
            if queue_it:
                self._inflight.add(k)
                self.requested += 1
        if ready is not None and on_ready is not None:
            on_ready(ready)
        if queue_it:
            self._queue.put((k, track, rate))

    def get(self, track: LoadedTrack, rate: float) -> LoadedTrack | None:
        """AUDIO THREAD. The stretched copy if it is ready, else None."""
        return self._ready.get(f"{track.analysis.track_id}@{rate:.6f}")

    def _run(self) -> None:
        while True:
            # Drop the previous iteration's references before blocking. Found
            # by a Phase 0 test: these locals outlived their iteration, so the
            # most recent stretched copy stayed pinned by this frame until the
            # next request arrived, and `retain` could never actually free it.
            item = track = stretched = waiting = None
            item = self._queue.get()
            if item is None:
                return
            k, track, rate = item
            try:
                started = time.time()
                stretched = time_stretch(track, rate)
                _parts_later(track, stretched,
                             lambda part, r=rate: _rubberband_tempo(part, r, f"part{id(part)}"))
                with self._lock:
                    self._ready[k] = stretched
                    self._order.append(k)
                    while len(self._order) > self._cache_size:
                        self._ready.pop(self._order.pop(0), None)
                    self._inflight.discard(k)
                    waiting = self._callbacks.pop(k, [])
                self.completed += 1
                log.info(
                    "stretched %r to %.4f in %.1fs",
                    track.title, rate, time.time() - started,
                )
                for callback in waiting:
                    try:
                        callback(stretched)
                    except Exception as exc:  # a caller's bug must not kill the worker
                        log.warning("stretch callback failed: %s", exc)
            except Exception as exc:
                with self._lock:
                    self._inflight.discard(k)
                    self._callbacks.pop(k, None)
                self.failures += 1
                # Not fatal: the deck falls back to resampling, which is the
                # behaviour that shipped before stretching existed.
                log.warning(
                    "stretch failed for %r at %.4f (%s: %s); "
                    "falling back to resampling",
                    track.title, rate, type(exc).__name__, exc,
                )

    def retain(self, track_ids: set[str]) -> int:
        """Drop every stretched copy whose source track is not in ``track_ids``.

        CONTROL THREAD. Returns how many were dropped. The caller passes every
        track a deck holds or is about to be given, so a copy is only released
        once no deck references it -- which keeps the large free off the audio
        thread: the dict's reference is dropped here, and a deck swapping
        tracks on the audio thread never holds the last one.
        """
        dropped = 0
        with self._lock:
            for key in list(self._ready):
                if key.split("@", 1)[0] in track_ids:
                    continue
                self._ready.pop(key, None)
                if key in self._order:
                    self._order.remove(key)
                dropped += 1
        return dropped

    def stop(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)


class _RampWorker:
    """Renders tempo glides and rides at original pitch, one at a time.

    THREADING CONTEXT: owns one daemon thread, separate from the stretch
    worker so a whole-track stretch (15-20 s, measured) queued ahead can never
    make a ramp late: a glide's first step is a couple of bars away. The
    finished ramp goes to ``on_ready`` on this thread, which only rebinds a
    reference for the audio thread to pick up.
    """

    def __init__(self, name: str = "djai-ramp") -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self.completed = 0
        self.failures = 0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def request(self, source: LoadedTrack, start: int, start_rate: float,
                steps: list[tuple[int, float]], end: int, on_ready,
                pitch_scale: float = 1.0, on_failed=None) -> bool:
        """Queue a render. Never blocks; False when the queue is full.

        ``on_failed()``, if given, is called on this worker's thread when the
        render fails, so a caller that must log a skipped move can.
        """
        try:
            self._queue.put_nowait(
                (source, start, start_rate, steps, end, on_ready, pitch_scale, on_failed)
            )
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while True:
            # Nothing pinned while waiting: `source` is a whole decoded track.
            item = ramp = source = steps = on_ready = on_failed = None
            item = self._queue.get()
            if item is None:
                return
            source, start, start_rate, steps, end, on_ready, pitch_scale, on_failed = item
            item = None
            try:
                started = time.time()
                ramp = render_ramp(source, start, start_rate, steps, end, pitch_scale)
                _parts_later(source, ramp, ramp_renderer(
                    int(start), start_rate, steps,
                    min(int(end), source.audio.shape[0] - 2), pitch_scale))
                self.completed += 1
                log.info("ramp %r %.4f->%.4f over %d step(s) rendered in %.1fs",
                         source.title, start_rate,
                         steps[-1][1] if steps else start_rate, len(steps),
                         time.time() - started)
                on_ready(ramp)
            except Exception as exc:  # the deck keeps resampling, as before
                self.failures += 1
                log.warning("ramp render failed for %r: %s", source.title, exc)
                if on_failed is not None:
                    try:
                        on_failed()
                    except Exception as cb_exc:  # a caller's bug must not kill the worker
                        log.warning("ramp failure callback failed: %s", cb_exc)

    def stop(self) -> None:
        # Drop what is still queued, so the sentinel always fits and no render
        # starts after the engine has stopped.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)
        self._thread.join(timeout=2.0)


@dataclass
class DeckState:
    """A flat, JSON-safe snapshot of one deck. Built on the main thread."""

    name: str
    title: str | None
    bpm: float | None
    native_bpm: float | None
    key: str | None
    camelot: str | None
    playing: bool
    ended: bool
    #: :class:`djai.deck.TransportState` value, as a plain string for the wire.
    transport: str
    position_bars: float
    remaining_seconds: float
    gain: float
    eq: tuple[float, float, float]
    rate: float
    key_lock: bool = True
    #: Filter knob, -1..1, and its resonance, 0..1.
    filter: float = 0.0
    filter_resonance: float = 0.0
    #: Performance state: a loop engaged and its length in beats, the pitch
    #: fader as a percentage from native tempo, and whether it was moved by hand.
    loop_active: bool = False
    loop_beats: float = 0.0
    pitch_percent: float = 0.0
    manual_pitch: bool = False


class Engine:
    """Owns the two decks, the output stream and the master clock."""

    def __init__(
        self,
        device: int | str | None = None,
        blocksize: int = DEFAULT_BLOCKSIZE,
        queue_size: int = 256,
        cue_device: int | str | None = None,
        cue_channels: tuple[int, int] | None = None,
        recorder: SessionRecorder | None = None,
        stretch: bool | None = None,
    ) -> None:
        """``stretch`` -- run a background stretch worker. None follows
        ``config.TIME_STRETCH_ENABLED``. Offline renders pass False: a
        throwaway engine drives its callback at once, so no stretched copy can
        ever be ready for it, and the worker only spawned a thread and a Rubber
        Band process per render that nothing stopped. Measured before this
        switch existed: 11 stretch threads alive after a 14-minute set, each
        holding queued whole tracks -- the 4-hour soak's memory growth.
        """
        if blocksize > MAX_BLOCK:
            raise ValueError(f"blocksize {blocksize} exceeds deck MAX_BLOCK {MAX_BLOCK}")
        if cue_device is not None and cue_channels is not None:
            raise ValueError(
                "cue_device and cue_channels are alternatives: the first opens a "
                "second stream, the second routes within one device"
            )

        self.blocksize = blocksize
        self.device = device
        self.queue: queue.Queue[Command] = queue.Queue(maxsize=queue_size)

        self.deck_a = Deck("a")
        self.deck_b = Deck("b")
        self._decks: dict[str, Deck] = {"a": self.deck_a, "b": self.deck_b}

        # --- master clock (audio thread writes, everyone else reads) ---
        #: Frames since the stream started. The authoritative engine-time clock.
        self.frames_played: int = 0
        #: Free-running beat counter. Advanced by a single multiply-add per
        #: block; the grid-accurate mapping lives in djai.phrase.
        self.master_beat: float = 0.0
        #: A consistent snapshot of the whole clock, published as one tuple at
        #: the end of each callback: (frames_played, master_beat, pos_a, pos_b).
        #:
        #: Reading those four attributes individually from another thread is a
        #: race -- the callback advances deck positions before the beat counter,
        #: so a monitor that reads between them sees a full block of phantom
        #: skew (11.6 ms at 512 frames, which is squarely inside the drift
        #: monitor's nudge band). Rebinding one tuple is atomic under the GIL,
        #: so a reader either sees the whole previous block or the whole next
        #: one, never a mixture.
        self._clock: tuple[int, float, float, float] = (0, 0.0, 0.0, 0.0)
        #: Wait-free telemetry out of the callback (SPEC §1). Readers are the
        #: monitor thread, the UI and the eval harness; none of them can slow
        #: the audio thread down, because the writer never looks at them.
        self.features = telemetry.FeatureBus(config.FEATURE_BUS_CAPACITY)
        self._beats_per_frame: float = 0.0
        self.master_deck: str = "a"

        # --- diagnostics (audio thread writes, monitor thread reads) ---
        self.underruns: int = 0
        self.callbacks: int = 0
        #: The last exception a block's render raised, kept for the monitor
        #: thread to log (the callback may not). Set 2026-11-27 failed every
        #: block for 45 s and the log could not say why.
        self.render_error: BaseException | None = None
        #: How many loads got a pitch-preserving stretch, and how many fell back
        #: to resampling because the stretch was not ready or not attempted.
        self.stretched_loads: int = 0
        self.resampled_loads: int = 0
        #: Resampled loads whose copy arrived later and was swapped in.
        self.late_stretch_swaps: int = 0
        #: Loads that started on a blend-window render (7a step 4c).
        self.window_loads: int = 0
        #: Key-shifts played, and planned ones whose render missed the load.
        self.key_shifts: int = 0
        self.key_shift_misses: int = 0
        self.max_callback_load: float = 0.0
        self.stop_requested: bool = False

        # --- transition state (audio thread only) ---
        self._trans_active: bool = False
        self._trans_from: Deck | None = None
        self._trans_to: Deck | None = None
        self._trans_frames: float = 0.0
        self._trans_total: float = 1.0
        self._trans_bars_per_frame: float = 0.0

        #: The precomputed envelope for the running transition, one row per
        #: block, or None to fall back to :func:`djai.transition.gains_at`.
        #: The fallback exists for a bare StartTransition submitted without a
        #: plan -- the supervisor's paths and older tests -- and keeps them
        #: behaving exactly as before.
        self._trans_env = None
        self._trans_style: str = "bass_swap"
        #: Loop length currently applied to the outgoing deck, in frames. Kept
        #: so a steady loop is not re-set every block.
        self._trans_loop_len: float = 0.0
        #: The outgoing deck's position when the transition started. The
        #: envelope's loop starts are offsets from here, so applying one is a
        #: single addition.
        self._trans_src_origin: float = 0.0
        #: The outgoing deck's rate when the transition started, and the last
        #: RATE_A multiplier applied to it. RATE_A scales the rate the deck
        #: already had -- its beatmatch -- and is only applied when its value
        #: changes, so a steady envelope never overwrites a supervisor nudge.
        self._trans_src_rate: float = 1.0
        self._trans_rate_mult: float = 1.0
        #: Block size the envelope rows were built against.
        self._trans_block: int = blocksize
        #: Resonance a filter knob returns to after automation has used it.
        self._knob_resonance: float = float(config.FILTER_KNOB_RESONANCE)
        #: Set by the control thread before StartTransition is queued, consumed
        #: when it is applied. A single reference assignment, and only one
        #: transition is ever armed at a time. It lives here rather than on the
        #: command because `commands.py` is outside this phase's scope.
        self._armed_plan: tuple | None = None

        # --- echo send (audio thread only) --------------------------------------
        #: Preallocated delay line for `echo_out`. Sized for the slowest tempo
        #: worth mixing, so the ring never has to be reallocated for a BPM.
        self._echo_len: int = int(SAMPLE_RATE * config.ECHO_MAX_SECONDS)
        self._echo_ring = np.zeros((self._echo_len, CHANNELS), dtype=DTYPE)
        self._echo_read_buf = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._echo_work = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._echo_write: int = 0
        self._echo_delay: int = 1
        #: How much of deck A is going to the send this block. Zero for every
        #: style but `echo_out`, and the callback skips the delay entirely then.
        self._echo_send: float = 0.0
        #: What the echo and the reverb were fed last block, and from which
        #: deck: a send ramps from there (:meth:`_feed_send`).
        self._echo_fed: float = 0.0
        self._rv_fed: float = 0.0
        self._fx_src: Deck | None = None
        #: Frames the echo keeps running once its send has closed, so repeats
        #: already in the delay line ring out -- past the hand-over, too -- and
        #: are not cut off. Counted down per block; zero means silent.
        self._echo_ring_left: int = 0
        #: Repeats until the tail is ECHO_RING_OUT_DB down. Multiplied by the
        #: delay time on the audio thread; worked out once here.
        self._echo_ring_repeats: int = tr.echo_ring_repeats(tr.ECHO_FEEDBACK)
        #: Feedback of the running echo; a style may arm its own
        #: (:func:`djai.transition.echo_settings`). A float, read per block.
        self._echo_feedback: float = tr.ECHO_FEEDBACK
        #: And the level its repeats come back at; also a style's own.
        self._echo_return: float = tr.ECHO_RETURN
        #: The echo's tail for this block, kept so the reverb can take it in.
        self._echo_tail = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._echo_tail_live: bool = False

        # --- reverb (audio thread only) -----------------------------------------
        #: A feedback delay network: eight lines mixed through a Householder
        #: matrix, each averaged with the sample before it for damping. Every
        #: delay is at least one callback block long, so a block only ever reads
        #: what earlier blocks wrote -- the network runs block-wise, with every
        #: buffer preallocated here and no per-sample loop in the callback.
        shortest = max(int(blocksize), int(0.030 * SAMPLE_RATE))
        self._rv_delays: tuple[int, ...] = tuple(
            int(round(shortest * r)) for r in _REVERB_RATIOS
        )
        self._rv_len: int = max(self._rv_delays) + MAX_BLOCK + 2
        n_lines = len(self._rv_delays)
        self._rv_ring = np.zeros((n_lines, self._rv_len, CHANNELS), dtype=DTYPE)
        self._rv_read = np.zeros((n_lines, MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rv_prev = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rv_sum = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rv_in = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rv_work = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rv_write: int = 0
        mean_delay = sum(self._rv_delays) / n_lines
        #: Per-pass feedback for a tail of REVERB_TAIL_SECONDS to -60 dB.
        self._rv_feedback: float = 10.0 ** (
            -3.0 * mean_delay / (tr.REVERB_TAIL_SECONDS * SAMPLE_RATE)
        )
        self._rv_mix: float = 2.0 / n_lines
        self._rv_wet: float = REVERB_WET / math.sqrt(n_lines)
        #: This block's send level, from the envelope, and how many frames of
        #: tail are left to run once it has closed.
        self._rv_send: float = 0.0
        self._rv_tail_frames: int = int(tr.REVERB_TAIL_SECONDS * SAMPLE_RATE)
        self._rv_tail: int = 0

        # --- noise riser (audio thread plays it; control thread renders it) -----
        self._riser: np.ndarray | None = None
        self._riser_pos: int = 0
        self._riser_gain: float = 0.0
        self._riser_prev: float = 0.0
        self._rs_work = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._rs_ramp = np.zeros((MAX_BLOCK, 1), dtype=DTYPE)
        #: 1, 2, 3, ... -- scaled by the length actually being ramped over.
        #: It was a 0..1 ramp normalised to the configured block size, which
        #: left any callback shorter than that half-ramped and the rest to
        #: land as a step on the next block (Phase 2.3 fuzz: 0.1 full scale in
        #: one sample, with 1024-frame callbacks on a 2048-frame engine).
        self._rs_steps = np.arange(1, MAX_BLOCK + 1, dtype=DTYPE).reshape(-1, 1)

        # --- master limiter (audio thread only) ---------------------------------
        self._limiter_gain: float = 1.0
        self._abs_buf = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        #: Fraction of the way the gain travels back toward unity per
        #: sub-block. Derived once; the callback only multiplies by it.
        release_frames = max(1.0, config.LIMITER_RELEASE_MS / 1000.0 * SAMPLE_RATE)
        self._limiter_release = 1.0 - math.exp(
            -config.LIMITER_SUBBLOCK / release_frames
        )
        #: Highest sample the master bus produced this block, before limiting.
        #: This is the number that says whether the mix is running hot.
        #: Sub-blocks in which non-finite audio reached the limiter and was
        #: scrubbed. Counted rather than trusted: "cannot happen" and "did not
        #: happen" are different claims.
        self.nonfinite_blocks: int = 0
        self.master_peak_in: float = 0.0
        #: And after. Never above :data:`MASTER_CEILING` by construction.
        self.master_peak: float = 0.0
        #: Current limiter gain, 1.0 when it is doing nothing.
        self.limiter_gain: float = 1.0
        #: Blocks where the backstop clamp had to engage. Should stay zero:
        #: if it ever moves, the limiter has a hole in it.
        self.limiter_clips: int = 0
        #: Blocks the limiter pulled down by more than LIMITER_LOG_REDUCTION_DB,
        #: the lowest gain in the last block, and the lowest since the
        #: supervisor last reported. Counted here, never logged here: the
        #: supervisor reads them and writes the log off the audio thread.
        self.limiter_min_gain: float = 1.0
        self.limiter_heavy_blocks: int = 0
        self.limiter_deepest_gain: float = 1.0
        self._log_reduction_gain: float = 10.0 ** (
            -config.LIMITER_LOG_REDUCTION_DB / 20.0
        )

        # --- cue / pre-listen ---------------------------------------------------
        #: Which deck the cue output carries, or None for no pre-listen. Set
        #: from any thread; the callback reads it once per block.
        self.cue_deck: str | None = None
        self.cue_device = cue_device
        self.cue_channels = cue_channels
        #: Set once start() knows what the hardware actually gave us, so callers
        #: can say plainly at startup whether pre-listen is available.
        self.cue_mode: str = "none"
        self._cue_ring: _Ring | None = (
            _Ring(max(MAX_BLOCK * 2, blocksize * config.CUE_RING_BLOCKS))
            if cue_device is not None
            else None
        )
        self._cue_stream: sd.OutputStream | None = None
        self._cue_out = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self.cue_underruns: int = 0

        # --- session recording --------------------------------------------------
        self.recorder = recorder
        #: What the room hears, for the closed loop (djai.room): a ring the
        #: callback copies the limited master into, read by one control
        #: thread. None until attach_output_tap.
        self.output_tap: _Ring | None = None

        # --- fallback / watchdog ------------------------------------------------
        #: Monotonic time the last callback finished. The watchdog in
        #: djai.fallback compares this against now; a stalled callback is how a
        #: dead engine looks from outside.
        self.last_callback_at: float = time.monotonic()
        #: When set, the callback stops mixing and fills from this object's
        #: ``fill(outdata, frames)`` instead. Rebinding one reference is atomic
        #: under the GIL, so takeover happens on the very next block.
        self.fallback: Any = None

        self._master_gain: float = 1.0
        #: The operator's level (`volume`), at most unity. Multiplies the
        #: master gain, so dips return to it rather than to full.
        self._master_level: float = 1.0
        #: Where the master gain was at the end of the last block; the next
        #: block ramps from here, so a dip never steps.
        self._master_prev: float = 1.0
        self._mg_ramp = np.zeros((MAX_BLOCK, 1), dtype=DTYPE)

        # --- cancelling a blend (Phase 2.1) -------------------------------------
        #: Frames left and total of a cancel fade, the two decks it moves, and
        #: their levels when it began: (src gain, low, mid, high, dst gain).
        self._cx_left: int = 0
        self._cx_total: int = 1
        self._cx_src: Deck | None = None
        self._cx_dst: Deck | None = None
        self._cx_from: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 0.0)
        self._mix = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        #: Where the engine renders, unheard, while the fallback has the output.
        self._shadow = np.zeros((MAX_BLOCK, CHANNELS), dtype=DTYPE)
        self._stream: sd.OutputStream | None = None
        want_stretch = config.TIME_STRETCH_ENABLED if stretch is None else stretch
        self._stretcher: _StretchWorker | None = (
            _StretchWorker(config.STRETCH_CACHE_SIZE) if want_stretch else None
        )
        #: Glide/ride renders at original pitch (the ``keylock`` extra). None
        #: without it, and whenever stretching is off.
        self._ramper: _RampWorker | None = (
            _RampWorker() if want_stretch and ramps_available() else None
        )
        #: Stem mixes rendered at a key-locked deck's tempo (Phase 7a D3/D12).
        #: Its own thread and queue, so a blend's three or four mix renders
        #: never make a glide or ride ramp late.
        self._stem_renderer: _RampWorker | None = (
            _RampWorker("djai-stem-render") if want_stretch and ramps_available() else None
        )
        #: Per deck: the latest finished ramp, and a ride's final whole-track
        #: copy. Rebound by worker threads, read on the audio thread.
        self._ramps: dict[str, LoadedTrack | None] = {"a": None, "b": None}
        #: Per deck, a render of just the coming blend at the load rate, for a
        #: cue armed too close to its blend for the whole-track copy (7a 4c).
        self._load_windows: dict[str, LoadedTrack | None] = {"a": None, "b": None}
        #: Per deck, a key-shifted track at 1.0 for after its glide home (7a 8).
        self._shift_home: dict[str, LoadedTrack | None] = {"a": None, "b": None}
        self._finals: dict[str, LoadedTrack | None] = {"a": None, "b": None}
        #: Ramps swapped under a playhead, for the soak and the log.
        self.ramps_used: int = 0
        #: Per deck, the latest ramp request; an older render landing after a
        #: newer request is dropped rather than published.
        self._ramp_seq: dict[str, int] = {"a": 0, "b": 0}

    # --- lifecycle (main thread) --------------------------------------------

    def start(self) -> None:
        if self.device is None:
            self.device = pick_output_device(self.blocksize)

        # Cue on channels 3/4 of one device: one stream, one clock, nothing to
        # drift. Falls back to master-only rather than refusing to start, since
        # no pre-listen is survivable and no audio is not.
        channels = CHANNELS
        if self.cue_channels is not None:
            need = max(self.cue_channels)
            if _device_channels(self.device) >= need:
                channels = need
                self.cue_mode = f"channels {self.cue_channels[0]}/{self.cue_channels[1]}"
            else:
                self.cue_channels = None
                self.cue_mode = "none"

        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=self.blocksize,
            device=self.device,
            channels=channels,
            dtype="float32",
            callback=self.callback,
        )
        self._stream.start()

        if self.cue_device is not None:
            try:
                self._cue_stream = sd.OutputStream(
                    samplerate=SAMPLE_RATE,
                    blocksize=self.blocksize,
                    device=self.cue_device,
                    channels=CHANNELS,
                    dtype="float32",
                    callback=self._cue_callback,
                )
                self._cue_stream.start()
                self.cue_mode = f"device {self.cue_device}"
            except Exception as exc:
                # Master is already running and must stay that way.
                log.warning("cue device %s unavailable: %s", self.cue_device, exc)
                self._cue_stream = None
                self.cue_device = None
                self._cue_ring = None
                self.cue_mode = "none"

    def stop(self) -> None:
        for attr in ("_cue_stream", "_stream"):
            stream = getattr(self, attr)
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._stretcher is not None:
            self._stretcher.stop()
            self._stretcher = None
        if self._ramper is not None:
            self._ramper.stop()
            self._ramper = None
        if self._stem_renderer is not None:
            self._stem_renderer.stop()
            self._stem_renderer = None
        if self.recorder is not None:
            self.recorder.stop()

    @property
    def running(self) -> bool:
        try:
            return self._stream is not None and bool(self._stream.active)
        except Exception:
            return False  # a closed stream raises rather than answering

    def reopen_stream(self, device: int | str | None) -> None:
        """Replace a dead master stream with one on ``device`` (None: the
        system default). Raises if it will not open.

        The dead one is closed first: opening a device a live stream still
        holds can abort inside PortAudio. On failure the closed stream stays
        as ``_stream``, so ``running`` keeps saying False and the watchdog
        keeps trying. Cue output is not reopened.
        """
        old = self._stream
        channels = getattr(old, "channels", CHANNELS) or CHANNELS
        if device != self.device:
            # Cue on channels 3/4 belonged to the old device.
            channels, self.cue_channels, self.cue_mode = CHANNELS, None, "none"
        try:
            old.close()
        except Exception:
            pass
        stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            blocksize=self.blocksize,
            device=device,
            channels=channels,
            dtype="float32",
            callback=self.callback,
        )
        stream.start()
        self._stream = stream
        self.device = device

    # --- command submission (any non-audio thread) ---------------------------

    def submit(self, cmd: Command) -> bool:
        """Enqueue a command for the audio thread. False if the queue is full.

        Never blocks: dropping a command and reporting it is strictly better
        than stalling a producer that might be the scheduler.
        """
        # A cue is the signal that this track will be needed at a tempo, and it
        # arrives a lead-time before the transition -- exactly the pre-roll the
        # stretch has to fit inside. Requesting here is non-blocking; the work
        # happens on the stretch worker, and if it is not finished when the
        # deck actually loads, _apply falls back to resampling.
        if self._stretcher is not None and isinstance(cmd, LoadTrack):
            self._maybe_request_stretch(cmd)
        try:
            self.queue.put_nowait(cmd)
            return True
        except queue.Full:
            return False

    def _maybe_request_stretch(self, cmd: LoadTrack) -> None:
        """Control thread. Ask for a stretched copy if one would help."""
        deck = self._decks.get(cmd.deck)
        held = self._ramps.get(cmd.deck) or self._finals.get(cmd.deck)
        if (
            held is not None and deck is not None and deck.track is not held
            and (cmd.track is None or held.analysis is not cmd.track.analysis)
        ):
            # Another record for this deck: let its ramp and ride copy (each
            # pinning a whole decoded track) go here, not on the audio thread.
            self.drop_ramp(cmd.deck)
        if cmd.track is None or self._stretcher is None:
            return
        rate = cmd.rate
        if not np.isfinite(rate) or rate <= 0:
            return
        if abs(rate - 1.0) < config.STRETCH_DEADBAND:
            return  # under ~4 cents; not worth the CPU
        if abs(rate - 1.0) > config.MAX_STRETCH_RATIO + 1e-9:
            return  # selector should not have offered this; resampling it is
        if cmd.track.is_stretched:
            return
        deck = self._decks.get(cmd.deck)
        if deck is not None and not deck.key_lock:
            return  # key lock off: this deck resamples, so no copy is wanted
        name = cmd.deck

        def late(copy: LoadedTrack) -> None:
            # Worker thread. A whole-track stretch takes 14-20 s and a cue can
            # arm 5 s before its blend, so the load often resamples; without
            # this the copy then sat unused and the deck played detuned
            # (27-82 c, session_20260928_151220). The audio thread checks it
            # still fits before swapping.
            self.submit(SetKeyLock(deck=name, on=True, track=copy, origin="load_stretch"))

        self._stretcher.request(cmd.track, rate, on_ready=late)

    def set_key_lock(self, name: str, on: bool) -> str:
        """CONTROL THREAD. Turn one deck's key lock on or off.

        Returns what happened: ``"off"``; ``"on"`` when the deck is already at
        original pitch or has nothing to stretch; ``"stretching"`` when a copy
        is being made on the worker and will swap in when it exists;
        ``"out of range"``; or ``"unavailable"`` when time-stretch is disabled.
        """
        deck = self._decks.get(name)
        if deck is None:
            raise ValueError(f"unknown deck {name!r}")
        on = bool(on)
        self.submit(SetKeyLock(deck=name, on=on, origin="key_lock"))
        if not on:
            return "off"
        if self._stretcher is None:
            return "unavailable"
        track = deck.track
        rate = deck.load_rate
        if track is None or track.is_stretched or abs(rate - 1.0) < config.STRETCH_DEADBAND:
            return "on"
        if abs(rate - 1.0) > config.MAX_STRETCH_RATIO + 1e-9:
            return "out of range"

        def swap_in(copy: LoadedTrack) -> None:
            # Worker thread. Only a submit: the audio thread checks the copy is
            # still of the track under the playhead before it swaps.
            self.submit(SetKeyLock(deck=name, on=True, track=copy, origin="key_lock"))

        self._stretcher.request(track, rate, on_ready=swap_in)
        return "stretching"

    @property
    def ramps_available(self) -> bool:
        """Can glides and rides be rendered at original pitch here?"""
        return self._ramper is not None

    def request_ramp(self, name: str, steps: list[tuple[int, float]]) -> bool:
        """CONTROL THREAD. Render a glide or ride at original pitch.

        ``steps`` are ``(original frame, rate)`` in order, as scheduled. The
        render covers a bar before the first step to two bars after the last,
        and is swapped in by the first step that lands once it exists; steps
        before that resample, as they always have. False when there is nothing
        to do or no way to do it (key lock off, no ``keylock`` extra, a rate
        out of stretch range).
        """
        deck = self._decks.get(name)
        if self._ramper is None or deck is None or not deck.key_lock or not steps:
            return False
        track = deck.track
        if track is None:
            return False
        source = track.source if track.source is not None else track
        bar = int(round(4 * 60.0 / max(source.analysis.bpm, 1e-6) * SAMPLE_RATE))
        start = max(int(deck.position), int(steps[0][0]) - bar)
        end = int(steps[-1][0]) + 2 * bar
        self._ramp_seq[name] += 1
        seq = self._ramp_seq[name]
        self._ramps[name] = None  # a superseded ramp must not land

        def ready(ramp: LoadedTrack) -> None:
            if self._ramp_seq[name] == seq:  # still the plan in force
                self._ramps[name] = ramp  # one rebind; the audio thread reads it

        return self._ramper.request(source, start, float(deck.rate), list(steps), end, ready,
                                    pitch_scale=float(deck.pitch_scale))

    def request_load_window(
        self, name: str, track: LoadedTrack, rate: float, start: int, end: int,
    ) -> bool:
        """CONTROL THREAD. Render the coming blend of ``track`` at ``rate``.

        For a cue armed closer to its blend than a whole-track stretch takes
        (14-20 s measured, against arm leads of 5-17 s): the ramp worker
        renders only ``start``..``end`` (seconds of CPU), the load plays it,
        and the whole-track copy takes over when it lands. A window that
        finishes after the load swaps in by the load_stretch path. False when
        it is not needed or cannot be made.
        """
        deck = self._decks.get(name)
        if (
            self._ramper is None or deck is None or not deck.key_lock
            or track is None or track.is_stretched
            or abs(rate - 1.0) < config.STRETCH_DEADBAND
            or abs(rate - 1.0) > config.MAX_STRETCH_RATIO + 1e-9
            or (self._stretcher is not None and self._stretcher.get(track, rate) is not None)
        ):
            return False
        self._load_windows[name] = None

        def ready(window: LoadedTrack) -> None:
            self._load_windows[name] = window  # one rebind; the load reads it
            self.submit(SetKeyLock(deck=name, on=True, track=window, origin="load_stretch"))

        return self._ramper.request(track, int(start), float(rate), [], int(end), ready)

    def request_key_shift(
        self, name: str, track: LoadedTrack, rate: float, pitch_scale: float, start: int,
    ) -> bool:
        """CONTROL THREAD. Render ``track`` transposed by ``pitch_scale`` (7a step 8).

        Two renders on the ramp worker, from ``start`` (a bar before the entry)
        to the end: at ``rate`` for the blend -- the load takes it -- and at 1.0
        for after the glide home. Measured 9-14 s for a whole track. A render
        that misses the load leaves the deck unshifted (the blend runs with
        the existing clash handling; the engine counts it). False when it
        cannot be made here (no keylock extra, key lock off, rate out of range).
        """
        deck = self._decks.get(name)
        if (
            self._ramper is None or deck is None or not deck.key_lock or track is None
            or abs(rate - 1.0) > config.MAX_STRETCH_RATIO + 1e-9
        ):
            return False
        end = track.audio.shape[0] - 2
        start = max(0, min(int(start), end - 1))
        self._load_windows[name] = None
        self._shift_home[name] = None

        def at_rate(render: LoadedTrack) -> None:
            self._load_windows[name] = render

        def at_home(render: LoadedTrack) -> None:
            self._shift_home[name] = render

        ok = self._ramper.request(track, start, float(rate), [], end, at_rate,
                                  pitch_scale=float(pitch_scale))
        if ok:
            self._ramper.request(track, start, 1.0, [], end, at_home,
                                 pitch_scale=float(pitch_scale))
        return ok

    def request_stem_render(
        self, mix: LoadedTrack, start: int, rate: float, end: int,
        pitch_scale: float, on_ready, on_failed=None,
    ) -> bool:
        """CONTROL/WORKER THREAD. Render a stem mix at a deck's tempo and pitch.

        ``mix`` is at original rate; the render covers original frames
        ``start``..``end`` at ``rate``, transposed by ``pitch_scale``, and plays
        on a key-locked deck exactly as its stretched track does. False when no
        stem worker exists or its queue is full: the caller skips the move.
        """
        if self._stem_renderer is None:
            return False
        return self._stem_renderer.request(
            mix, int(start), float(rate), [], int(end), on_ready,
            pitch_scale=float(pitch_scale), on_failed=on_failed,
        )

    @property
    def stem_renders_available(self) -> bool:
        """Can stem mixes follow a key-locked deck's tempo here?"""
        return self._stem_renderer is not None

    def request_final(self, name: str, rate: float) -> bool:
        """CONTROL THREAD. A whole-track copy at a ride's final rate.

        Without it a ride leaves the deck resampled -- detuned by the whole
        ride -- until the track ends. The copy is made on the stretch worker
        (the Rubber Band tool; no extra needed) and goes in once the deck is at
        that rate: straight away if the ride has landed, else as the exit from
        the ride's ramp, else at the step that reaches it.
        """
        deck = self._decks.get(name)
        if self._stretcher is None or deck is None or not deck.key_lock:
            return False
        track = deck.track
        if track is None or not np.isfinite(rate):
            return False
        if abs(rate - 1.0) < config.STRETCH_DEADBAND or abs(rate - 1.0) > config.MAX_STRETCH_RATIO + 1e-9:
            return False
        source = track.source if track.source is not None else track
        self._finals[name] = None

        def arrived(copy: LoadedTrack) -> None:
            self.submit(SetKeyLock(deck=name, on=True, track=copy, origin="ride_final"))

        if deck.pitch_scale != 1.0:
            # A shifted deck's final copy keeps its key: rendered with it.
            if self._ramper is None:
                return False
            return self._ramper.request(source, 0, float(rate), [], source.audio.shape[0] - 2,
                                        arrived, pitch_scale=float(deck.pitch_scale))
        self._stretcher.request(source, float(rate), on_ready=arrived)
        return True

    def drop_ramp(self, name: str) -> None:
        """CONTROL THREAD. Forget a deck's ramp and ride copy: the plan they were
        made for was cancelled, or the deck is loading another record. The deck
        leaves a ramp it is on by itself once its rate no longer matches."""
        if name in self._ramp_seq:
            self._ramp_seq[name] += 1
            self._ramps[name] = None
            self._finals[name] = None

    def _settle_final(self, deck: Deck) -> None:
        """AUDIO THREAD. Put a ride's final copy where it belongs, if it can go yet."""
        copy = self._finals.get(deck.name)
        current = deck.track
        if copy is None or current is None or current is copy:
            return
        if copy.analysis is not current.analysis:
            self._finals[deck.name] = None
            return
        if current.segments is not None:
            deck.ramp_exit = copy  # taken when the deck leaves the ramp
        elif abs(deck.rate - copy.stretch_rate) < config.STRETCH_DEADBAND:
            deck.swap_audio(copy)
            deck.load_rate = copy.stretch_rate  # key lock re-requests at this rate
            self._finals[deck.name] = None

    def retune_master(self, name: str) -> None:
        """CONTROL THREAD. Re-derive the master tempo after a grid correction.

        Only for the master deck, and only its beat clock: the audio is not
        touched and plays at exactly the speed it did. One float assignment,
        atomic under the GIL. The supervisor re-baselines both decks after.
        """
        deck = self._decks.get(name)
        if deck is None or deck.track is None or self.master_deck != name:
            return
        self._beats_per_frame = deck.track.analysis.bpm * deck.rate / 60.0 / SAMPLE_RATE

    def hand_master_to(self, name: str, rate: float | None = None) -> float:
        """CONTROL THREAD. Make this deck the beat clock, at its own tempo.

        Called when a transition has finished and the deck that is now the mix
        is playing at a different tempo from the one the clock was counting --
        which is what a set that travels from 100 to 128 BPM does. Without it
        the clock stays on whatever the night opened at, every later track is
        stretched back to that, and the tempo journey is silently undone.

        Two plain attribute writes, the same ones :meth:`_set_master` makes and
        the audio thread re-reads each block, as :meth:`retune_master` already
        does from this thread.
        """
        deck = self._decks.get(name)
        if deck is None or deck.track is None:
            return self.master_bpm
        # `rate` is given when the caller knows the rate the deck was *asked*
        # for: a ride step. The deck's own rate also carries the supervisor's
        # temporary phase nudges, and a clock that absorbed those would make
        # each nudge permanent.
        effective = deck.track.analysis.bpm * max(
            rate if rate is not None else deck.rate, 1e-6
        )
        if effective <= 0:
            return self.master_bpm
        self.master_deck = name
        self._beats_per_frame = effective / 60.0 / SAMPLE_RATE
        return effective

    def attach_output_tap(self, seconds: float = 8.0) -> tuple[_Ring, int]:
        """Start copying the master output into a ring. Control thread.

        The ring is allocated here, never in the callback, and published with
        one rebind. Returns it with the engine frame its first sample will be,
        so a reader can place what it takes on the set's timeline -- to within
        the one block that may be in flight while this runs.
        """
        tap = _Ring(max(MAX_BLOCK * 2, int(SAMPLE_RATE * seconds)))
        start = self.frames_played
        self.output_tap = tap
        return tap, start

    def release_stretches(self, keep_track_ids: set[str]) -> int:
        """CONTROL THREAD. Free stretched copies no deck needs; returns count.

        Measured need: the stretch cache held up to four full-length copies
        whether or not anything still used them. A deck that still holds a
        copy keeps it -- the outgoing deck after a transition, for instance --
        and that copy is released at the next call after the deck moves on.
        """
        if self._stretcher is None:
            return 0
        return self._stretcher.retain(set(keep_track_ids))

    def _set_master(self, name: str, effective_bpm: float) -> None:
        """Point the master beat clock at a deck. AUDIO THREAD only."""
        self.master_deck = name
        self._beats_per_frame = effective_bpm / 60.0 / SAMPLE_RATE

    # --- introspection (main / monitor thread) -------------------------------

    def deck(self, name: str) -> Deck:
        return self._decks[name]

    @property
    def transition_active(self) -> bool:
        return self._trans_active

    @property
    def clock(self) -> tuple[int, float, float, float]:
        """``(frames_played, master_beat, position_a, position_b)`` as of one
        callback. Use this, not the individual attributes, whenever two of them
        are compared -- see :attr:`_clock`."""
        return self._clock

    @property
    def master_bpm(self) -> float:
        """Tempo of the master beat clock, in BPM."""
        return self._beats_per_frame * 60.0 * SAMPLE_RATE

    def deck_in_transition(self, name: str) -> bool:
        if not self._trans_active:
            return False
        deck = self._decks.get(name)
        return deck is not None and (
            deck is self._trans_from or deck is self._trans_to
        )

    @property
    def transition_progress_bars(self) -> float:
        if not self._trans_active:
            return 0.0
        return self._trans_frames * self._trans_bars_per_frame

    def deck_state(self, name: str) -> DeckState:
        from djai import phrase  # local import: phrase imports deck, not engine

        deck = self._decks[name]
        track = deck.track
        analysis = track.analysis if track else None
        return DeckState(
            name=name,
            title=analysis.title if analysis else None,
            bpm=round(analysis.bpm * deck.rate, 2) if analysis else None,
            native_bpm=round(analysis.bpm, 2) if analysis else None,
            key=analysis.key_name if analysis else None,
            camelot=analysis.camelot if analysis else None,
            playing=deck.playing,
            ended=deck.ended,
            transport=deck.transport.value,
            position_bars=(
                round(phrase.bar_at_frame(analysis, deck.position), 2)
                if analysis
                else 0.0
            ),
            remaining_seconds=(
                round(deck.remaining_frames / SAMPLE_RATE / max(deck.rate, 1e-6), 1)
                if analysis
                else 0.0
            ),
            gain=round(deck.gain.target, 3),
            eq=(
                round(deck.eq_low.target, 3),
                round(deck.eq_mid.target, 3),
                round(deck.eq_high.target, 3),
            ),
            rate=round(deck.rate, 5),
            key_lock=bool(deck.key_lock),
            filter=round(deck.filter_pos.target, 3),
            filter_resonance=round(deck.filter_res, 3),
            loop_active=bool(deck.loop_active),
            loop_beats=(
                round(deck.loop_region[1] / (analysis.beat_period * SAMPLE_RATE), 3)
                if analysis and deck.loop_active
                else 0.0
            ),
            pitch_percent=round((deck.rate - 1.0) * 100.0, 2),
            manual_pitch=bool(deck.manual_pitch),
        )

    # --- command application (AUDIO THREAD) ----------------------------------

    def _apply(self, cmd: Command) -> None:
        """Apply one command. Assignments and float math only."""
        if isinstance(cmd, LoadTrack):
            deck = self._decks.get(cmd.deck)
            if self._trans_active and deck is not None and (
                deck is self._trans_from or deck is self._trans_to
            ):
                # Validated when it was queued, but a blend has started since:
                # swapping the audio under a deck the room is hearing is a
                # jump. The supervisor refuses this at submit time; this is
                # the same rule at apply time, where the race is closed.
                deck = None
            if deck is not None:
                start = cmd.start_frame
                anchor = self._decks.get(cmd.anchor_deck) if cmd.anchor_deck else None
                since = 0.0
                if (
                    anchor is not None and anchor.playing and anchor.track is not None
                    and anchor.rate > 0 and not anchor.loop_active and not anchor.reversing
                ):
                    since = (anchor.position - cmd.anchor_frame) / anchor.rate
                if since and abs(since) <= 4 * 60.0 / anchor.track.analysis.bpm * SAMPLE_RATE:
                    # Placed from where the deck it was matched to really is.
                    # execute_at was worked out at that deck's rate when armed;
                    # a ride or glide step in between moves when it reaches the
                    # planned frame, and the entry landed 100-700 ms out of
                    # phase, which the supervisor then hard-resynced
                    # (session_20260928_151220). This also covers a late release.
                    # Only within a bar and on a deck playing straight: a jump,
                    # loop or reverse since arming is not tempo drift, and
                    # following it would carry the entry anywhere (the action
                    # fuzz drove it to -425541).
                    start = max(0, start + int(round(since * cmd.rate)))
                elif not cmd.is_immediate and self.frames_played > cmd.execute_at:
                    # The command was released late -- the scheduler polls every
                    # 2 ms and commands are applied at the top of a callback, so
                    # a cue lands up to a block after its musical moment. Start
                    # the deck where it *would* have been had it fired on time,
                    # instead of at the cue point a block too late: that lateness
                    # is otherwise a systematic ~12-24 ms phase error at the
                    # start of every transition, which the drift monitor then
                    # has to hard-resync away.
                    late = self.frames_played - cmd.execute_at
                    start += int(round(late * cmd.rate))

                # Use the pre-stretched copy if the worker finished in time.
                # A dict lookup and a reference swap -- no blocking, and if it
                # is not ready we simply resample as before.
                track = cmd.track
                shifted = 1.0
                if (
                    self._stretcher is not None
                    and track is not None
                    and not track.is_stretched
                    and deck.key_lock
                ):
                    ready = self._stretcher.get(track, cmd.rate)
                    window = self._load_windows.get(cmd.deck)
                    if cmd.pitch_scale != 1.0:
                        # A key-shift: its own render, or none at all -- an
                        # unshifted copy would put the clash back (7a step 8).
                        if (
                            window is not None and window.source is track
                            and abs(window.pitch_scale - cmd.pitch_scale) < 1e-9
                            and abs(window.stretch_rate - cmd.rate) < config.STRETCH_DEADBAND
                            and window.segments[0, 0] <= start < window.window_end
                        ):
                            track = window
                            shifted = cmd.pitch_scale
                            self.key_shifts += 1
                        else:
                            self.key_shift_misses += 1
                    if shifted != 1.0:
                        pass
                    elif ready is not None:
                        track = ready
                        self.stretched_loads += 1
                    elif (
                        window is not None and window.source is track
                        and window.pitch_scale == 1.0
                        and abs(window.stretch_rate - cmd.rate) < config.STRETCH_DEADBAND
                        and window.segments[0, 0] <= start < window.window_end
                    ):
                        # The blend itself, rendered at this rate: the whole
                        # track follows by the load_stretch path when it lands.
                        track = window
                        self.window_loads += 1
                    elif abs(cmd.rate - 1.0) >= config.STRETCH_DEADBAND:
                        self.resampled_loads += 1

                # A pause is a re-load of the audio the deck is already
                # running, stopped at the current playhead. Nothing about the
                # resulting position distinguishes it from a fresh cue, so
                # record it here, where both the before and after are visible.
                # Compared against cmd.track, not the possibly stretch-swapped
                # `track` above: the caller pauses by handing back the object
                # the deck already holds, and the swap would break that match.
                was_running_this = deck.playing and deck.track is cmd.track
                same_track = deck.track is not None and cmd.track is not None and (
                    deck.track.analysis is cmd.track.analysis
                )
                if not same_track:
                    # A different record: the old pitch fader position does
                    # not come with it. A pause or re-cue of the same one keeps it.
                    deck.manual_pitch = False
                if not same_track or cmd.pitch_scale != 1.0:
                    # The key it now plays in. A blend's load lands on a deck
                    # already holding the same record from its cue, so "a new
                    # record" alone left a played shift at 1.0 here -- and the
                    # glide after the blend was rendered unshifted and jumped the
                    # track back to its own key (ear check, 7_after_keyshift: -100 c
                    # for 5 s after the blend, then 0 c). A pause keeps its key.
                    deck.pitch_scale = shifted
                    # Nor does a loop, which is in the old record's frames. A
                    # deck that left a blend on a loop roll kept it, and the
                    # next track played a quarter-beat stutter there -- unseen
                    # by the supervisor, which skips looping decks -- until the
                    # next blend jumped it to its slip. attach resets the rest.
                    deck.clear_loop()

                deck.attach(track, start)
                deck.set_rate(cmd.rate)
                deck.load_rate = cmd.rate
                deck.playing = cmd.play
                deck.paused = bool(was_running_this and not cmd.play)
                if cmd.play:
                    # Starting a deck is what ends a stop. Without this the
                    # flag latched for the life of the process and the
                    # autopilot never ran again after a panic.
                    self.stop_requested = False
                if cmd.master and cmd.track is not None:
                    self._set_master(cmd.deck, cmd.track.analysis.bpm * cmd.rate)
                if self._trans_from is deck or self._trans_to is deck:
                    self._end_transition()

        elif isinstance(cmd, StartTransition):
            src = self._decks.get(cmd.from_deck)
            dst = self._decks.get(cmd.to_deck)
            if (
                src is not None and dst is not None and cmd.total_frames > 0
                # Never restart a blend part-way: a second transition queued
                # before the first began arrives here while it is running.
                and not self._trans_active
            ):
                self._trans_from = src
                self._trans_to = dst
                # A new blend supersedes a cancel fade still running.
                self._cx_src = self._cx_dst = None
                self._cx_left = 0
                self._trans_frames = 0.0
                self._trans_total = float(cmd.total_frames)
                self._trans_bars_per_frame = tr.TRANSITION_BARS / self._trans_total
                self._trans_active = True
                dst.playing = True

                # Take the envelope the control thread built for this one.
                # Nothing is computed here: it is a reference swap and three
                # scalar reads.
                plan = self._armed_plan
                self._armed_plan = None
                if plan is None:
                    self._trans_env = None
                    self._trans_style = "bass_swap"
                    self._echo_delay = 1
                    self._echo_send = 0.0
                else:
                    (env, style, block, delay, needs_echo, riser, needs_reverb,
                     feedback, repeats, echo_return) = plan
                    self._trans_env = env
                    self._trans_style = style
                    self._trans_block = block
                    self._echo_delay = delay
                    self._echo_feedback = feedback
                    self._echo_ring_repeats = repeats
                    self._echo_return = echo_return
                    self._echo_send = 0.0
                    self._riser = riser
                    # Gated to deck A's beats from the planned downbeat: a late
                    # release starts that far into the riser, as the loop
                    # origin below steps back by it (round 2: "a little early").
                    self._riser_pos = (0 if cmd.is_immediate
                                       else max(0, int(self.frames_played - cmd.execute_at)))
                    self._riser_gain = 0.0
                    self._riser_prev = 0.0
                    self._rv_send = 0.0
                    if needs_reverb and self._rv_tail <= 0:
                        # A fresh network, unless a previous tail is still
                        # ringing -- that is allowed to carry on. One memset.
                        self._rv_ring.fill(0.0)
                    self._trans_loop_len = 0.0
                    src.clear_loop()
                    # Loop offsets count from the downbeat the transition was
                    # placed on. A late release has already carried the deck
                    # past it, so step back by the lateness -- the same once-
                    # per-command correction LoadTrack applies above, and
                    # nothing per block.
                    origin = src.position
                    if not cmd.is_immediate and self.frames_played > cmd.execute_at:
                        origin -= (self.frames_played - cmd.execute_at) * src.rate
                    self._trans_src_origin = origin
                    self._trans_src_rate = src.rate
                    self._trans_rate_mult = 1.0
                    if needs_echo and self._echo_ring_left <= 0:
                        # Start from silence so a dead tail's leftovers cannot
                        # sound again. One memset, once. A tail still ringing
                        # from the last transition is left to finish.
                        self._echo_ring.fill(0.0)
                        self._echo_write = 0

        elif isinstance(cmd, SetEQ):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.set_eq(cmd.low, cmd.mid, cmd.high)

        elif isinstance(cmd, SetStems):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.set_stems(cmd.levels)

        elif isinstance(cmd, CancelTransition):
            self._cancel_transition(cmd.fade_frames)

        elif isinstance(cmd, SetReverse):
            deck = self._decks.get(cmd.deck)
            if deck is not None and deck.track is not None:
                deck.set_reverse(cmd.on)

        elif isinstance(cmd, SetRiser):
            if cmd.riser is not None:
                self._riser = cmd.riser
                self._riser_pos = 0
                self._riser_prev = 0.0
            self._riser_gain = float(cmd.gain)

        elif isinstance(cmd, SetMasterGain):
            self._master_gain = float(cmd.gain)

        elif isinstance(cmd, SetTrim):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.set_trim(cmd.trim, cmd.frames)

        elif isinstance(cmd, SetMasterLevel):
            self._master_level = min(1.0, max(0.0, float(cmd.level)))

        elif isinstance(cmd, SetGain):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.set_gain(cmd.gain)
                # A manual level move outranks the crossfade's gain automation,
                # for the same reason a manual bass kill outranks its EQ
                # automation: the transition rewrites these every block, so a
                # running fade would undo the operator on the next one.
                if self._trans_from is deck or self._trans_to is deck:
                    self._end_transition()

        elif isinstance(cmd, SetFilter):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.set_filter(cmd.position, cmd.resonance)

        elif isinstance(cmd, SetLoop):
            deck = self._decks.get(cmd.deck)
            if deck is not None and deck.track is not None:
                deck.set_loop(cmd.start_frame, cmd.length_frames)

        elif isinstance(cmd, ExitLoop):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                deck.clear_loop()

        elif isinstance(cmd, BeatJump):
            deck = self._decks.get(cmd.deck)
            if deck is not None and deck.track is not None:
                deck.jump(cmd.frames)

        elif isinstance(cmd, SetPitch):
            deck = self._decks.get(cmd.deck)
            if deck is not None and deck.track is not None:
                deck.set_rate(cmd.rate)
                deck.manual_pitch = True
                # Back at its own tempo, a deck has no use for the stretched
                # copy it was given: playing it would resample by 1/stretch and
                # put the pitch out by exactly the stretch it was meant to
                # hide. The master glide ends here on every track, so this is
                # what leaves a solo track bit-identical to its source file.
                # swap_audio keeps the playhead and crossfades the buffers, so
                # it does not click, and it refuses anything that is not this
                # deck's own track.
                track = deck.track
                if (
                    track.is_stretched
                    and track.source is not None
                    and abs(cmd.rate - 1.0) < config.STRETCH_DEADBAND
                    # A ramp holds the glide's last steps at original pitch
                    # itself; it hands over only when the glide lands on 1.0,
                    # or its final steps inside the deadband ping-pong off it.
                    and (track.segments is None or cmd.rate == 1.0)
                ):
                    if deck.pitch_scale != 1.0:
                        # Home at its own tempo, still in its shifted key: the
                        # 1.0 render, never the source (7a step 8).
                        home = self._shift_home.get(cmd.deck)
                        if home is not None and home.source is track.source:
                            deck.swap_audio(home)
                    else:
                        deck.swap_audio(track.source)
                    deck.load_rate = 1.0
                elif deck.key_lock:
                    # A glide or ride rendered at original pitch, once it exists
                    # and covers the playhead: from here the steps are in it.
                    ramp = self._ramps.get(cmd.deck)
                    if (
                        ramp is not None
                        and ramp is not track
                        and ramp.analysis is track.analysis
                        and ramp.segments[0, 0] <= deck.position < ramp.window_end
                        # Only for the step it was rendered for: a manual or
                        # action-language pitch move is not a ramp's rate. Its
                        # segment may start a moment ahead: a step's frame is
                        # an estimate, and one landing early would otherwise
                        # wait for the next step (the deck side of this is in
                        # Deck.read's off-rate test).
                        and (
                            abs(ramp.buffer_pos(deck.position)[1] - cmd.rate)
                            < config.STRETCH_DEADBAND
                            or abs(ramp.buffer_pos(
                                deck.position + RAMP_SWAP_LOOKAHEAD_S * SAMPLE_RATE
                                * cmd.rate)[1] - cmd.rate)
                            < config.STRETCH_DEADBAND
                        )
                    ):
                        deck.swap_audio(ramp)
                        self.ramps_used += 1
                    self._settle_final(deck)
                if self.master_deck == cmd.deck:
                    # The master's fader moves the master clock with it, so the
                    # other deck is corrected toward the new tempo.
                    self._beats_per_frame = (
                        deck.track.analysis.bpm * cmd.rate / 60.0 / SAMPLE_RATE
                    )

        elif isinstance(cmd, SyncDeck):
            deck = self._decks.get(cmd.deck)
            if deck is not None and deck.track is not None:
                deck.set_rate(cmd.rate)
                deck.manual_pitch = False
                # Always a new timeline for the supervisor, shifted or not.
                deck.jump(cmd.shift_frames)

        elif isinstance(cmd, SetKeyLock):
            deck = self._decks.get(cmd.deck)
            if deck is not None and cmd.origin == "ride_final":
                # A ride's final copy is a result, not a key lock switch: it
                # never turns key lock back on, and parks only while it is on.
                if deck.key_lock and cmd.track is not None:
                    self._finals[cmd.deck] = cmd.track
                    self._settle_final(deck)
            elif deck is not None and cmd.origin == "load_stretch":
                # A cue's copy that finished after the load: a result, not a
                # switch. Only onto that same source, key lock still on, and
                # only while the copy is nearer the deck's rate than resampling
                # is -- a supervisor nudge still takes it, a glide half-way
                # home does not.
                current = deck.track
                copy = cmd.track
                if (
                    deck.key_lock and copy is not None and current is not None
                    and copy is not current
                    and abs(copy.pitch_scale - deck.pitch_scale) < 1e-9
                    and (copy.source is current
                         # a blend window giving way to the whole-track copy --
                         # one rate, one segment. A glide or ride ramp keeps
                         # playing: early in a glide home its rate is still
                         # near the copy's, and the copy replaced it for up to
                         # a step (7a soak: 1.0 s and 1.6 s off its rate).
                         or (current.segments is not None and current.segments.shape[0] == 1
                             and copy.segments is None
                             and current.source is copy.source))
                    and abs(deck.rate - copy.stretch_rate) < abs(deck.rate - 1.0) / 2
                ):
                    deck.swap_audio(copy)
                    self.late_stretch_swaps += 1
            elif deck is not None:
                deck.key_lock = cmd.on
                current = deck.track
                if current is not None:
                    if not cmd.on and current.source is not None:
                        # Back to resampling: the original under the playhead,
                        # and its own key -- a key-shift needs key lock (D5).
                        deck.swap_audio(current.source)
                        deck.pitch_scale = 1.0
                    elif cmd.on and cmd.track is not None and cmd.track.source is current:
                        deck.swap_audio(cmd.track)

        elif isinstance(cmd, SwapStems):
            deck = self._decks.get(cmd.deck)
            if deck is not None and cmd.track is not None:
                # swap_audio refuses anything that is not this deck's own
                # track, so a stale mix from a superseded transition cannot
                # land on the wrong music.
                track = cmd.track
                if (
                    deck.key_lock and not track.is_stretched
                    and self._stretcher is not None
                    # A shifted deck at its own tempo too: Animals at 1.0x
                    # went back to its raw source, a semitone down, mid-blend
                    # (round 4, Low -> Animals echo out: "weird pitch change").
                    and (abs(deck.load_rate - 1.0) >= config.STRETCH_DEADBAND
                         or deck.pitch_scale != 1.0)
                ):
                    # Back to the full track on a key-locked deck: the copy at
                    # the deck's rate, if it exists, not the raw source that
                    # would play resampled. A late copy still arrives by the
                    # load_stretch path, which matches on this source.
                    copy = self._stretcher.get(track, deck.load_rate)
                    if deck.pitch_scale != 1.0:
                        # A shifted deck goes back to its shifted track.
                        copy = None
                        for shifted in (self._load_windows.get(cmd.deck),
                                        self._shift_home.get(cmd.deck)):
                            if (
                                shifted is not None and shifted.source is track
                                and abs(shifted.pitch_scale - deck.pitch_scale) < 1e-9
                                and abs(shifted.stretch_rate - deck.rate)
                                < config.WINDOW_RATE_TOLERANCE
                            ):
                                copy = shifted
                                break
                    if copy is not None:
                        track = copy
                deck.swap_audio(track)

        elif isinstance(cmd, Cut):
            if cmd.deck == "master":
                for deck in self._decks.values():
                    deck.set_gain(0.0)
                self._end_transition()
                self._silence_effects()
            else:
                deck = self._decks.get(cmd.deck)
                if deck is not None:
                    deck.set_gain(0.0)
                    if self._trans_from is deck or self._trans_to is deck:
                        self._end_transition()

        elif isinstance(cmd, KillBass):
            level = 0.0 if cmd.killed else 1.0
            if cmd.deck == "master":
                for deck in self._decks.values():
                    deck.set_eq(low=level)
                # A manual bass kill outranks the transition's bass automation.
                self._end_transition()
            else:
                deck = self._decks.get(cmd.deck)
                if deck is not None:
                    deck.set_eq(low=level)
                    if self._trans_from is deck or self._trans_to is deck:
                        self._end_transition()

        elif isinstance(cmd, SetRate):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                # Deliberately does NOT retune the master clock, even when this
                # is the master deck. SetRate exists for drift correction, and
                # a correction measured *against* the master clock must not
                # move it -- otherwise the reference chases the deck, drift can
                # never read as zero, and the nudge is never taken back off.
                # The master tempo changes only on LoadTrack(master=True) and
                # at transition handover.
                deck.set_rate(cmd.rate)

        elif isinstance(cmd, Resync):
            deck = self._decks.get(cmd.deck)
            if deck is not None:
                frame = cmd.frame
                if not cmd.is_immediate and self.frames_played > cmd.execute_at:
                    # Released late, like a LoadTrack: land where the deck would
                    # have been on time. Without this the deck sat up to a block
                    # behind, read as -20..-46 ms drift, and resynced again every
                    # bar (session_20261014_200847).
                    frame += (self.frames_played - cmd.execute_at) * deck.rate
                deck.resync(frame)

        elif isinstance(cmd, Stop):
            # STOP has a defined post-state, and every deck lands in it.
            #
            # It used to zero the gains, clear `playing`, and stop there. That
            # left `paused` untouched, so what a deck reported afterwards
            # depended on what it had been doing before -- and it left the
            # gains at zero with nothing to restore them, so a later PLAY was
            # silent for no visible reason.
            #
            # What it deliberately does NOT do: tear down the stream, or
            # detach the tracks. Both decks stay loaded and ready.
            for deck in self._decks.values():
                # `jump`, not `set`: a stopped deck is never read, so its
                # parameter ramps stop advancing. A ramped target would leave
                # the deck reporting a level of 1.0 that it no longer has, and
                # the next PLAY would spend a block fading down from it.
                # Nothing is audible either way -- `playing` goes false in this
                # same block -- but the state has to mean what it says.
                deck.gain.jump(0.0)
                deck.playing = False
                deck.paused = False
                deck.set_eq(low=1.0, mid=1.0, high=1.0)
                deck.filter_pos.jump(0.0)
                if deck.track is not None:
                    deck.position = 0.0
                    deck.ended = False
            self._end_transition()
            self._echo_send = 0.0
            self._silence_effects()
            self.stop_requested = True

    def _end_transition(self) -> None:
        self._trans_active = False
        self._trans_from = None
        self._trans_to = None
        self._trans_env = None
        # Dropping the send is what stops the delay line being read at all.
        self._echo_send = 0.0
        # The reverb's send closes; its tail rings on by itself. The riser is
        # over the moment the transition is.
        self._rv_send = 0.0
        self._riser_gain = 0.0

    def _silence_effects(self) -> None:
        """Panic: no reverb tail and no riser keep sounding. AUDIO THREAD."""
        self._rv_send = self._rv_fed = 0.0
        self._rv_tail = 0
        self._echo_send = self._echo_fed = 0.0
        self._echo_ring_left = 0
        self._riser_gain = 0.0
        self._riser_prev = 0.0

    def arm_transition_plan(
        self,
        style: str,
        total_frames: int,
        bpm: float,
        loop_delay_beats: int = 0,
        loop_word_beats: float = 0.0,
    ) -> str:
        """Build the envelope for the next transition. **Control thread only.**

        Every allocation this transition will ever need happens here: the
        envelope array and the delay time. The audio thread then only reads
        them. Returns the style actually armed.
        """
        if style not in tr.STYLES:
            log.warning("unknown transition style %r armed as bass_swap", style)
            style = "bass_swap"
        env = tr.build_envelope(
            style, int(total_frames), self.blocksize, bpm, SAMPLE_RATE,
            loop_delay_beats=loop_delay_beats, loop_word_beats=loop_word_beats,
        )
        beats, feedback, echo_return = tr.echo_settings(style)
        delay = max(1, min(self._echo_len - 1,
                           tr.echo_delay_frames(bpm, SAMPLE_RATE, beats)))
        self._armed_plan = ((env, style, self.blocksize, delay) + self._effects_for(env, bpm)
                            + (feedback, tr.echo_ring_repeats(feedback), echo_return))
        return style

    def _effects_for(self, env, bpm: float = 0.0) -> tuple[bool, "np.ndarray | None", bool]:
        """CONTROL THREAD. What an envelope needs: echo, a rendered riser, reverb."""
        needs_echo = bool(env[:, tr.ECHO_SEND].max() > 0.0)
        needs_reverb = bool(env[:, tr.REVERB_SEND].max() > 0.0)
        riser = None
        active = np.nonzero(env[:, tr.RISER_GAIN] > 0.0)[0]
        if active.size:
            # Long enough for every block the gain is up, plus the block its
            # ramp back down runs over.
            beat = 60.0 / bpm * SAMPLE_RATE if bpm > 0 and config.TRANSITION_RISER_GATED else 0.0
            # Row i is read for the block that starts (i - 1) blocks in, and
            # the riser plays from the first block its gain is up.
            offset = max(0, int(active[0]) - 1) * self.blocksize
            riser = render_riser((int(active.size) + 2) * self.blocksize)
            if beat > 0.0:
                # Gated to the beat, in pulses that quicken as it builds;
                # ``offset`` lands them on the deck's beats. Control thread.
                riser = riser * riser_gate(riser.shape[0], beat, offset)[:, None].astype(DTYPE)
                riser /= float(np.max(np.abs(riser))) or 1.0
        return needs_echo, riser, needs_reverb

    def arm_transition_params(
        self, params, total_frames: int, bpm: float
    ) -> str:
        """Build the envelope for a designed transition. **Control thread.**

        The named presets deliberately do NOT come through here: they keep
        their own builders, so a preset is bit-identical to what it has always
        produced and the Phase 1 criteria still measure the same shape. This
        path is for points in the parameter space that no preset names.
        """
        env = tr.build_envelope_from_params(
            params, int(total_frames), self.blocksize, bpm, SAMPLE_RATE
        )
        delay = max(1, min(self._echo_len - 1,
                           tr.echo_delay_frames(bpm, SAMPLE_RATE)))
        self._armed_plan = ((env, params.name, self.blocksize, delay) + self._effects_for(env, bpm)
                            + (tr.ECHO_FEEDBACK, tr.echo_ring_repeats(tr.ECHO_FEEDBACK),
                               tr.ECHO_RETURN))
        return params.name

    @property
    def transition_style(self) -> str:
        """Style of the running transition, for the UI and the logs."""
        return self._trans_style

    # --- the master limiter (AUDIO THREAD) -----------------------------------

    def _limiter_target(self, peak: float) -> float:
        """Gain that maps ``peak`` onto the soft-knee curve. Pure float maths.

        Below the knee the limiter is transparent. Above it the output
        approaches the ceiling asymptotically, so however hot the input gets
        the output never reaches full scale and the curve has no corner in it
        for the ear to catch.
        """
        knee = MASTER_KNEE
        span = MASTER_CEILING - knee
        if peak <= knee or span <= 0.0:
            return 1.0
        over = (peak - knee) / span
        allowed = knee + span * (1.0 - math.exp(-over))
        return allowed / peak

    def _limit(self, mix: np.ndarray, frames: int) -> None:
        """Soft-knee limiter, last stage before the output. AUDIO THREAD.

        Works in short sub-blocks with an instantaneous attack: the gain for a
        sub-block is computed from that sub-block's own peak, so the ceiling is
        arithmetic rather than aspiration -- there is no window in which a
        transient can get out before the gain catches up. Release is a one-pole
        glide back toward unity.

        Every buffer is preallocated and every operation writes into an
        existing one. Slices are views, not copies.
        """
        step = MASTER_SUBBLOCK
        gain = self._limiter_gain
        peak_in = 0.0
        peak_out = 0.0
        min_gain = gain

        i = 0
        while i < frames:
            n = step if i + step <= frames else frames - i
            sub = mix[i:i + n]
            scratch = self._abs_buf[:n]
            np.abs(sub, out=scratch)
            peak = float(scratch.max())
            if not math.isfinite(peak):
                # A single NaN or Inf anywhere upstream -- a corrupt file, a
                # stretch that went wrong, an FX divide -- otherwise latches
                # this limiter's gain to NaN, and from then on every block is
                # multiplied by NaN and the set is over. Measured: 20 bad
                # samples in one track poisoned 51,442 output samples and the
                # gain never recovered.
                #
                # So non-finite audio is scrubbed to silence here, at the last
                # stage before the output, whatever produced it. The cost is a
                # branch per sub-block in the normal case, because this runs
                # only when the peak is already not a number.
                np.nan_to_num(sub, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.abs(sub, out=scratch)
                peak = float(scratch.max())
                self.nonfinite_blocks += 1
            if peak > peak_in:
                peak_in = peak

            target = self._limiter_target(peak)
            if target < gain:
                gain = target          # attack: immediate, so nothing escapes
            else:
                gain += (target - gain) * self._limiter_release
            if gain < min_gain:
                min_gain = gain

            if gain < 1.0:
                np.multiply(sub, gain, out=sub)
            out = peak * gain
            if out > peak_out:
                peak_out = out
            i += n

        self._limiter_gain = gain
        self.limiter_gain = gain
        self.limiter_min_gain = min_gain
        if min_gain < self._log_reduction_gain:
            self.limiter_heavy_blocks += 1
            if min_gain < self.limiter_deepest_gain:
                self.limiter_deepest_gain = min_gain
        self.master_peak_in = peak_in
        self.master_peak = peak_out

        # Backstop. By construction it cannot fire; counted rather than
        # trusted, because "cannot" and "does not" are different claims.
        if peak_out > MASTER_CEILING + 1e-4:
            self.limiter_clips += 1
            np.clip(mix, -MASTER_CEILING, MASTER_CEILING, out=mix)

    # --- the echo send (AUDIO THREAD) ----------------------------------------

    def _feed_send(self, src: Deck | None, send: float, fed: float,
                   out: np.ndarray, frames: int) -> float:
        """An effect's input: the deck at the send level, ramped across the
        block from the level it was fed last. AUDIO THREAD.

        A cancelled blend drops the send from wherever it was to nothing and
        has no outgoing deck any more. Cut there, the input's step went into
        the delay line and clicked again on every repeat (D44), so the deck it
        was fed from closes it. Returns the level reached.
        """
        if src is not None:
            self._fx_src = src
        else:
            src, send = self._fx_src, 0.0
        if src is None or not src.playing or (send <= 0.0 and fed <= 0.0):
            out.fill(0.0)
            return 0.0
        if send == fed:
            np.multiply(src._pre_gain[:frames], send, out=out)
            return send
        ramp = self._mg_ramp[:frames]  # the master's own use of it comes later
        np.multiply(self._rs_steps[:frames], (send - fed) / frames, out=ramp)
        np.add(ramp, fed, out=ramp)
        np.multiply(src._pre_gain[:frames], ramp, out=out)
        return send

    def _apply_echo(self, src: Deck | None, frames: int, mix: np.ndarray) -> None:
        """Add deck A's beat-synced echo tail to the mix. AUDIO THREAD.

        The send decides what goes in; the repeats come back out at the fixed
        ECHO_RETURN level. That split is what lets a tail ring out: once the
        send closes -- or the transition hands over and there is no deck A to
        feed it -- nothing new goes in, and what is already in the delay line
        keeps sounding, each repeat ``_echo_feedback`` quieter than the last.

        Every buffer here is preallocated. The ring is written and read with
        two slice copies each, so a wrap costs no more than a straight run.
        """
        n = self._echo_len
        d = self._echo_delay

        delayed = self._echo_read_buf[:frames]
        r = (self._echo_write - d) % n
        first = min(frames, n - r)
        delayed[:first] = self._echo_ring[r:r + first]
        if first < frames:
            delayed[first:] = self._echo_ring[:frames - first]

        work = self._echo_work[:frames]

        # The tail into the mix, at the return level -- not the send level.
        np.multiply(delayed, self._echo_return, out=work)
        np.add(mix, work, out=mix)
        if self._rv_send > 0.0:
            # And into the reverb, which takes the echo as part of its input.
            self._echo_tail[:frames] = work
            self._echo_tail_live = True

        # What goes back in: this block's source at the send level, plus the
        # decayed tail. Feedback below unity is what makes the repeats die.
        # Fed from after the deck's EQ and filter, before its fader. It used to
        # take the raw block, so `filter_echo` echoed back the full-range track
        # its filter was removing: measured 1.091 into the limiter, with deck A
        # at gain 0.05 and deck B at full.
        self._echo_fed = self._feed_send(src, self._echo_send, self._echo_fed, work, frames)
        np.multiply(delayed, self._echo_feedback, out=delayed)
        np.add(work, delayed, out=work)

        w = self._echo_write
        first = min(frames, n - w)
        self._echo_ring[w:w + first] = work[:first]
        if first < frames:
            self._echo_ring[:frames - first] = work[first:]
        self._echo_write = (w + frames) % n

    def _apply_reverb(self, frames: int, mix: np.ndarray) -> None:
        """The reverb: read every line, mix, write back. AUDIO THREAD.

        Block-wise, which is only correct because every delay is at least a
        block long: nothing read here was written in this block. Every buffer
        is preallocated; slices are views, and each ring is written and read
        with at most two slice copies.
        """
        delays = self._rv_delays
        if frames > delays[0]:
            return  # a block longer than the shortest line: cannot run block-wise
        n = self._rv_len
        w = self._rv_write
        ring = self._rv_ring
        total = self._rv_sum[:frames]
        total.fill(0.0)
        prev = self._rv_prev[:frames]
        for k in range(len(delays)):
            buf = self._rv_read[k, :frames]
            r = (w - delays[k]) % n
            first = min(frames, n - r)
            buf[:first] = ring[k, r:r + first]
            if first < frames:
                buf[first:] = ring[k, :frames - first]
            # Damping: average with the sample before, a gentle high cut that
            # compounds on every pass, which is what makes a tail darken.
            r1 = (r - 1) % n
            first = min(frames, n - r1)
            prev[:first] = ring[k, r1:r1 + first]
            if first < frames:
                prev[first:] = ring[k, :frames - first]
            np.add(buf, prev, out=buf)
            np.multiply(buf, 0.5, out=buf)
            np.add(total, buf, out=total)

        # Output: the lines with alternating signs, into the mix.
        out = self._rv_work[:frames]
        out.fill(0.0)
        for k in range(len(delays)):
            if k % 2:
                np.subtract(out, self._rv_read[k, :frames], out=out)
            else:
                np.add(out, self._rv_read[k, :frames], out=out)
        np.multiply(out, self._rv_wet, out=out)
        np.add(mix, out, out=mix)

        # Input: deck A pre-fader at the send level, plus the echo's tail.
        x = self._rv_in[:frames]
        src = self._trans_from
        self._rv_fed = self._feed_send(src, self._rv_send, self._rv_fed, x, frames)
        if self._rv_send > 0.0 and src is not None and self._echo_tail_live:
            np.add(x, self._echo_tail[:frames], out=x)
        self._echo_tail_live = False

        # Householder feedback: each line gets itself minus the mean of all,
        # scaled below unity so the tail decays.
        np.multiply(total, self._rv_mix, out=total)
        work = self._rv_work[:frames]
        for k in range(len(delays)):
            np.subtract(self._rv_read[k, :frames], total, out=work)
            np.multiply(work, self._rv_feedback, out=work)
            np.add(work, x, out=work)
            first = min(frames, n - w)
            ring[k, w:w + first] = work[:first]
            if first < frames:
                ring[k, :frames - first] = work[first:]
        self._rv_write = (w + frames) % n

    def _apply_riser(self, frames: int, mix: np.ndarray) -> None:
        """Play the prerendered riser into the mix, gain ramped. AUDIO THREAD."""
        buf = self._riser
        if buf is None:
            self._riser_prev = 0.0
            return
        pos = self._riser_pos
        m = min(frames, buf.shape[0] - pos)
        gain, prev = self._riser_gain, self._riser_prev
        if buf.shape[0] - pos < 2 * frames:
            # The last whole block of it. A blend released late starts that far
            # into the buffer and outlasts it: fade here, or it stops on
            # whatever sample it had reached (play now, D44).
            gain = 0.0
        self._riser_prev = gain
        if m <= 0:
            return
        ramp = self._rs_ramp[:m]
        np.multiply(self._rs_steps[:m], (gain - prev) / m, out=ramp)
        np.add(ramp, prev, out=ramp)
        work = self._rs_work[:m]
        np.multiply(buf[pos:pos + m], ramp, out=work)
        np.add(mix[:m], work, out=mix[:m])
        self._riser_pos = pos + m

    def _drain(self) -> None:
        """Pull every pending command. Bounded so a flood cannot stall a block."""
        q = self.queue
        for _ in range(32):
            if q.empty():
                return
            try:
                self._apply(q.get_nowait())
            except queue.Empty:
                return

    def _cancel_transition(self, fade_frames: int) -> None:
        """Begin backing out of the blend in flight. AUDIO THREAD.

        Captures five levels and hands the rest to :meth:`_advance_cancel`.
        The outgoing deck's filter, loop and rate go back to how the blend
        found them at once -- the filter knob and gains are block-smoothed, so
        none of that steps -- and the incoming deck fades out and stops.
        """
        src, dst = self._trans_from, self._trans_to
        if not self._trans_active or src is None:
            return
        src.set_filter(0.0, self._knob_resonance)
        src.clear_loop()
        if self._trans_rate_mult != 1.0:
            src.set_rate(self._trans_src_rate)
        self._trans_rate_mult = 1.0
        self._cx_from = (
            src.gain.target, src.eq_low.target, src.eq_mid.target,
            src.eq_high.target, dst.gain.target if dst is not None else 0.0,
        )
        self._cx_src = src
        self._cx_dst = dst if dst is not src else None
        if self._cx_dst is not None:
            self._cx_dst.set_filter(0.0, self._knob_resonance)
            self._cx_dst.clear_loop()
        self._cx_total = max(1, int(fade_frames))
        self._cx_left = self._cx_total
        self._end_transition()

    def _advance_cancel(self, frames: int) -> None:
        """Step a cancel fade. Pure float math, like the transition itself."""
        src, dst = self._cx_src, self._cx_dst
        if self._cx_left > 0:
            self._cx_left -= frames
            t = 1.0 - max(0, self._cx_left) / self._cx_total
            g, lo, mid, hi, dg = self._cx_from
            if src is not None:
                src.gain.set(g + (1.0 - g) * t)
                src.eq_low.set(lo + (1.0 - lo) * t)
                src.eq_mid.set(mid + (1.0 - mid) * t)
                src.eq_high.set(hi + (1.0 - hi) * t)
            if dst is not None:
                dst.gain.set(dg * (1.0 - t))
                if self._cx_left <= 0:
                    dst.set_eq(low=1.0, mid=1.0, high=1.0)
            return
        # The fade has finished and the last ramp to zero has been played:
        # only now may the incoming deck stop, or its tail would be cut.
        if dst is not None:
            if dst.gain.moving:
                return
            dst.playing = False
        self._cx_src = self._cx_dst = None

    def _abort_transition(self) -> None:
        """Stop a transition part-way and leave both decks usable. AUDIO THREAD.

        Whatever the reason, an aborted crossfade must not strand a deck
        half-faded with its bass swapped out. Every deck still playing goes
        back to unity and a neutral EQ; the one that stopped gets its EQ
        neutralised too, so the next track to land on it does not inherit a
        filtered channel.
        """
        for deck in (self._trans_from, self._trans_to):
            if deck is None:
                continue
            if deck.playing:
                deck.set_gain(1.0)
            deck.set_eq(low=1.0, mid=1.0, high=1.0)
            deck.set_filter(0.0, self._knob_resonance)
            # A style may have left the deck looping or running backwards.
            deck.clear_loop()
            if deck is self._trans_from and self._trans_rate_mult != 1.0:
                # Back to the beatmatch it had, not to 1.0.
                deck.set_rate(self._trans_src_rate)
            elif deck.rate <= 0.0:
                deck.set_rate(1.0)
        self._trans_rate_mult = 1.0
        self._end_transition()

    def _advance_transition(self, frames: int) -> None:
        """Step the crossfade automation. Pure float math."""
        src = self._trans_from
        dst = self._trans_to
        if src is None or dst is None:
            self._end_transition()
            return

        # Gated on deck STATE, not on a flag and a block count alone.
        #
        # `_trans_active` says a transition was started; it says nothing about
        # whether both decks are still running. A crossfade that keeps
        # advancing across a paused deck writes an envelope for a deck that is
        # not playing, and strands the one that is at whatever gain and EQ the
        # curve had reached. The state of the decks is the real precondition,
        # so it is the thing tested.
        if not (src.playing and dst.playing):
            self._abort_transition()
            return

        self._trans_frames += frames
        env = self._trans_env
        if env is None:
            # No plan was armed: the original per-block shape, unchanged.
            g = tr.gains_at(self._trans_frames * self._trans_bars_per_frame)
            src.gain.set(g.from_gain)
            src.eq_low.set(g.from_low)
            dst.gain.set(g.to_gain)
            dst.eq_low.set(g.to_low)
            self._echo_send = 0.0
        else:
            # One clamped row lookup and eight assignments. No curve maths, no
            # branch on style: the style is already baked into the array.
            i = int(self._trans_frames) // self._trans_block
            if i >= env.shape[0]:
                i = env.shape[0] - 1
            row = env[i]
            src.gain.set(float(row[tr.FROM_GAIN]))
            src.eq_low.set(float(row[tr.FROM_LOW]))
            src.eq_mid.set(float(row[tr.FROM_MID]))
            src.eq_high.set(float(row[tr.FROM_HIGH]))
            dst.gain.set(float(row[tr.TO_GAIN]))
            dst.eq_low.set(float(row[tr.TO_LOW]))
            dst.eq_mid.set(float(row[tr.TO_MID]))
            dst.eq_high.set(float(row[tr.TO_HIGH]))
            self._echo_send = float(row[tr.ECHO_SEND])
            # Filter knobs, as positions: the decks' tables hold the maths.
            src.filter_pos.set(float(row[tr.FROM_FILTER]))
            dst.filter_pos.set(float(row[tr.TO_FILTER]))
            res = float(row[tr.FILTER_RES])
            src.filter_res = res
            dst.filter_res = res
            self._rv_send = float(row[tr.REVERB_SEND])
            self._riser_gain = float(row[tr.RISER_GAIN])

            # Deck control, still just table lookups. The loop region was
            # resolved to frames on the control thread; here it is one
            # comparison per block, and one addition when it changes.
            length = float(row[tr.LOOP_LEN])
            if length != self._trans_loop_len:
                self._trans_loop_len = length
                if length > 0.0:
                    src.set_loop(
                        self._trans_src_origin + float(row[tr.LOOP_START]), length
                    )
                else:
                    src.clear_loop()
            # RATE_A is a multiplier on the rate the deck was beatmatched at.
            # It was once assigned as an absolute rate, which reset every
            # outgoing deck to 1.0 mid-blend -- a 2.9% error the supervisor then
            # hard-resynced every bar. Applied only when it changes, so a steady
            # 1.0 leaves drift correction alone.
            mult = float(row[tr.RATE_A])
            if mult != self._trans_rate_mult:
                self._trans_rate_mult = mult
                src.set_rate(self._trans_src_rate * mult)

        if self._trans_frames >= self._trans_total:
            src.playing = False
            src.gain.set(0.0)
            dst.gain.set(1.0)
            dst.eq_low.set(1.0)
            # Hand back a neutral EQ on both decks. A filter sweep leaves the
            # outgoing deck high-passed, and the next track to land on it must
            # not inherit that.
            dst.eq_mid.set(1.0)
            dst.eq_high.set(1.0)
            src.eq_low.set(1.0)
            src.eq_mid.set(1.0)
            src.eq_high.set(1.0)
            # And open filters. The outgoing deck has stopped, so its knob
            # jumps rather than ramping into the next track's first block.
            src.filter_pos.jump(0.0)
            dst.filter_pos.set(0.0)
            src.filter_res = self._knob_resonance
            dst.filter_res = self._knob_resonance
            self._echo_send = 0.0
            # The incoming deck is now the mix, so it takes over the beat clock.
            if dst.track is not None:
                self._set_master(dst.name, dst.track.analysis.bpm * dst.rate)
            self._end_transition()

    # --- the callback (AUDIO THREAD) -----------------------------------------

    def callback(
        self, outdata: np.ndarray, frames: int, time_info: Any, status: Any
    ) -> None:
        try:
            if status:
                # `status` is truthy on underflow/overflow. Counting is the only
                # reporting allowed here; the monitor thread does the logging.
                self.underruns += 1

            # A single reference read. Once the watchdog has decided this engine
            # is dead, the room hears the fallback from the very next block --
            # no stream teardown, no gap.
            fallback = self.fallback
            if fallback is not None:
                fallback.fill(outdata, frames)
                # The engine runs on underneath, unheard, so the hand-back
                # finds the decks, the clock and any blend where they would
                # have been. It once froze them: the room heard the 5 s the
                # fallback had played over again (2026-11-26). Broken, it
                # counts an underrun a block, which keeps the fallback.
                try:
                    self._render(self._shadow[:frames], frames, heard=False)
                except Exception as exc:
                    # Counted as called all the same: the fallback was heard.
                    self.render_error = exc
                    self.underruns += 1
                    self.last_callback_at = time.monotonic()
                    self.callbacks += 1
                    return
                # The tap carries what the room hears, and it must stay frame
                # for frame with frames_played: the room loop places it on the
                # set's timeline by counting. Skipped, every takeover left it
                # 5 s behind for the rest of the night, and the loop "corrected"
                # breakdowns and drops it was comparing against the wrong bar.
                tap = self.output_tap
                if tap is not None:
                    tap.write(outdata[:, 0:CHANNELS], frames)
                return
            self._render(outdata, frames)
        except Exception as exc:
            # An exception escaping the callback tears down the stream. Silence
            # is survivable; a dead stream is not. The monitor thread notices
            # via the underrun/callback counters, and the watchdog promotes the
            # fallback if this keeps happening.
            outdata.fill(0.0)
            self.render_error = exc
            self.underruns += 1

    def _render(self, outdata: np.ndarray, frames: int, heard: bool = True) -> None:
        """One block of the mix into ``outdata``, and the clock advanced.
        AUDIO THREAD. Unheard (under the fallback), it feeds no cue output,
        recorder or tap: what they carry is what the room hears."""
        self._drain()

        if self._trans_active:
            self._advance_transition(frames)
        elif self._cx_src is not None:
            self._advance_cancel(frames)

        a = self.deck_a.read(frames)
        b = self.deck_b.read(frames)

        mix = self._mix[:frames]
        np.add(a, b, out=mix)

        # Only `echo_out` ever sets a send, so every other style pays one
        # float comparison for this.
        # The echo runs while its send is open and until its repeats have
        # died away after that, including past the hand-over.
        if (self._echo_send > 0.0 and self._trans_from is not None) or (
            self._echo_ring_left > 0
        ):
            self._apply_echo(self._trans_from, frames, mix)
            if self._echo_send > 0.0:
                self._echo_ring_left = self._echo_ring_repeats * self._echo_delay
            else:
                self._echo_ring_left -= frames

        # The reverb runs while its send is open and for its tail after;
        # the riser while its gain, or its last ramp down, is non-zero.
        # Every other block pays two float comparisons.
        if self._rv_send > 0.0 or self._rv_tail > 0:
            self._apply_reverb(frames, mix)
            if self._rv_send > 0.0:
                self._rv_tail = self._rv_tail_frames
            else:
                self._rv_tail -= frames
        if self._riser_gain > 0.0 or self._riser_prev > 0.0:
            self._apply_riser(frames, mix)

        gain, prev = self._master_gain * self._master_level, self._master_prev
        if gain != prev:
            ramp = self._mg_ramp[:frames]
            np.multiply(self._rs_steps[:frames], (gain - prev) / frames, out=ramp)
            np.add(ramp, prev, out=ramp)
            np.multiply(mix, ramp, out=mix)
            self._master_prev = gain
        elif gain != 1.0:
            np.multiply(mix, gain, out=mix)

        # Last stage before the output, and before the cue tap and the
        # recorder, so all three carry the same audio the room hears.
        self._limit(mix, frames)
        if outdata.shape[1] == CHANNELS:
            outdata[:] = mix
        else:
            # A wider stream: master on 1/2, cue on its own pair. Anything
            # we do not drive has to be zeroed or the card repeats the last
            # block into it.
            outdata.fill(0.0)
            outdata[:, 0:CHANNELS] = mix

        if heard:
            self._tap_cue(frames, outdata)
            if self.recorder is not None:
                self.recorder.capture(mix, frames)
            tap = self.output_tap
            if tap is not None:
                tap.write(mix, frames)

        self.frames_played += frames
        self.master_beat += frames * self._beats_per_frame
        self._clock = (
            self.frames_played,
            self.master_beat,
            self.deck_a.position,
            self.deck_b.position,
        )
        self.callbacks += 1
        now = time.monotonic()
        self.last_callback_at = now
        # One telemetry row per block, last of all, so it describes the
        # audio that has just gone out rather than the block being built.
        self.features.publish(
            # perf_counter, not `now`: on Windows monotonic ticks every
            # ~15.6 ms, which cannot resolve a bus that answers in
            # microseconds -- nor order two snapshots inside one tick.
            time.perf_counter(),
            self.frames_played,
            self.master_beat,
            self._beats_per_frame,
            self._trans_active,
            self.master_peak_in,
            self.master_peak,
            self.limiter_gain,
            self.deck_a,
            self.deck_b,
        )

    def _tap_cue(self, frames: int, outdata: np.ndarray) -> None:
        """Send the cued deck's pre-fader signal to the cue output. AUDIO THREAD.

        Takes ``Deck._raw``, the interpolated source block the deck has just
        rendered. That is deliberate and it is why cue costs nothing: the deck
        is not read a second time, so its position is not advanced twice, and
        no buffer is allocated. It is the signal *before* the crossfader, which
        is the whole point -- you need to hear the incoming track while its
        fader is still down.

        ``deck.py`` is outside this phase's scope, so this reaches into that
        buffer rather than adding an accessor for it. It is valid until that
        deck's next ``read``, which is the next block.
        """
        name = self.cue_deck
        if name is None:
            return
        deck = self._decks.get(name)
        if deck is None:
            return
        raw = deck._raw[:frames]
        if self.cue_channels is not None:
            lo = self.cue_channels[0] - 1
            outdata[:, lo : lo + CHANNELS] = raw
        elif self._cue_ring is not None:
            self._cue_ring.write(raw, frames)

    def _cue_callback(
        self, outdata: np.ndarray, frames: int, time_info: Any, status: Any
    ) -> None:
        """The second device's callback. AUDIO THREAD (a different one).

        Drains whatever the master callback has produced. The two streams have
        independent clocks, so this deliberately does not try to stay in step:
        it plays what is there and fills the rest with silence. Pre-listen is
        allowed to be a block late; it is not allowed to block the master.
        """
        try:
            out = self._cue_out[:frames]
            ring = self._cue_ring
            took = 0 if ring is None else ring.read_into(out, frames)
            if took < frames:
                out[took:].fill(0.0)
                self.cue_underruns += 1
            outdata[:] = out
        except Exception:
            outdata.fill(0.0)
            self.cue_underruns += 1
