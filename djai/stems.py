"""Stem separation, offline, and the mixes the decks play.

THREADING CONTEXT: the ``stems`` subcommand separates (slow, GPU, blocking) and
:func:`load_mix` builds a mix on a **control thread** -- the cue, never the
audio thread and never the audio callback. Separation during playback is
forbidden: it is minutes of work per set and it would be holding the GIL while
a room waits.

What is stored, and why it is stored that way
---------------------------------------------
Four stems per track -- drums, bass, other, vocals -- under
``<cache>/stems/<track_id>/``, keyed by the same content hash the analysis
cache uses, so renaming or moving a file still hits it. FLAC 16-bit, ~20 MB a
minute for all four: the 105-track crate measured 6.5 GB and 20.3 minutes of
GPU, against 29 GB had it been float32 WAV.

One gain for the whole track is applied before writing and undone on load.
Separation routinely puts more energy in a stem than the limited mix has --
measured peaks of 1.36, 1.79 and 1.68 on three tracks -- so 16-bit without
headroom clipped tens of thousands of samples. Five dB off a 96 dB range still
leaves ~91 dB of signal to noise, which no room hears.

The stems do NOT sum back to the original exactly: measured -18.8 to -26.5 dB
of residual. That is the model, not the storage, and it is why a mix built here
is used for a transition's few bars rather than as the track's normal audio.

Model: torchaudio's HDEMUCS_HIGH_MUSDB_PLUS (83.6 M parameters, 319 MB), which
needs no dependency beyond the PyTorch that Phase 1's beat tracker already
installs. Measured 11 s per track across the crate on an RTX 3060 (3.3-5.3 s
with nothing else running) at 755 MiB of VRAM.
Its weights were trained on MUSDB-HQ, whose audio is non-commercial: fine for
a personal crate, a licensing question if this is ever distributed.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from djai.deck import CHANNELS, SAMPLE_RATE, LoadedTrack

log = logging.getLogger(__name__)

#: The bundle this cache was built with. A different model invalidates an entry.
MODEL_NAME = "HDEMUCS_HIGH_MUSDB_PLUS"

#: Stem names, in the order the model returns them.
STEM_NAMES: tuple[str, ...] = ("drums", "bass", "other", "vocals")

#: Seconds of audio per forward pass, and the crossfaded overlap between them.
#: Ten-second segments kept peak VRAM at 755 MiB, so the model fits beside an
#: 8B language model on a 12 GB card -- though the precompute run stops Ollama
#: anyway, being offline work.
SEGMENT_S: float = 10.0
OVERLAP_S: float = 0.1

#: Below this stored gain -- more than about 12 dB of headroom -- a track is
#: written 24-bit. Measured: 1 track in 105 needs it, at 1.5x the size.
DEEP_HEADROOM_GAIN: float = 0.25

#: Named mixes, as the stems they sum. These are what a deck actually plays
#: during a stem move: one array, built here, swapped in at a bar line.
MIXES: dict[str, tuple[str, ...]] = {
    "full": STEM_NAMES,
    "instrumental": ("drums", "bass", "other"),
    "acapella": ("vocals",),
    "no_bass": ("drums", "other", "vocals"),
    "no_drums": ("bass", "other", "vocals"),
    "drums_only": ("drums",),
    #: What is left of a track once the next one carries both the low end and
    #: the groove: the end of a progressive strip-down, full -> no_bass -> this.
    "vocals_and_other": ("other", "vocals"),
}

_model = None
_model_lock = threading.Lock()


def available() -> bool:
    """Is separation possible here? Imports nothing."""
    return (
        importlib.util.find_spec("torchaudio") is not None
        and importlib.util.find_spec("torch") is not None
    )


def stems_dir(track_id: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / "stems" / track_id


def manifest_path(track_id: str, cache_dir: Path) -> Path:
    return stems_dir(track_id, cache_dir) / "stems.json"


def cached(track_id: str, cache_dir: Path) -> dict | None:
    """The manifest for a track's stems, or None if they are missing or stale."""
    path = manifest_path(track_id, cache_dir)
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if manifest.get("model") != MODEL_NAME:
        return None
    folder = stems_dir(track_id, cache_dir)
    if any(not (folder / f"{name}.flac").is_file() for name in STEM_NAMES):
        return None
    return manifest


def _load_model():
    """The separation model, loaded once per process. Imports torch."""
    global _model
    import torch
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS as bundle

    with _model_lock:
        if _model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = bundle.get_model().to(device).eval()
            _model = (model, device, list(model.sources))
    return _model


def separate(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Split ``(frames, channels)`` audio into named stems. SLOW, blocking.

    Segmented so peak memory does not scale with the track, with the segment
    edges crossfaded: a hard join leaves a click at every seam.

    Two experiments, both off by default (to-do 6.1, the "watery" stems of ear
    check #2/#3/#5/#9): ``config.STEMS_OVERLAP`` crossfades that fraction of
    each segment with the next -- every seam then blends two estimates over a
    stretch instead of a tenth of a second -- and ``config.STEMS_SHIFTS``
    averages that many passes, each with the input shifted by a different
    random offset of up to half a second, the "shift trick" from the Demucs
    paper (Defossez et al., 2019): the model's errors move with the shift and
    partly cancel in the average. Each costs time, not quality of the cache.
    """
    import torch

    from djai import config

    model, device, sources = _load_model()
    mix = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
    # The model was trained on standardised input; it is undone below.
    mean, std = float(mix.mean()), float(mix.std()) or 1.0
    mix = (mix - mean) / std

    seg = int(SEGMENT_S * sample_rate)
    overlap = (int(config.STEMS_OVERLAP * seg) if config.STEMS_OVERLAP > 0
               else int(OVERLAP_S * sample_rate))
    shifts = max(0, int(config.STEMS_SHIFTS))
    if shifts == 0:
        out = _separate_pass(model, device, len(sources), mix, seg, overlap)
    else:
        rng = np.random.default_rng(20261025)
        max_shift = int(0.5 * sample_rate)
        out = torch.zeros(len(sources), *mix.shape)
        for _ in range(shifts):
            offset = int(rng.integers(0, max_shift))
            padded = torch.nn.functional.pad(mix, (offset, 0))
            got = _separate_pass(model, device, len(sources), padded, seg, overlap)
            out += got[..., offset:offset + mix.shape[-1]]
        out /= shifts
    out = out * std + mean
    return {name: out[i].numpy().T.copy() for i, name in enumerate(sources)}


def _separate_pass(model, device, n_sources: int, mix, seg: int, overlap: int):
    """One segmented, crossfaded pass over standardised ``mix``."""
    import torch

    out = torch.zeros(n_sources, *mix.shape)
    weight = torch.zeros(mix.shape[-1])
    ramp = torch.linspace(0.0, 1.0, overlap) if overlap else None
    start = 0
    while start < mix.shape[-1]:
        end = min(start + seg, mix.shape[-1])
        with torch.no_grad():
            got = model(mix[:, start:end].to(device)[None])[0].cpu()
        win = torch.ones(end - start)
        if ramp is not None and start > 0:
            win[:overlap] = ramp
        if ramp is not None and end < mix.shape[-1]:
            win[-overlap:] = ramp.flip(0)
        out[:, :, start:end] += got * win
        weight[start:end] += win
        if end == mix.shape[-1]:
            break
        start = end - overlap
    return out / weight.clamp(min=1e-8)


def precompute(analysis, cache_dir: Path, force: bool = False) -> dict:
    """Separate one track into the cache and return its manifest. SLOW.

    Skips a track whose stems are already there for this model unless forced.
    """
    cache_dir = Path(cache_dir)
    if not force:
        existing = cached(analysis.track_id, cache_dir)
        if existing is not None:
            return existing

    audio, sample_rate = sf.read(analysis.path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, CHANNELS, axis=1)
    audio = audio[:, :CHANNELS]
    parts = separate(audio, sample_rate)

    # One shared gain, so the stems still sum to the mix after the round trip.
    # A stem can be much louder than the limited master it came from -- other
    # stems cancel against it -- and it is not a stray sample: one track's drums
    # spend 14.5 s above 1.0, peaking at 5.0, another peaks at 14.2. So the gain
    # follows the true peak, and a track that needs more than 12 dB of it is
    # written 24-bit rather than spending that much of a 16-bit floor.
    loudest = max(float(np.max(np.abs(part))) for part in parts.values())
    gain = 1.0 / loudest if loudest > 1.0 else 1.0
    subtype = "PCM_24" if gain < DEEP_HEADROOM_GAIN else "PCM_16"
    folder = stems_dir(analysis.track_id, cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": MODEL_NAME,
        "track_id": analysis.track_id,
        "title": analysis.title,
        "sample_rate": sample_rate,
        "duration_s": round(audio.shape[0] / sample_rate, 2),
        "gain": round(gain, 6),
        "subtype": subtype,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stems": {},
    }
    for name in STEM_NAMES:
        part = parts[name]
        path = folder / f"{name}.flac"
        sf.write(str(path), part * gain, sample_rate, subtype=subtype)
        manifest["stems"][name] = {
            "peak": round(float(np.max(np.abs(part))), 4),
            "rms": round(float(np.sqrt(np.mean(np.square(part, dtype=np.float64)))), 6),
            "bytes": path.stat().st_size,
        }
    manifest_path(analysis.track_id, cache_dir).write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    return manifest


def load_mix(
    track: LoadedTrack, cache_dir: Path, mix: str,
    fade: tuple[float, float] | None = None,
) -> LoadedTrack | None:
    """A named mix of a cued track's stems, ready to swap under the playhead.

    CONTROL THREAD: decodes FLAC; subtracts the removed stems from the original,
    or sums the kept ones (acapella, mixed models). None when the stems are missing, or
    when the mix would be silent. The result carries the SAME analysis object,
    which is what lets :meth:`djai.deck.Deck.swap_audio` accept it -- the grid,
    the cues and the mix points are the track's, whatever is playing.

    ``fade`` -- ``(start_frame, length_frames)`` in original frames -- makes a
    buffer that IS the original up to ``start_frame`` and moves to the mix over
    ``length_frames``: a voice faded out rather than cut (Phase 7a step 4e).
    """
    names = MIXES.get(mix)
    if names is None:
        raise ValueError(f"unknown stem mix {mix!r}; one of {sorted(MIXES)}")
    # Built against the unstretched track: a key-locked deck holds a stretched
    # copy or a ramp, whose length and peak are not the original's. The mix is
    # rendered to the deck's tempo afterwards (Phase 7a step 1), never trimmed
    # to a stretched length -- that cut the tail off every such mix.
    track = track.source if track.source is not None else track
    analysis = track.analysis
    manifest = cached(analysis.track_id, Path(cache_dir))
    if manifest is None:
        return None
    folder = stems_dir(analysis.track_id, Path(cache_dir))
    # Stems are stored at the file's level times the manifest's headroom gain;
    # the deck plays the file loudness-normalised (track_gain_db, applied by
    # load_track). This brings a stem to exactly the level of the audio it
    # came out of on the deck: summed mixes used to skip the normalisation.
    gain = float(manifest.get("gain", 1.0)) or 1.0
    level = 10.0 ** (float(getattr(analysis, "track_gain_db", 0.0) or 0.0) / 20.0) / gain

    def stem(name: str) -> np.ndarray:
        data, _sr = sf.read(str(folder / f"{name}.flac"), dtype="float32", always_2d=True)
        return data * np.float32(level)

    removed = [name for name in STEM_NAMES if name not in names]
    if removed and mix != "acapella" and _one_model(manifest, removed):
        # original - removed stems (Phase 7a D6). A sum of the kept stems loses
        # the -18.8 to -26.5 dB residual no stem carries -- transients, reverb
        # tails, air -- which is the "thinner, duller" symptom. Subtracting
        # keeps it, and mix + removed stems gives the original back.
        # Only within one separator model: two models can each hold the same
        # backing vocal, and subtracting both leaves it phase-inverted.
        body = track.audio[:-2] if track.audio.shape[0] > 2 else track.audio
        total = np.array(body, dtype=np.float32, copy=True)
        for name in removed:
            data = stem(name)
            n = min(total.shape[0], data.shape[0])
            total[:n] -= data[:n]
    else:
        # Acapella is the vocals stem alone, and a mix across two models is
        # summed as before.
        total = None
        for name in names:
            data = stem(name)
            if total is None:
                total = data
            else:
                n = min(total.shape[0], data.shape[0])
                total = total[:n] + data[:n]
    if total is None:
        return None
    if fade is not None:
        total = _faded(track.audio, total, fade)
    audio = np.ascontiguousarray(total, dtype=np.float32)
    # A mix of stems can be louder than the master it came from, which would
    # hand the limiter a level the track never had and make the swap jump. It
    # may be quieter -- an acapella is -- but never louder.
    mix_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    original_peak = float(np.max(np.abs(track.audio))) if track.audio.size else 0.0
    if mix_peak > original_peak > 0.0:
        audio *= original_peak / mix_peak
    # The deck reads two guard frames past the end when interpolating, and the
    # original was padded the same way by load_track.
    want = track.audio.shape[0]
    if audio.shape[0] < want:
        audio = np.pad(audio, ((0, want - audio.shape[0]), (0, 0)))
    else:
        audio = audio[:want]
    return LoadedTrack(analysis=analysis, audio=audio)

def vocal_levels(track_id: str, cache_dir: Path, bounds: list[float]) -> list[float] | None:
    """Vocals-stem level in dB for each span between consecutive ``bounds``
    (original frames). Reads only that window of the file. None without stems."""
    manifest = cached(track_id, Path(cache_dir))
    if manifest is None or len(bounds) < 2:
        return None
    lo, hi = max(0, int(bounds[0])), max(0, int(bounds[-1]))
    if hi <= lo:
        return None
    data, _sr = sf.read(str(stems_dir(track_id, Path(cache_dir)) / "vocals.flac"),
                        start=lo, stop=hi, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = mono[max(0, int(a) - lo):max(0, int(b) - lo)]
        out.append(10.0 * np.log10(float(np.mean(seg * seg)) + 1e-12) if seg.size else -120.0)
    return out


def words(track_id: str, cache_dir: Path) -> list[dict] | None:
    """The track's sung words, ``[{"w", "s", "e", "p", "l"}]``: text, start and
    end in seconds of the original, alignment score, Whisper line number.

    Phase 7b. Written by ``scratch/phase7b/transcribe.py`` (faster-whisper,
    re-timed by wav2vec2 forced alignment against the vocals stem); only read
    here. None when missing, unreadable, made from other stems than the ones
    on disk, or failing its own timing check (``trusted``: the words line up
    with the sung audio away from zero shift -- a misread language, a vocal
    chop) -- every caller then falls back to the stem levels alone.
    """
    manifest = cached(track_id, Path(cache_dir))
    path = stems_dir(track_id, Path(cache_dir)) / "words.json"
    if manifest is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    vocals = manifest.get("stems", {}).get("vocals", {})
    if (data.get("stems_created") != manifest.get("created")
            or data.get("vocals_bytes") != vocals.get("bytes")
            or data.get("trusted") is False):
        return None
    return list(data.get("words") or [])


def _faded(original: np.ndarray, mix: np.ndarray, fade) -> np.ndarray:
    """``original`` up to the fade, ``mix`` after it, a linear ramp between."""
    n = min(original.shape[0], mix.shape[0])
    start = max(0, min(n, int(fade[0])))
    end = max(start, min(n, int(fade[0] + fade[1])))
    out = np.array(original[:n], dtype=np.float32, copy=True)
    if end > start:
        ramp = np.linspace(0.0, 1.0, end - start, endpoint=False, dtype=np.float32)[:, None]
        out[start:end] += ramp * (mix[start:end] - out[start:end])
    out[end:] = mix[end:n]
    return out


def _one_model(manifest: dict, names: list[str]) -> bool:
    """Do these stems all come from one separator model?

    A manifest names its model once; a stem replaced by another separator
    records its own ``source_model`` (Phase 7a step 6).
    """
    default = manifest.get("model")
    stems = manifest.get("stems", {})
    return len({stems.get(n, {}).get("source_model", default) for n in names}) == 1


def balance(track_id: str, cache_dir: Path) -> dict[str, float] | None:
    """How a track's energy splits across its stems, as shares summing to 1.

    The closest thing to a timbre description this program has: a track that is
    mostly drums and bass sits somewhere quite different from one that is
    mostly voice and pads, whatever their tempo or key. Read from the manifest,
    so it costs a JSON read rather than four FLAC decodes.
    """
    manifest = cached(track_id, Path(cache_dir))
    if not manifest:
        return None
    rms = {name: float(entry.get("rms", 0.0))
           for name, entry in manifest.get("stems", {}).items()}
    total = sum(rms.values())
    if total <= 0:
        return None
    return {name: round(value / total, 4) for name, value in rms.items()}


def measure_rms(track_id: str, cache_dir: Path) -> dict | None:
    """Fill in a manifest's per-stem RMS by reading the stems it already has.

    For entries written before the balance was recorded: it decodes rather than
    separates, so it is seconds per track and not a GPU job.
    """
    cache_dir = Path(cache_dir)
    manifest = cached(track_id, cache_dir)
    if not manifest:
        return None
    if all("rms" in entry for entry in manifest.get("stems", {}).values()):
        return manifest
    folder = stems_dir(track_id, cache_dir)
    gain = float(manifest.get("gain", 1.0)) or 1.0
    for name in STEM_NAMES:
        data, _sr = sf.read(str(folder / f"{name}.flac"), dtype="float32", always_2d=True)
        value = float(np.sqrt(np.mean(np.square(data / gain, dtype=np.float64))))
        manifest["stems"].setdefault(name, {})["rms"] = round(value, 6)
    manifest_path(track_id, cache_dir).write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    return manifest


#: A bar this far below the track's loudest bar is silence, not a bar with or
#: without a voice in it.
SILENT_BAR_DB: float = 40.0


def vocal_ratio_per_bar(
    track_id: str, cache_dir: Path, bar_starts_s: np.ndarray
) -> np.ndarray | None:
    """The vocals stem's level against the sum of all four stems, per bar, in dB.

    OFFLINE: decodes four FLACs, a couple of seconds a track. Bar ``i`` runs from
    ``bar_starts_s[i]`` to ``bar_starts_s[i + 1]``. A silent bar -- more than
    :data:`SILENT_BAR_DB` below the loudest -- is ``-inf``, so no threshold ever
    calls it sung. None when the track has no stems. The shared headroom gain
    cancels in the ratio, so it is not undone here.
    """
    cache_dir = Path(cache_dir)
    if cached(track_id, cache_dir) is None:
        return None
    folder = stems_dir(track_id, cache_dir)
    mix: np.ndarray | None = None
    voice: np.ndarray | None = None
    sr = SAMPLE_RATE
    for name in STEM_NAMES:
        data, sr = sf.read(str(folder / f"{name}.flac"), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        del data
        if name == "vocals":
            voice = mono
        if mix is None:
            mix = mono.copy()
        else:
            n = min(mix.size, mono.size)
            mix = mix[:n] + mono[:n]
    n = min(mix.size, voice.size)
    edges = np.clip(np.round(np.asarray(bar_starts_s) * sr).astype(np.int64), 0, n)

    def bar_db(x: np.ndarray) -> np.ndarray:
        power = np.array([
            float(np.mean(np.square(x[a:b], dtype=np.float64))) if b > a else 0.0
            for a, b in zip(edges[:-1], edges[1:])
        ])
        return 10.0 * np.log10(power + 1e-12)

    mix_db, voice_db = bar_db(mix[:n]), bar_db(voice[:n])
    ratio = voice_db - mix_db
    if ratio.size:
        ratio[mix_db < mix_db.max() - SILENT_BAR_DB] = -np.inf
        # Digital silence in every stem (a failed separation) is not a voice:
        # silence over silence would otherwise read 0 dB, "sung", on every bar.
        ratio[mix_db < -100.0] = -np.inf
    return ratio
