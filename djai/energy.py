"""Track energy on a 1-10 scale, and the energy a set is aiming for.

THREADING CONTEXT: offline (the ``analyze-energy`` / ``energy-report`` /
``calibrate-energy`` subcommands, and their worker processes) or the control
thread reading the cache at session start. Never the audio thread: this
decodes files, runs librosa and opens SQLite.

BPM, key and genre do not say whether a track is a 10pm opener or a 1am peak
track. Kick weight, bass and how busy the arrangement is do, so each track's
main body is measured for those (:func:`features`), every feature is ranked
against the rest of the library, and a weighted sum of the ranks maps onto
1.0-10.0 (:func:`score_library`). The weights live in ``energy_weights.json``
and :func:`fit_weights` fits them to reference sets. A hand-set override
always wins over the computed score.

Results are cached by content hash in a sidecar SQLite (``<cache>/energy.sqlite``)
so an unchanged file is never decoded twice. Scores are not stored: they are
relative to the library and are recomputed from the cached features on read.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np

from djai.analysis import DEFAULT_CACHE_DIR, iter_audio_files, load_crate, track_hash

log = logging.getLogger(__name__)

#: Bumped when a feature's definition changes: older rows are re-analysed.
ENERGY_VERSION: int = 1
DB_NAME: str = "energy.sqlite"
WEIGHTS_PATH: Path = Path(__file__).with_name("energy_weights.json")

SR: int = 22050
N_FFT: int = 2048
HOP: int = 512
#: Below this is kick and bass.
LOW_HZ: float = 150.0
#: Trimmed off each end when the analysis has no usable mix points.
TRIM: float = 0.15
#: Mix points are trusted as the main body only when they span this much.
MIN_BODY_SHARE: float = 0.3
PHRASE_BARS: int = 16
PHRASE_SECONDS: float = 30.0

FEATURES: tuple[str, ...] = (
    "rms_mean", "rms_p90", "low_share", "kick", "onset_rate", "flux",
    "centroid", "perc_ratio", "danceability",
)

LOW, HIGH = 1.0, 10.0
#: The playing track and the next one never differ by more than this unless
#: the operator asked for a jump.
MAX_JUMP: float = 2.0
#: Within this of the target counts as on target.
ON_TARGET: float = 1.0
#: What "peak" means when the operator names no number.
PEAK: float = 9.0

#: Where each position in a reference set should sit, for calibration: x is
#: the share of the set played (0 = opener), y the energy.
#: ponytail: one arc for every reference set; per-set shapes if Guetta's and
#: Hype's sets turn out to need different ones.
REFERENCE_ARC: tuple[tuple[float, ...], tuple[float, ...]] = (
    (0.0, 0.7, 0.9, 1.0), (3.5, 9.5, 9.5, 8.0))

try:  # optional: only danceability, which needs no model download
    import essentia.standard as _es  # type: ignore
except Exception:  # ImportError, or a broken native build
    _es = None


def clamp(x: float) -> float:
    return round(min(HIGH, max(LOW, float(x))), 1)


# --- measuring ---------------------------------------------------------------


def body_span(duration: float, ta: dict | None = None) -> tuple[float, float]:
    """The main body in seconds: the analysis' mix points when they cover
    enough of the track, else the middle 70%."""
    ta = ta or {}
    a, b = float(ta.get("mix_in") or 0.0), float(ta.get("mix_out") or 0.0)
    if duration > 0 and b > a and (b - a) >= MIN_BODY_SHARE * duration:
        return a, min(b, duration)
    return TRIM * duration, (1.0 - TRIM) * duration


def phrase_starts(duration: float, ta: dict | None = None) -> list[float]:
    """Phrase boundaries: every 16th downbeat, or every 30 s without a grid."""
    downbeats = [float(t) for t in (ta or {}).get("downbeats") or [] if t < duration]
    if len(downbeats) >= 2:
        return downbeats[::PHRASE_BARS]
    return list(np.arange(0.0, max(duration, 1e-3), PHRASE_SECONDS))


def features(y: np.ndarray, sr: int, ta: dict | None = None) -> tuple[dict, list]:
    """Raw features of the main body, and the per-phrase relative curve.

    ``ta`` is the bits of a TrackAnalysis this uses: ``mix_in``, ``mix_out``
    and ``downbeats``. The curve is ``[[start_s, rel], ...]`` where ``rel`` is
    the phrase's level against the body's (1.0 = as loud and kick-heavy as
    the body).
    """
    eps = 1e-10
    duration = len(y) / sr
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    P = S ** 2
    n = P.shape[1]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    low = freqs < LOW_HZ
    ref = float(P.max()) + eps
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
    kick_env = librosa.onset.onset_strength(
        S=librosa.power_to_db(P[low] + eps, ref=ref), sr=sr, hop_length=HOP)
    flux_env = librosa.onset.onset_strength(
        S=librosa.power_to_db(P + eps, ref=ref), sr=sr, hop_length=HOP)

    def frame(t: float) -> int:
        return int(np.clip(librosa.time_to_frames(t, sr=sr, hop_length=HOP), 0, n))

    a, b = body_span(duration, ta)
    fa, fb = frame(a), max(frame(a) + 1, frame(b))
    Pb, Sb = P[:, fa:fb], S[:, fa:fb]
    H, Pc = librosa.decompose.hpss(Sb)
    onsets = librosa.onset.onset_detect(onset_envelope=flux_env[fa:fb], sr=sr, hop_length=HOP)
    body_s = max(1e-3, (fb - fa) * HOP / sr)
    feats = {
        "rms_mean": float(np.mean(rms[fa:fb])),
        "rms_p90": float(np.percentile(rms[fa:fb], 90)),
        "low_share": float(Pb[low].sum() / (Pb.sum() + eps)),
        "kick": float(np.mean(kick_env[fa:fb])),
        "onset_rate": float(len(onsets) / body_s),
        "flux": float(np.mean(flux_env[fa:fb])),
        "centroid": float(np.mean(librosa.feature.spectral_centroid(S=Sb, sr=sr))),
        "perc_ratio": float((Pc ** 2).sum() / ((H ** 2).sum() + (Pc ** 2).sum() + eps)),
    }
    if _es is not None:
        try:
            body = y[int(a * sr):int(b * sr)].astype(np.float32)
            feats["danceability"] = float(_es.Danceability(sampleRate=sr)(body)[0])
        except Exception as exc:  # optional feature: never fail the track over it
            log.warning("essentia danceability failed: %s", exc)
    feats = {k: round(v, 6) for k, v in feats.items()}

    # ponytail: a phrase's energy is the track score scaled by its loudness and
    # kick against the body; a full per-phrase feature set if this proves too
    # coarse to place transitions on.
    r_body = float(np.mean(rms[fa:fb])) + eps
    k_body = float(np.mean(kick_env[fa:fb])) + eps
    starts = phrase_starts(duration, ta)
    curve = []
    for i, t in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else duration
        pa, pb = frame(t), max(frame(t) + 1, frame(end))
        rel = 0.5 * (np.mean(rms[pa:pb]) / r_body + np.mean(kick_env[pa:pb]) / k_body)
        curve.append([round(float(t), 2), round(float(rel), 3)])
    return feats, curve


def analyze_path(path: str, ta: dict | None = None) -> tuple[dict, list]:
    """Decode one file and measure it."""
    y, sr = librosa.load(path, sr=SR, mono=True)
    return features(y, sr, ta)


def _worker(path: str, ta: dict | None) -> tuple[str, dict | None, list | None, str]:
    try:
        feats, curve = analyze_path(path, ta)
        return path, feats, curve, ""
    except Exception as exc:  # one bad file must not stop a library run
        return path, None, None, f"{type(exc).__name__}: {exc}"


# --- the cache ---------------------------------------------------------------


def connect(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> sqlite3.Connection:
    """The sidecar database: new tables only, in their own file."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(Path(cache_dir) / DB_NAME)
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS energy_features (
            track_id TEXT PRIMARY KEY, path TEXT NOT NULL, version INTEGER NOT NULL,
            features TEXT NOT NULL, curve TEXT NOT NULL, analyzed_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS energy_overrides (
            track_id TEXT PRIMARY KEY, energy REAL NOT NULL, set_at REAL NOT NULL);
        """
    )
    return con


def _ta_bits(ta) -> dict | None:
    if ta is None:
        return None
    return {"mix_in": ta.mix_in, "mix_out": ta.mix_out, "downbeats": list(ta.downbeats)}


def analyze_library(
    tracks: Iterable[tuple[Path, object]],
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    workers: int = 1,
    force: bool = False,
    progress: bool = False,
) -> tuple[int, int, list[str]]:
    """Measure every (path, TrackAnalysis-or-None) not already cached.

    Returns (analysed, skipped, failures). Unchanged files -- same content
    hash, same :data:`ENERGY_VERSION` -- are skipped. Results are written by
    this process only, so SQLite never sees two writers.
    """
    con = connect(cache_dir)
    done = {r[0] for r in con.execute(
        "SELECT track_id FROM energy_features WHERE version = ?", (ENERGY_VERSION,))}
    todo: dict[str, tuple[str, dict | None]] = {}
    skipped = 0
    for path, ta in tracks:
        tid = track_hash(Path(path))
        if not force and tid in done:
            skipped += 1
            continue
        todo[str(path)] = (tid, _ta_bits(ta))

    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(todo), unit="track", desc="energy")
    failures: list[str] = []
    analysed = 0

    def store(path: str, feats, curve, err: str) -> None:
        nonlocal analysed
        if bar is not None:
            bar.update(1)
        if feats is None:
            failures.append(f"{path}: {err}")
            return
        con.execute(
            "INSERT OR REPLACE INTO energy_features VALUES (?, ?, ?, ?, ?, ?)",
            (todo[path][0], path, ENERGY_VERSION, json.dumps(feats), json.dumps(curve),
             time.time()))
        con.commit()
        analysed += 1

    try:
        if workers <= 1 or len(todo) <= 1:
            for path, (_, bits) in todo.items():
                store(*_worker(path, bits))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_worker, p, bits) for p, (_, bits) in todo.items()]
                for fut in as_completed(futures):
                    store(*fut.result())
    finally:
        if bar is not None:
            bar.close()
        con.close()
    return analysed, skipped, failures


def set_override(cache_dir: Path | str, track_id: str, energy: float | None) -> None:
    """Pin a track's energy by hand, or clear the pin with None."""
    con = connect(cache_dir)
    with con:
        if energy is None:
            con.execute("DELETE FROM energy_overrides WHERE track_id = ?", (track_id,))
        else:
            con.execute("INSERT OR REPLACE INTO energy_overrides VALUES (?, ?, ?)",
                        (track_id, clamp(energy), time.time()))
    con.close()


# --- scoring -----------------------------------------------------------------


def load_weights(path: Path | str = WEIGHTS_PATH) -> dict[str, float]:
    try:
        return {k: float(v) for k, v in json.loads(Path(path).read_text())["weights"].items()}
    except (OSError, ValueError, KeyError):
        return {f: 1.0 for f in FEATURES}


def percentile_ranks(values: list[float]) -> list[float]:
    """Each value's mid-rank share of the list, 0..1 (ties share a rank)."""
    from scipy.stats import rankdata

    return list((rankdata(values, method="average") - 0.5) / max(1, len(values)))


def rank_matrix(feats: dict[str, dict], names: list[str]) -> np.ndarray:
    """Tracks x features of library percentile ranks; NaN where unmeasured."""
    ids = list(feats)
    X = np.full((len(ids), len(names)), np.nan)
    for j, f in enumerate(names):
        have = [i for i, tid in enumerate(ids) if feats[tid].get(f) is not None]
        if have:
            X[have, j] = percentile_ranks([feats[ids[i]][f] for i in have])
    return X


def _scores(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """1..10 from ranks. A negative weight counts the feature upside down;
    an unmeasured feature drops out of that track's sum."""
    Xs = np.where(w < 0, 1.0 - X, X)
    aw = np.abs(w)[None, :] * ~np.isnan(Xs)
    total = np.nansum(Xs * aw, axis=1)
    wsum = aw.sum(axis=1)
    frac = np.divide(total, wsum, out=np.full(len(total), 0.5), where=wsum > 0)
    return LOW + (HIGH - LOW) * frac


def score_library(feats: dict[str, dict], weights: dict[str, float] | None = None) -> dict[str, float]:
    """Computed 1..10 energy for every track in ``feats`` (track_id -> features)."""
    weights = load_weights() if weights is None else weights
    names = [f for f in weights if weights[f]]
    if not feats:
        return {}
    s = _scores(rank_matrix(feats, names), np.array([weights[f] for f in names]))
    return {tid: clamp(v) for tid, v in zip(feats, s)}


def load(cache_dir: Path | str = DEFAULT_CACHE_DIR, weights: dict | None = None) -> dict[str, dict]:
    """Every known track's energy: ``{track_id: {"energy", "computed",
    "override", "curve": [[start_s, energy], ...], "path"}}``.

    An override wins over the computed score. Empty when nothing is cached.
    """
    db = Path(cache_dir) / DB_NAME
    if not db.exists():
        return {}
    con = connect(cache_dir)
    rows = con.execute(
        "SELECT track_id, path, features, curve FROM energy_features WHERE version = ?",
        (ENERGY_VERSION,)).fetchall()
    overrides = dict(con.execute("SELECT track_id, energy FROM energy_overrides"))
    con.close()
    feats = {r[0]: json.loads(r[2]) for r in rows}
    computed = score_library(feats, weights)
    out: dict[str, dict] = {}
    for tid, path, _, curve in rows:
        energy = overrides.get(tid, computed[tid])
        out[tid] = {
            "energy": energy, "computed": computed[tid], "override": tid in overrides,
            "curve": [[t, clamp(energy * rel)] for t, rel in json.loads(curve)],
            "path": path,
        }
    for tid, energy in overrides.items():
        out.setdefault(tid, {"energy": energy, "computed": None, "override": True,
                             "curve": [], "path": ""})
    return out


def curve_at(curve: list, t: float) -> float | None:
    """The phrase energy at ``t`` seconds: the phrase that contains it."""
    if not curve:
        return None
    value = curve[0][1]
    for start, v in curve:
        if start > t:
            break
        value = v
    return value


# --- the set's target over time ------------------------------------------------
#
# A plan is a list of (epoch seconds, energy) points, piecewise linear between
# them and flat beyond both ends. One shape covers all three tools: a target
# is one point, a timed nudge is a plateau and a step back, a curve is the
# operator's points after "now".


def target_at(plan: list[tuple[float, float]] | None, now: float) -> float | None:
    if not plan:
        return None
    ts, vs = zip(*sorted(plan))
    return clamp(float(np.interp(now, ts, vs)))


def target_fit(energy: float, target: float) -> float:
    """1.0 within :data:`ON_TARGET` of the target, falling to 0 three points further."""
    return max(0.0, 1.0 - max(0.0, abs(energy - target) - ON_TARGET) / 3.0)


def clock_time(hhmm: str, now: float) -> float:
    """The next time the wall clock reads ``hhmm`` (24 h), as epoch seconds."""
    h, m = (int(x) for x in hhmm.split(":"))
    base = datetime.fromtimestamp(now)
    at = base.replace(hour=h % 24, minute=m % 60, second=0, microsecond=0)
    if at.timestamp() <= now:
        at += timedelta(days=1)
    return at.timestamp()


def plan_target(level: float, now: float) -> list[tuple[float, float]]:
    return [(now, clamp(level))]


def plan_nudge(base: float, delta: float, now: float,
               minutes: float | None = None) -> list[tuple[float, float]]:
    """``base + delta`` from now; with ``minutes``, back to ``base`` after."""
    level = clamp(base + delta)
    if not minutes:
        return [(now, level)]
    end = now + float(minutes) * 60.0
    return [(now, level), (end, level), (end + 1.0, clamp(base))]


def plan_curve(points: list[dict], base: float, now: float) -> list[tuple[float, float]]:
    """From ``base`` now, through each ``{"minutes"|"clock", "energy"}`` point."""
    plan = [(now, clamp(base))]
    for p in points:
        at = clock_time(p["clock"], now) if p.get("clock") else now + 60.0 * float(p["minutes"])
        plan.append((at, clamp(p["energy"])))
    return sorted(plan)


# --- the chat tools' arguments ------------------------------------------------

ENERGY_TOOLS: tuple[str, ...] = ("set_target_energy", "nudge_energy", "plan_energy_curve")
MAX_NUDGE: int = 3
MAX_MINUTES: float = 240.0


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        return None
    try:
        v = float(x)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def _clock(x) -> str | None:
    try:
        h, m = str(x).strip().split(":")
        h, m = int(h), int(m)
    except ValueError:
        return None
    return f"{h:02d}:{m:02d}" if 0 <= h < 24 and 0 <= m < 60 else None


def tool_args(action: str, params: dict) -> tuple[dict | None, str]:
    """Validate one energy tool call from the model. (args, "") or (None, why).

    The model only maps words onto these numbers; everything it sends is
    bounded here again, whatever the schema said.
    """
    params = params if isinstance(params, dict) else {}
    jump = params.get("jump") is True
    if action == "set_target_energy":
        level = _num(params.get("level"))
        if level is None:
            return None, "set_target_energy needs a level 1-10"
        return {"level": clamp(level), "jump": jump}, ""
    if action == "nudge_energy":
        delta = _num(params.get("delta"))
        if delta is None or round(delta) == 0:
            return None, "nudge_energy needs a non-zero delta"
        args = {"delta": int(max(-MAX_NUDGE, min(MAX_NUDGE, round(delta)))), "jump": jump}
        minutes = _num(params.get("minutes"))
        if minutes and minutes > 0:
            args["minutes"] = min(MAX_MINUTES, minutes)
        return args, ""
    if action == "plan_energy_curve":
        points = []
        for p in params.get("points") or []:
            if not isinstance(p, dict) or _num(p.get("energy")) is None:
                continue
            clock, minutes = _clock(p.get("clock")) if p.get("clock") else None, _num(p.get("minutes"))
            if clock:
                points.append({"clock": clock, "energy": clamp(p["energy"])})
            elif minutes is not None and 0 <= minutes <= 24 * 60:
                points.append({"minutes": minutes, "energy": clamp(p["energy"])})
        if not points:
            return None, "plan_energy_curve needs points with minutes or clock, and energy"
        return {"points": points, "jump": jump}, ""
    return None, f"{action!r} is not an energy tool"


# --- calibration -----------------------------------------------------------------


def read_tracklist(path: Path | str) -> list[Path]:
    """One file path per line, in play order; ``#`` lines (and .m3u headers) skipped.
    Relative paths are relative to the list."""
    path = Path(path)
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            p = Path(line)
            out.append(p if p.is_absolute() else path.parent / p)
    return out


def arc_targets(n: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    return np.interp(x, *REFERENCE_ARC)


def fit_weights(
    feats: dict[str, dict], sets: list[list[str]], weights: dict[str, float],
    reg: float = 0.05,
) -> tuple[dict[str, float], dict]:
    """Weights that bring each reference set's scores onto :data:`REFERENCE_ARC`.

    ``feats`` is the whole library (ranks are against it), ``sets`` lists of
    track ids in play order. Each weight keeps its sign and stays in [0, 3]
    in size; ``reg`` pulls toward the current weights so a short list cannot
    swing everything. Returns (weights, report).
    """
    from scipy.optimize import minimize

    names = [f for f in weights if any(f in v for v in feats.values())]
    ids = list(feats)
    sets = [[t for t in s if t in feats] for s in sets]
    sets = [s for s in sets if s]
    X = rank_matrix(feats, names)
    rows = [ids.index(t) for s in sets for t in s]
    y = np.concatenate([arc_targets(len(s)) for s in sets])
    sign = np.array([-1.0 if weights[f] < 0 else 1.0 for f in names])
    w0 = np.abs(np.array([weights[f] for f in names]))

    def loss(w: np.ndarray) -> float:
        pred = _scores(X[rows], sign * w)
        return float(np.mean((pred - y) ** 2) + reg * np.sum((w - w0) ** 2))

    before = loss(w0)
    res = minimize(loss, w0, method="L-BFGS-B", bounds=[(0.0, 3.0)] * len(names))
    fitted = {f: round(float(s * w), 4) for f, s, w in zip(names, sign, res.x)}
    pred = _scores(X[rows], sign * res.x)
    sizes = np.cumsum([0] + [len(s) for s in sets])
    openers = [pred[a] for a in sizes[:-1]]
    peaks = [pred[a + int(np.argmax(arc_targets(b - a)))] for a, b in zip(sizes[:-1], sizes[1:])]
    report = {
        "loss_before": round(before, 4), "loss_after": round(float(res.fun), 4),
        "weights_before": dict(weights), "weights_after": fitted,
        "tracks": [{"track_id": ids[r], "target": round(float(t), 1), "score": clamp(p)}
                   for r, t, p in zip(rows, y, pred)],
        "openers": [clamp(v) for v in openers], "peaks": [clamp(v) for v in peaks],
        "plausible": bool(all(v <= 5.0 for v in openers) and all(v >= 8.0 for v in peaks)),
    }
    return {**weights, **fitted}, report


# --- subcommands (wired in djai.cli) ------------------------------------------------


def _library(args) -> list[tuple[Path, object]]:
    crate = load_crate(Path(args.cache))
    if not getattr(args, "folder", None):
        return [(Path(t.path), t) for t in crate]
    by_path = {str(Path(t.path).resolve()): t for t in crate}
    return [(p, by_path.get(str(p.resolve()))) for p in iter_audio_files(Path(args.folder))]


def cmd_analyze(args: argparse.Namespace) -> int:
    tracks = _library(args)
    if not tracks:
        print("No tracks: run `python -m djai analyze <folder>` first, or name a folder.")
        return 1
    started = time.time()
    analysed, skipped, failures = analyze_library(
        tracks, args.cache, workers=args.workers, force=args.force, progress=True)
    for f in failures:
        print(f"  failed: {f}")
    print(f"{analysed} analysed, {skipped} unchanged, {len(failures)} failed "
          f"({time.time() - started:.1f}s). Essentia: {'on' if _es else 'off'}.")
    return 1 if failures and not analysed else 0


def cmd_report(args: argparse.Namespace) -> int:
    energies = load(args.cache)
    if not energies:
        print("No energy data: run `python -m djai analyze-energy` first.")
        return 1
    titles = {t.track_id: t.title for t in load_crate(Path(args.cache))}
    counts = np.histogram([e["energy"] for e in energies.values()],
                          bins=np.arange(1, 11))[0]
    print("Energy histogram")
    for lo, c in zip(range(1, 10), counts):
        print(f"  {lo:>2}-{lo + 1:<2} {'#' * int(c):<40} {c}")
    print("\nTracks by energy")
    for tid, e in sorted(energies.items(), key=lambda kv: (kv[1]["energy"], kv[0])):
        name = titles.get(tid) or Path(e["path"]).stem or tid
        pin = " (override)" if e["override"] else ""
        print(f"  {e['energy']:>4.1f}{pin:<11} {tid}  {name}")
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    target = Path(args.track)
    tid = track_hash(target) if target.is_file() else args.track
    value = None if args.energy == "clear" else _num(args.energy)
    if args.energy != "clear" and value is None:
        print("Give an energy 1-10, or `clear`.")
        return 1
    set_override(args.cache, tid, value)
    print(f"{tid}: " + ("override cleared" if value is None else f"energy pinned at {clamp(value)}"))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    lists = [read_tracklist(p) for p in args.tracklists]
    missing = [str(p) for tl in lists for p in tl if not p.is_file()]
    if missing:
        print("Missing files:\n  " + "\n  ".join(missing))
        return 1
    crate = {str(Path(t.path).resolve()): t for t in load_crate(Path(args.cache))}
    refs = [(p, crate.get(str(p.resolve()))) for tl in lists for p in tl]
    library = [(Path(t.path), t) for t in crate.values()]
    analyze_library(refs + library, args.cache, workers=args.workers, progress=True)
    con = connect(args.cache)
    feats = {r[0]: json.loads(r[1]) for r in con.execute(
        "SELECT track_id, features FROM energy_features WHERE version = ?", (ENERGY_VERSION,))}
    con.close()
    sets = [[track_hash(p) for p in tl] for tl in lists]
    weights, report = fit_weights(feats, sets, load_weights(args.weights))
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"calibration_{datetime.now():%Y%m%d_%H%M%S}.json"
    report_path.write_text(json.dumps(report, indent=2))
    if not args.dry_run:
        Path(args.weights).write_text(json.dumps(
            {"weights": weights, "note": f"Fitted by calibrate-energy {datetime.now():%Y-%m-%d} "
             f"on {len(lists)} reference set(s)."}, indent=2) + "\n")
    print(f"loss {report['loss_before']} -> {report['loss_after']}; openers {report['openers']}, "
          f"peaks {report['peaks']}; plausible: {report['plausible']}")
    print(f"report: {report_path}" + ("" if args.dry_run else f"\nweights written: {args.weights}"))
    return 0


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)
