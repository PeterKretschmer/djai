"""Structure annotations and how the detectors compare with them.

One JSON file per track (``eval/annotations/<name>.json``)::

    {
      "track": "Animals",            # title, or a unique title prefix
      "provisional": false,          # true: made by a program, not a person
      "method": "how it was made",
      "drops": [61.9, 152.3],        # seconds, where each drop lands
      "breakdowns": [107.0],         # seconds, where each breakdown starts
      "phrases": [0.5, 15.5],        # seconds, phrase boundaries
      "vocal_lines": [[25.1, 28.4]]  # seconds, each sung line's start and end
    }

Times are seconds of the original file, which is what a waveform editor
shows. Comparison is in beats of the track's own grid: an annotated event is
hit when the detector has one within ``ANNOTATION_TOLERANCE_BEATS``.

`python -m djai annotations compare` scores the detectors; `... provisional`
writes program-made stand-ins (``provisional: true``) from the stems, by a
method independent of the detectors, until a person's annotations exist.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from djai import config

KINDS = ("drops", "breakdowns", "phrases", "vocal_lines")

#: Bars per phrase line the placement uses (phrase.PLACEMENT_GRID_BARS).
PHRASE_BARS = 8


def load(folder: Path) -> list[dict]:
    out = []
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_file"] = path.name
        out.append(data)
    return out


def _find(crate, name: str):
    exact = [t for t in crate if t.title == name]
    if exact:
        return exact[0]
    pre = [t for t in crate if t.title.startswith(name)]
    return pre[0] if len(pre) == 1 else None


# --------------------------------------------------------------------------
# what the detectors say


def detected(analysis, cache_dir: Path) -> dict:
    """The current detectors' answer, in the annotation format."""
    from djai import phrase
    from djai.cli import Session
    from djai.deck import SAMPLE_RATE

    if config.STRUCTURE_DROPS:
        # The detector itself (djai.structure), at its own threshold; placement
        # uses only its most confident additions (Session._drop_frames).
        from djai import structure

        drops = [d.frame / SAMPLE_RATE for d in structure.drops(analysis)]
    else:
        drops = [f / SAMPLE_RATE for f in Session._drop_frames(analysis)
                 if Session._is_real_drop(analysis, f)]
    from djai.sections import role

    breakdowns = [phrase.frame_at_bar(analysis, s["start_bar"]) / SAMPLE_RATE
                  for s in analysis.sections if role(s) == "breakdown"]
    phrases = phrase_lines(analysis)
    return {"drops": drops, "breakdowns": breakdowns, "phrases": phrases,
            "vocal_lines": vocal_lines_from_stem(analysis.track_id, cache_dir)}


def phrase_lines(analysis) -> list[float]:
    """Phrase boundaries as placement sees them, in seconds."""
    from djai import phrase
    from djai.deck import SAMPLE_RATE

    from djai import structure

    offset = float(structure.phrase_grid(analysis)[0]) if config.STRUCTURE_PHRASES else 0.0
    out, k = [], 0
    while True:
        s = phrase.frame_at_bar(analysis, offset + k * PHRASE_BARS) / SAMPLE_RATE
        if s > analysis.duration_s:
            return out
        if s >= 0:
            out.append(s)
        k += 1


#: A gap in the vocals stem at least this long ends a sung line, in seconds
#: (cli.Session.LINE_END_GAP_S).
LINE_GAP_S = 0.3


def vocal_lines_from_stem(track_id: str, cache_dir: Path) -> list[list[float]]:
    from djai.evalset import vocal_activity

    act = vocal_activity(track_id, cache_dir)
    if act is None:
        return []
    active, hop, _sr = act
    lines, start, quiet = [], None, 0
    gap = int(LINE_GAP_S / hop)
    for k, a in enumerate(active):
        if a:
            if start is None:
                start = k
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= gap:
                end = k - quiet + 1
                if (end - start) * hop >= 0.3:
                    lines.append([round(start * hop, 3), round(end * hop, 3)])
                start, quiet = None, 0
    if start is not None:
        lines.append([round(start * hop, 3), round(len(active) * hop, 3)])
    return lines


# --------------------------------------------------------------------------
# comparing


def _beats(analysis, seconds: float) -> float:
    beats = analysis.beats
    if len(beats) < 2:
        return seconds * analysis.bpm / 60.0
    return float(np.interp(seconds, beats, np.arange(len(beats)),
                           left=(seconds - beats[0]) * analysis.bpm / 60.0,
                           right=len(beats) - 1 + (seconds - beats[-1]) * analysis.bpm / 60.0))


def score_events(analysis, truth: list[float], found: list[float], tol_beats: float) -> dict:
    """Hit rate and timing error of ``found`` against ``truth`` (seconds)."""
    t = [_beats(analysis, s) for s in truth]
    f = [_beats(analysis, s) for s in found]
    errors = [min((abs(x - y) for y in f), default=float("inf")) for x in t]
    hits = [e for e in errors if e <= tol_beats]
    lo, hi = (min(t) - 16, max(t) + 16) if t else (0, 0)
    spurious = sum(1 for y in f if lo <= y <= hi and min((abs(x - y) for x in t), default=1e9) > tol_beats)
    return {
        "n": len(t),
        "hits": len(hits),
        "hit_rate": round(len(hits) / len(t), 3) if t else None,
        "mean_error_beats": round(float(np.mean(hits)), 3) if hits else None,
        "median_nearest_beats": round(float(np.median(errors)), 2) if t and np.isfinite(errors).all() else None,
        "spurious": spurious,
    }


def compare(folder: Path, cache_dir: Path, tol_beats: float | None = None) -> dict:
    from djai.analysis import load_crate

    tol = config.ANNOTATION_TOLERANCE_BEATS if tol_beats is None else tol_beats
    crate = load_crate(cache_dir)
    per_track, totals = [], {k: [0, 0] for k in KINDS}
    provisional = False
    for ann in load(folder):
        a = _find(crate, ann["track"])
        if a is None:
            per_track.append({"file": ann["_file"], "error": f"no track {ann['track']!r}"})
            continue
        provisional |= bool(ann.get("provisional"))
        det = detected(a, cache_dir)
        row = {"file": ann["_file"], "track": a.title, "provisional": bool(ann.get("provisional"))}
        for kind in KINDS:
            truth = ann.get(kind)
            if truth is None:
                continue
            found = det[kind]
            if kind == "vocal_lines":
                truth, found = [x[0] for x in truth], [x[0] for x in found]
            s = score_events(a, truth, found, tol)
            row[kind] = s
            totals[kind][0] += s["hits"]
            totals[kind][1] += s["n"]
        per_track.append(row)
    summary = {k: {"hits": h, "n": n, "hit_rate": round(h / n, 3) if n else None}
               for k, (h, n) in totals.items()}
    return {"tolerance_beats": tol, "provisional": provisional,
            "summary": summary, "tracks": per_track}


# --------------------------------------------------------------------------
# provisional stand-ins

PROVISIONAL_METHOD = (
    "program-made stand-in (djai.annotation.provisional): drops and breakdowns "
    "from bar levels of the drums+bass stems (a 6 dB rise held 4 bars; an 8 dB "
    "fall held 4 bars), phrases every 8 bars from the bar offset most change "
    "points agree on, vocal lines from the Whisper line numbers in words.json "
    "(the vocals stem's runs where there are no words). Independent of the "
    "detectors under test, NOT ground truth: replace with a person's marks."
)


def _bar_levels(analysis, cache_dir: Path) -> tuple[np.ndarray, list[float]]:
    import soundfile as sf

    from djai.stems import stems_dir

    d = stems_dir(analysis.track_id, Path(cache_dir))
    total = None
    for name in ("drums", "bass"):
        x, sr = sf.read(str(d / f"{name}.flac"), dtype="float32", always_2d=True)
        m = x.mean(axis=1)
        total = m if total is None else total[: len(m)] + m[: len(total)]
    bars = list(analysis.downbeats)
    lv = []
    for i in range(len(bars) - 1):
        seg = total[int(bars[i] * sr): int(bars[i + 1] * sr)]
        lv.append(10 * np.log10(float(np.mean(seg ** 2)) + 1e-12) if len(seg) else -120.0)
    return np.asarray(lv), bars


def provisional(analysis, cache_dir: Path) -> dict:
    from djai import stems

    lv, bars = _bar_levels(analysis, cache_dir)
    loud = float(np.percentile(lv, 90)) if len(lv) else 0.0
    drops, breaks, changes = [], [], []
    for i in range(4, len(lv) - 4):
        before = float(np.mean(lv[i - 4:i]))
        after = lv[i:i + 4]
        if lv[i] - before >= 6.0 and float(np.min(after)) >= loud - 3.0:
            if not drops or i - drops[-1] >= 8:
                drops.append(i)
                changes.append(i)
        elif before - float(np.max(after)) >= 8.0:
            if not breaks or i - breaks[-1] >= 8:
                breaks.append(i)
                changes.append(i)
    offset = max(range(PHRASE_BARS), key=lambda o: (sum(c % PHRASE_BARS == o for c in changes), -o)) \
        if changes else 0
    phrases = sorted({bars[i] for i in range(offset, len(bars), PHRASE_BARS)}
                     | {bars[i] for i in changes})
    words = stems.words(analysis.track_id, Path(cache_dir))
    if words:
        lines: dict[int, list[float]] = {}
        for w in words:
            ln = lines.setdefault(int(w.get("l", 0)), [w["s"], w["e"]])
            ln[0], ln[1] = min(ln[0], w["s"]), max(ln[1], w["e"])
        vocal = sorted([round(s, 3), round(e, 3)] for s, e in lines.values())
    else:
        vocal = vocal_lines_from_stem(analysis.track_id, cache_dir)
    return {
        "track": analysis.title, "track_id": analysis.track_id,
        "provisional": True, "method": PROVISIONAL_METHOD,
        "drops": [round(bars[i], 3) for i in drops],
        "breakdowns": [round(bars[i], 3) for i in breaks],
        "phrases": [round(s, 3) for s in phrases],
        "vocal_lines": vocal,
    }


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48]


def write_provisional(titles: list[str], folder: Path, cache_dir: Path) -> list[Path]:
    from djai.analysis import load_crate

    crate = load_crate(cache_dir)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name in titles:
        a = _find(crate, name)
        if a is None:
            raise LookupError(f"no track {name!r}")
        path = folder / f"{slug(a.title)}.json"
        if path.exists() and not json.loads(path.read_text(encoding="utf-8")).get("provisional"):
            continue  # never overwrite a person's annotations
        path.write_text(json.dumps(provisional(a, cache_dir), indent=1) + "\n",
                        encoding="utf-8", newline="\n")
        out.append(path)
    return out
