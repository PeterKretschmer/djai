"""Drops and phrase lines with a confidence each (djai-perform Phase 2).

The drop heuristic before this read one thing: the full mix's level per beat
(:meth:`djai.cli.Session._is_real_drop`), at markers that came from the
section labeller or hot cues. A drop is more than a loud beat: the bass
comes back after being away, the level after it holds, and it lands on a
phrase line. Each of those is evidence here, and a drop's confidence is how
much of it agrees:

* ``rise``  -- the full mix's four beats from the drop over the four before;
* ``after`` -- how loud the 16 beats after it are against the track's median;
* ``bass``  -- the bass stem's four bars from it over the four before
  (``TrackAnalysis.bass_bars``; neutral when unmeasured);
* ``grid``  -- on the track's 8-bar phrase grid, on a 4-bar line, or neither;
  it scales the other three (0.52 off both lines, 1.0 on a phrase line).

Candidates are the old markers plus every bar where the bass stem comes back
strongly, so a drop the section labeller missed is still found.

Phrase lines are the track's 8-bar grid at the offset that most of its change
points (section starts, drops, bass returns) agree on; the grid's confidence
is the share of their weight it explains. Pure functions of the analysis:
nothing here decodes audio.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from djai import config

PHRASE_BARS = 8


class Drop(NamedTuple):
    frame: float
    bar: float
    confidence: float
    evidence: dict


def _session():
    from djai.cli import Session

    return Session


def _bass_db(track) -> tuple[list[float], int]:
    bb = getattr(track, "bass_bars", None) or {}
    return list(bb.get("db") or []), int(bb.get("bar0", 0))


def _bass_jump(track, bar: float) -> float | None:
    """dB the bass stem's four bars from ``bar`` stand over the four before."""
    db, bar0 = _bass_db(track)
    if not db:
        return None
    i = int(round(bar)) - bar0
    if i < 1 or i >= len(db):
        return None
    before = db[max(0, i - 4):i]
    after = db[i:i + 4]
    return float(np.mean(after) - np.mean(before)) if before and after else None


def phrase_grid(track) -> tuple[int, float]:
    """``(offset_bars, confidence)``: phrases start on bars ``offset + 8k``.

    The offset (0-7) the track's change points agree on most, a 4-bar line
    counting half; the confidence is the agreeing share of their weight.
    ``(0, 0.0)`` with no change points: the grid from the first downbeat.
    """
    points: list[tuple[float, float]] = []
    for s in getattr(track, "sections", None) or []:
        if float(s.get("start_bar", 0)) > 0:
            points.append((float(s["start_bar"]), 1.0))
    db, bar0 = _bass_db(track)
    for i in range(4, len(db) - 4):
        jump = float(np.mean(db[i:i + 4]) - np.mean(db[i - 4:i]))
        if abs(jump) >= config.STRUCTURE_BASS_RETURN_DB:
            points.append((float(i + bar0), 0.5))
    if not points:
        return 0, 0.0
    total = sum(w for _b, w in points)

    def score(o: int) -> float:
        s = 0.0
        for b, w in points:
            k = int(round(b))
            if (k - o) % PHRASE_BARS == 0:
                s += w
            elif (k - o) % (PHRASE_BARS // 2) == 0:
                s += 0.5 * w
        return s

    best = max(range(PHRASE_BARS), key=lambda o: (score(o), -o))
    return best, round(score(best) / total, 3)


def on_grid(track, bar: float, grid: tuple[int, float] | None = None) -> float:
    """1 on a phrase line, 0.6 on a 4-bar line between, 0.2 off both."""
    offset, _c = grid if grid is not None else phrase_grid(track)
    k = int(round(bar))
    if abs(bar - k) > 0.1:
        return 0.2
    if (k - offset) % PHRASE_BARS == 0:
        return 1.0
    if (k - offset) % (PHRASE_BARS // 2) == 0:
        return 0.6
    return 0.2


def drop_evidence(track, frame: float, grid=None) -> tuple[float, dict]:
    """``(confidence, evidence)`` that ``frame`` is a drop."""
    from djai import phrase

    S = _session()
    level = S._beat_levels(track)
    b = S._beat_at(track, frame)
    rise = S._rise_at(level, b) if level.size else 0.0
    after = float(level[b:b + 16].mean()) if level.size and b < level.size else 0.0
    bar = phrase.bar_at_frame(track, frame)
    jump = _bass_jump(track, bar)
    measured = bool(level.size)  # unmeasured evidence is neutral, not against
    ev = {
        "rise": float(np.clip((rise - 2.0) / 6.0, 0.0, 1.0)) if measured else 0.5,
        "after": float(np.clip((after + 3.0) / 6.0, 0.0, 1.0)) if measured else 0.5,
        "bass": 0.5 if jump is None else float(np.clip(jump / 12.0, 0.0, 1.0)),
        "grid": on_grid(track, bar, grid),
    }
    # The music's evidence, then the grid as a multiplier: a big rise a beat
    # and a half off any bar line (Losing It, bar 7.7) is a fill or a riser,
    # and lining a transition up on it puts the hand-over off the phrase.
    w = {"rise": 0.4, "after": 0.25, "bass": 0.35}
    conf = sum(w[k] * ev[k] for k in w) * (0.4 + 0.6 * ev["grid"])
    ev["rise_db"], ev["bass_jump_db"] = round(rise, 2), (None if jump is None else round(jump, 2))
    return round(float(conf), 3), ev


_cache: dict[str, tuple[tuple, list]] = {}


def _fingerprint(track) -> tuple:
    """What the detector reads: an edited cue or section re-scores the track."""
    cues = tuple((c.get("label"), c.get("sample_position"))
                 for c in getattr(track, "hot_cues", None) or [])
    secs = tuple((s.get("label"), s.get("start_bar")) for s in getattr(track, "sections", None) or [])
    bb = (getattr(track, "bass_bars", None) or {}).get("db") or []
    return (id(track), cues, secs, len(getattr(track, "beat_rms", None) or []), len(bb), track.bpm)


def drops(track, min_confidence: float | None = None) -> list[Drop]:
    """Every drop at or over ``min_confidence`` (``DROP_MIN_CONFIDENCE``),
    earliest first, at most one per 4 bars (the most confident). Scored once
    per analysis object (placement asks many times per transition)."""
    floor = config.DROP_MIN_CONFIDENCE if min_confidence is None else min_confidence
    key = _fingerprint(track)
    got = _cache.get(track.track_id)
    if got is None or got[0] != key:
        got = (key, _all_drops(track))
        _cache[track.track_id] = got
    return [d for d in got[1] if d.confidence >= floor]


def _all_drops(track) -> list[Drop]:
    from djai import phrase

    S = _session()
    grid = phrase_grid(track)
    cands = list(S._marked_drop_frames(track))
    db, bar0 = _bass_db(track)
    for i in range(4, len(db) - 4):
        jump = float(np.mean(db[i:i + 4]) - np.mean(db[i - 4:i]))
        if jump >= config.STRUCTURE_BASS_RETURN_DB:
            cands.append(float(phrase.frame_at_bar(track, float(i + bar0))))
    found: list[Drop] = []
    for f in sorted(S._snap_drop(track, f) for f in cands if f >= 0):
        conf, ev = drop_evidence(track, f, grid)
        bar = phrase.bar_at_frame(track, f)
        near = [d for d in found if abs(d.bar - bar) < 4.0]
        if near:
            if conf > near[0].confidence:
                found[found.index(near[0])] = Drop(f, bar, conf, ev)
            continue
        found.append(Drop(f, bar, conf, ev))
    return sorted(found, key=lambda d: d.frame)


def drop_confidence(track, frame: float) -> float:
    """The confidence of the detected drop within a bar of ``frame``; 0 if none."""
    from djai import phrase

    bar = phrase.bar_at_frame(track, frame)
    near = [d.confidence for d in drops(track, 0.0) if abs(d.bar - bar) <= 1.0]
    return max(near, default=0.0)
