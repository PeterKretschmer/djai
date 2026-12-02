"""Phrase sections from the stems: what a DJ would call each part of a track.

THREADING CONTEXT: offline analysis only (``analyze``). Decodes the stems;
never imported by playback.

**Why.** :func:`djai.analysis.detect_sections` labels sections by the full
mix's loudness: within 3 dB of the loudest is a "drop". In pop, hip-hop and
vocal dance music the verses and the choruses are equally loud, so a song
like Club Can't Handle Me read as an intro, a build and 96 bars of "drop"
(operator, 2026-12-01). The stems say much more, and they say it the way the
sources define the sections (docs/phrase-research.md):

* **Verse** -- sung, and its words are new each time ("verse lyrics are
  usually unique to each verse", MusicRadar).
* **Chorus** -- sung, and its words come back: "the most often-repeated bit
  of a song", the hook (MusicRadar); rekordbox's "uplifting phrase".
* **Bridge** -- sung, new words, once, after the second chorus and before a
  later one: the "change of pace" before the last chorus (MusicRadar);
  rekordbox's "interlude phrase".
* **Breakdown** -- the beat drops out: "the drums drop out completely,
  making room for a sparse arrangement" (MusicRadar); rekordbox's "Down".
* **Build** -- rising into a section with the beat: "building tension
  gradually ... doubling the speed of drum fills, plus risers"; rekordbox's
  "Up".
* **Drop** -- an instrumental section with the full beat: "the equivalent of
  a pop chorus ... a bass-heavy groove" (MusicRadar).
* **Intro / outro** -- the instrumental first and last sections, there to
  mix in and out on.

**Two labels per section.** ``label`` is the phrase above, what the booth
shows. ``role`` is the energy role the mixing rules have always read
(:data:`djai.analysis.SECTION_LABELS`: intro, build, drop, breakdown,
outro): ``drop`` wherever the full beat plays (drums and bass), ``breakdown``
where it does not, ``build`` where it rises into one. A chorus sung over no
beat is a chorus whose role is a breakdown. Read roles through :func:`role`,
which also gives a section with no ``role`` (an older analysis, a person's
annotation) a sensible one.

**Boundaries** sit on the track's own phrase grid: 4-bar lines at the offset
the drums and bass change on most (a song's phrase can start a bar after the
grid's bar 1, as Club Can't Handle Me's do: 25, 41, 57, 89). Sung pickups that
lead into a phrase by a bar count for the line they lead into.

Everything here is a heuristic on per-bar levels and words, labelled as one:
no section was checked against a person's marking (BLOCKERS.md).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: The phrase labels, as a DJ names them (rekordbox's Intro, Verse, Chorus,
#: Bridge, Up, Down, Outro, plus the club sections).
PHRASE_LABELS: tuple[str, ...] = (
    "intro", "verse", "chorus", "bridge", "build", "drop", "breakdown", "outro")
#: The energy roles the mixing rules read (djai.analysis.SECTION_LABELS).
ROLES: tuple[str, ...] = ("intro", "build", "drop", "breakdown", "outro")
#: A section with no ``role`` gets this one from its label.
DEFAULT_ROLE: dict[str, str] = {"verse": "drop", "chorus": "drop", "bridge": "breakdown"}
#: Written on every section this module makes; a new version re-measures.
SOURCE: str = "stems/1"

#: A stem is present in a bar from this far under its own loud bars (the
#: 90th percentile), fully present from PRESENT_FULL_DB under them.
PRESENT_FLOOR_DB: float = 18.0
PRESENT_FULL_DB: float = 6.0
#: Bars each side a change is judged over: half an 8-bar phrase, and a whole
#: one for the words.
WINDOW_BARS: int = 4
HOOK_WINDOW_BARS: int = 8
#: Shortest section, in bars; the last may be as short as END_MIN_BARS (a
#: short outro is real).
MIN_BARS: int = 4
END_MIN_BARS: int = 2
#: What each kind of change adds to a line's strength, the beat (drums and
#: bass, averaged) counting fully.
W_VOCAL: float = 0.5
W_HOOK: float = 0.6
W_OTHER: float = 0.25
W_LEVEL: float = 0.25
#: A grid line becomes a boundary at this change strength (0..1).
BOUNDARY_MIN: float = 0.28
#: Section tests, as shares of its bars (or 0..1 presences).
SUNG_MIN: float = 0.4
BEAT_MIN: float = 0.5
#: Without trusted words: a sung section is a chorus when the median of its
#: bars' melody-repeat flags (hook_from_chroma, 0 or 1) reaches this.
HOOK_MIN: float = 0.55
#: A build: drums rise by this much (presence, second half over first) or the
#: level by this many dB per bar, into a section with the beat.
RISE_PRESENCE: float = 0.25
RISE_DB_PER_BAR: float = 0.25
#: Words: a line counts as sung again only this many bars away or more (so a
#: line is never matched against itself, or the next bar's half of it).
REPEAT_MIN_BARS: int = 6
#: Without trusted words: a bar's 4-bar window of vocal chroma repeats when
#: some window this far away is at least this similar (cosine).
CHROMA_REPEAT_MIN_BARS: int = 8
CHROMA_REPEAT_SIM: float = 0.92


def role(section: dict) -> str:
    """The section's energy role: its own ``role``, or one from its label."""
    r = section.get("role")
    if r in ROLES:
        return r
    label = section.get("label")
    return DEFAULT_ROLE.get(label, label if label in ROLES else "breakdown")


def drop_entries(sections: list[dict]) -> list[dict]:
    """The sections where a drop begins: a ``drop`` role after anything that
    is not one. A pop song's verse and the chorus after it both carry the
    full beat (both drops); only the verse is where the beat came back in,
    so only it is a drop moment to line up on or land on."""
    out, prev = [], None
    for s in sorted(sections or [], key=lambda s: float(s["start_bar"])):
        continues = (prev is not None and role(prev) == "drop"
                     and float(prev["end_bar"]) >= float(s["start_bar"]) - 1e-6)
        if role(s) == "drop" and not continues:
            out.append(s)
        prev = s
    return out


@dataclass
class BarFeatures:
    """Per bar, index ``i`` is bar ``i + bar0``. Presences are 0..1."""

    bar0: int
    drums: np.ndarray
    bass: np.ndarray
    other: np.ndarray
    vocal: np.ndarray
    #: 0..1 how much of the bar's sung line comes back elsewhere; NaN where
    #: nothing is known (no words in the bar, or no lyric evidence at all).
    hook: np.ndarray
    #: The whole mix's level per bar, dB.
    level: np.ndarray
    notes: list[str] = field(default_factory=list)
    #: Per bar, 0..1, how much of the line sung there comes back elsewhere
    #: (:func:`line_repeat`, unsmoothed); None without trusted words.
    lines: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.drums.size)


def presence(db: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    """0..1 per bar: how present a stem is against its own loud bars (the
    given percentile of its audible bars). The bass is judged against its
    median: a few booming 808 or drop bars otherwise set a reference the
    ordinary bassline never reaches (Yeah, Umbrella)."""
    db = np.asarray(db, dtype=np.float64)
    if db.size == 0:
        return db
    audible = db[db > db.max() - 60.0]
    ref = float(np.percentile(audible, percentile)) if audible.size else float(db.max())
    return np.clip((db - (ref - PRESENT_FLOOR_DB)) / (PRESENT_FLOOR_DB - PRESENT_FULL_DB), 0.0, 1.0)


# --- lyric repetition -----------------------------------------------------------


_WORD = re.compile(r"[^a-z0-9]+")
#: Words too common to say a line came back ("you know I know" is not a
#: chorus because "I" and "you" recur).
_COMMON = frozenset(
    "a an and are as at be but by do for from i im in is it its me my no not of oh on or "
    "so that the this to up we yeah you your hey uh ooh".split())


def _norm(word: str) -> str:
    """A light stem, so a transcription that hears "handling" once and
    "handle" the next time, or "can't" for "ain't", still matches."""
    w = _WORD.sub("", word.lower().replace("ain't", "cant"))
    for suffix in ("ing", "in", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


#: A sung line comes back when this much of it (its telling words, against
#: the larger line's) is sung together somewhere at least REPEAT_MIN_BARS
#: away. Measured: Club Can't Handle Me's verse lines share 0.2-0.4 with
#: some other line by chance, its chorus lines 1.0; Yeah's chorus lines,
#: heard a little differently each time by the transcription ("Johnny got
#: down on me" / "shorty got down low"), 0.43-0.75.
LINE_REPEAT_MIN: float = 0.45
#: A section is a chorus when at least this share of its sung lines come
#: back. Line by line, not by the bars around them: Me And My Broken Heart's
#: verses each carry one refrain line ("how do we call this love"), which
#: must not make the verse a chorus.
CHORUS_LINES_MIN: float = 0.5


def line_repeat(words: list[dict], bar_starts_s: np.ndarray) -> np.ndarray:
    """Per bar, 0..1, how much of the line sung across it (this bar and the
    next: a line spans about two) is sung again together at least
    :data:`REPEAT_MIN_BARS` away -- the best overlap of its telling words
    with any other two-bar line's, against the larger. NaN where fewer than
    two telling words are sung. One shared word is chance (a song's title
    word is everywhere), so it needs two."""
    starts = np.asarray(bar_starts_s, dtype=np.float64)
    n = max(0, starts.size - 1)
    tokens: list[list[str]] = [[] for _ in range(n)]
    for w in words or []:
        i = int(np.searchsorted(starts, float(w.get("s", 0.0)), side="right")) - 1
        token = _norm(str(w.get("w", "")))
        if 0 <= i < n and token and token not in _COMMON:
            tokens[i].append(token)
    bags = [set(tokens[i]) | (set(tokens[i + 1]) if i + 1 < n else set()) for i in range(n)]
    raw = np.full(n, np.nan)
    for i in range(n):
        if len(bags[i]) < 2:
            continue
        best = 0.0
        for j in range(n):
            if abs(j - i) < REPEAT_MIN_BARS or len(bags[j]) < 2:
                continue
            shared = len(bags[i] & bags[j])
            if shared >= 2:
                best = max(best, shared / max(len(bags[i]), len(bags[j])))
        raw[i] = best
    return raw


def chorus_share(f: "BarFeatures", a: int, b: int) -> float:
    """Share of section ``[a, b)``'s sung lines that come back
    (:data:`LINE_REPEAT_MIN`); NaN without words or with under two lines."""
    if f.lines is None:
        return float("nan")
    seg = f.lines[a:b]
    seg = seg[np.isfinite(seg)]
    if seg.size < 2:
        return float("nan")
    return float(np.mean(seg >= LINE_REPEAT_MIN))



def hook_from_chroma(chroma_bars: np.ndarray, vocal: np.ndarray) -> np.ndarray:
    """Without trusted words: per sung bar, 1 when the 4-bar run of the vocal
    melody's chroma starting there comes back at least
    :data:`CHROMA_REPEAT_MIN_BARS` away, else 0; NaN off the voice. The
    standard self-similarity test for a chorus, on the vocals stem alone."""
    n = vocal.size
    out = np.full(n, np.nan)
    if chroma_bars.shape[1] < n or n < WINDOW_BARS:
        return out
    c = chroma_bars[:, :n].T
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    win = np.array([c[i:i + WINDOW_BARS].ravel() for i in range(n - WINDOW_BARS + 1)])
    win = win / (np.linalg.norm(win, axis=1, keepdims=True) + 1e-9)
    sim = win @ win.T
    for i in range(win.shape[0]):
        if vocal[i] < 0.5:
            continue
        far = [j for j in range(win.shape[0]) if abs(j - i) >= CHROMA_REPEAT_MIN_BARS]
        out[i] = 1.0 if far and float(sim[i, far].max()) >= CHROMA_REPEAT_SIM else 0.0
    return out


# --- finding sections (pure) --------------------------------------------------------


def _mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float("nan")


def change_strength(f: BarFeatures) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(all, beat, sound)``: per bar ``i``, 0..1, how different the
    :data:`WINDOW_BARS` bars from ``i`` are from those before it -- over every
    feature; over the drums and bass alone (what the phrase grid is read
    from: drums and bass change on the phrase line, a singer may lead in);
    and over everything but the words."""
    n = f.n
    c_all, c_beat, c_sound = np.zeros(n), np.zeros(n), np.zeros(n)

    def diff(x: np.ndarray, i: int) -> float:
        # A section change is a step that stays: it shows half a phrase each
        # side and a whole phrase each side alike. A stop -- the bass out for
        # two bars inside a verse -- is a dip that comes back, and fades over
        # the longer span, so the smaller of the two is the change.
        out = []
        for w in (WINDOW_BARS, 2 * WINDOW_BARS):
            a, b = x[max(0, i - w):i], x[i:min(n, i + w)]
            out.append(abs(float(b.mean()) - float(a.mean())))
        return min(out)

    for i in range(1, n):
        beat = (diff(f.drums, i) + diff(f.bass, i)) / 2.0
        vocal = diff(f.vocal, i)
        other = diff(f.other, i)
        level = min(1.0, diff(f.level, i) / 12.0)
        # Words change more slowly than sound: a chorus takes a line or two to
        # be heard as one, so they are compared over a whole phrase each side.
        ha = _mean(f.hook[max(0, i - HOOK_WINDOW_BARS):i])
        hb = _mean(f.hook[i:min(n, i + HOOK_WINDOW_BARS)])
        hook = abs(hb - ha) if math.isfinite(ha) and math.isfinite(hb) else 0.0
        # On a fixed scale, not averaged: the beat coming in or out is a
        # section change on its own; so is a voice entering, or the words
        # turning to the hook over the same beat (verse to chorus).
        sound = beat + W_VOCAL * vocal + W_OTHER * other + W_LEVEL * level
        # Not clipped here: clipped, a strong change would plateau over
        # several bars and its peak (where the change is) would be lost.
        c_all[i] = sound + W_HOOK * hook
        c_sound[i] = sound
        c_beat[i] = beat
    return c_all, c_beat, c_sound


def _peaks(c: np.ndarray) -> list[int]:
    """Local maxima of ``c``; a flat top counts once, at its middle."""
    n, out, i = c.size, [], 1
    while i < n:
        if c[i] > c[i - 1]:
            j = i
            while j + 1 < n and c[j + 1] == c[i]:
                j += 1
            if j + 1 >= n or c[j + 1] < c[i]:
                out.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    return out


def phrase_offset(c_beat: np.ndarray, c_all: np.ndarray, bar0: int) -> tuple[int, int]:
    """``(offset4, offset8)``: the 4-bar and 8-bar line offsets, as bar
    numbers mod 4 and mod 8, the drums and bass change on most (every
    feature when they hardly change at all)."""
    c = c_beat if float(c_beat.sum()) >= 1.0 else c_all
    # Peaks only: a change ramps up over the window either side of it, so
    # summing every bar would score the bar before a line the same as the
    # line itself.
    peaks = [i for i in range(1, c.size)
             if c[i] >= 0.2 and c[i] > c[i - 1] and (i + 1 >= c.size or c[i] >= c[i + 1])]
    if not peaks:
        return 0, 0
    w = np.array([c[i] for i in peaks])
    bars = np.array(peaks) + bar0
    score4 = [float(w[(bars - o) % 4 == 0].sum()) for o in range(4)]
    o4 = int(np.argmax(score4))
    o8 = max((o4, o4 + 4), key=lambda o: (float(w[(bars - o) % 8 == 0].sum()), -o))
    return o4, o8


#: Sections run 8 or 16 bars (MusicRadar: "sections are eight bars long, but
#: four- and 16-bar sections aren't unusual"). One longer than this means
#: boundaries were missed where the beat never changes and the words give
#: no evidence (Hips Don't Lie read as one 89-bar chorus; Yeah's last chorus
#: sat behind ten bars of untranscribed shouts): it is cut at its strongest
#: 8-bar line -- the one nearest its middle when nothing changes at all --
#: and each part is labelled on its own.
LONG_BARS: int = 24


def boundaries(f: BarFeatures) -> list[int]:
    """Bar indices (0-based, into the features) where sections start, 0 first."""
    n = f.n
    c_all, c_beat, c_sound = change_strength(f)
    o4, o8 = phrase_offset(c_beat, c_all, f.bar0)
    edges = _strong_lines(f, c_all, c_sound, o4, o8)
    # Too long a section: cut it at its strongest 8-bar line, again and again.
    while True:
        bounds = edges + [n]
        cut = None
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a <= LONG_BARS:
                continue
            lines = [i for i in range(a + 8, b - 7) if (i + f.bar0 - o8) % 8 == 0]
            if lines:
                mid = (a + b) / 2.0
                cut = max(lines, key=lambda i: (
                    round(min(1.0, float(max(c_all[max(0, i - 1):min(n, i + 2)]))), 3),
                    -abs(i - mid)))
                break
        if cut is None:
            return edges
        edges = sorted(edges + [cut])


def _strong_lines(f: BarFeatures, c_all: np.ndarray, c_sound: np.ndarray,
                  o4: int, o8: int) -> list[int]:
    """The phrase lines whose change is strong enough to start a section.

    Each change counts once, at its peak, for the 4-bar line nearest it: a
    peak a bar either side of a line is that line's (a sung pickup leads in,
    a fill or a late kick lands a bar after); two bars off, it counts less.
    """
    n = f.n
    best: dict[int, float] = {}

    def give(p: int, strength: float, eight_only: bool) -> None:
        d = (p + f.bar0 - o4) % 4
        line = p - d if d <= 2 else p + (4 - d)
        if not 0 < line < n:
            return
        on8 = (line + f.bar0 - o8) % 8 == 0
        if eight_only and not on8:
            return
        s = min(1.0, strength) * (1.0 if min(d, 4 - d) <= 1 else 0.7)
        if not on8:
            s *= 0.85
        best[line] = max(best.get(line, 0.0), s)

    # A change in the sound itself (the beat, a voice) may start a section on
    # any 4-bar line. Words alone turn verse to chorus only on an 8-bar line
    # -- verses and choruses run 8 or 16 bars -- or a hook line spilling over
    # an edge would cut a section every 4 bars.
    for p in _peaks(c_sound):
        give(p, float(c_sound[p]), eight_only=False)
    for p in _peaks(c_all):
        give(p, float(c_all[p]), eight_only=True)
    cands = [(s, i) for i, s in best.items() if s >= BOUNDARY_MIN]
    chosen: list[int] = []
    for s, i in sorted(cands, reverse=True):
        if i < MIN_BARS or n - i < END_MIN_BARS:
            continue
        if all(abs(i - j) >= MIN_BARS for j in chosen):
            chosen.append(i)
    return [0] + sorted(chosen)


@dataclass
class _Seg:
    a: int
    b: int
    drums: float
    bass: float
    vocal: float
    hook: float
    rise: bool = False

    @property
    def beat(self) -> bool:
        # The drums are the beat: a breakdown is where "the drums drop out"
        # (MusicRadar). A bass that lives in a synth the separation files
        # under "other" (Animals' drop) must not read as no beat.
        return self.drums >= BEAT_MIN

    @property
    def sung(self) -> bool:
        return self.vocal >= SUNG_MIN


def _segments(f: BarFeatures, edges: list[int]) -> list[_Seg]:
    segs = []
    bounds = edges + [f.n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        sl = slice(a, b)
        sung = f.vocal[sl] >= 0.5
        # The median, so a hook line bleeding in at an edge (a pickup into
        # the chorus after a verse) does not turn the verse into a chorus.
        h = f.hook[sl][sung] if sung.any() else np.array([])
        h = h[np.isfinite(h)]
        hook = float(np.median(h)) if h.size else float("nan")
        segs.append(_Seg(a, b, float(f.drums[sl].mean()), float(f.bass[sl].mean()),
                         float(f.vocal[sl].mean()), hook))
    for k, s in enumerate(segs):
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        if nxt is None or not nxt.beat or s.beat:
            continue
        half = max(1, (s.b - s.a) // 2)
        drums_up = float(f.drums[s.b - half:s.b].mean() - f.drums[s.a:s.b - half].mean())
        lv = f.level[s.a:s.b]
        slope = float(np.polyfit(np.arange(lv.size), lv, 1)[0]) if lv.size > 1 else 0.0
        s.rise = drums_up >= RISE_PRESENCE or slope >= RISE_DB_PER_BAR
    return segs


#: Verses and choruses run 8 or 16 bars. A sung stretch shorter than this
#: between two others is a stop or a fill inside one (Club Can't Handle Me's
#: verse drops its bass for two bars at 33), not a section of its own.
SUNG_MIN_BARS: int = 8


def _merge_short_sung(f: BarFeatures, segs: list[_Seg]) -> list[_Seg]:
    """Fold each interior sung segment under :data:`SUNG_MIN_BARS` into the
    neighbour with the same beat (the earlier one first), and re-measure."""
    edges = [s.a for s in segs]
    changed = True
    while changed and len(edges) > 1:
        changed = False
        cur = _segments(f, edges)
        for k in range(1, len(cur) - 1):
            s = cur[k]
            if not s.sung or s.b - s.a >= SUNG_MIN_BARS:
                continue
            prev, nxt = cur[k - 1], cur[k + 1]
            if prev.beat == s.beat or nxt.beat != s.beat:
                edges.remove(s.a)          # into the one before
            else:
                edges.remove(nxt.a)        # into the one after
            changed = True
            break
    return _segments(f, edges)


def _split_builds(f: BarFeatures, segs: list[_Seg]) -> list[_Seg]:
    """A rising segment longer than 8 bars is usually a breakdown that turns
    into a build: cut it at the first 4-bar line from which the drums come
    back (quiet before, at least RISE_PRESENCE after), so the breakdown and
    the build each get their own section."""
    edges = [s.a for s in segs]
    for s in segs:
        if not s.rise or s.b - s.a <= 8:
            continue
        for line in range(s.a + 4, s.b - 3, 4):
            if (float(f.drums[s.a:line].mean()) < 0.15
                    and float(f.drums[line:s.b].mean()) >= RISE_PRESENCE):
                edges.append(line)
                break
    return _segments(f, sorted(set(edges)))


def find_sections(f: BarFeatures) -> list[dict]:
    """Sections from per-bar features: ``{"label", "role", "start_bar",
    "end_bar", "beat", "sung", "source"}``, bars in the grid's numbering.
    Pure. See the module docstring for what each label means."""
    if f.n < 2 * MIN_BARS:
        return []
    segs = _split_builds(f, _merge_short_sung(f, _segments(f, boundaries(f))))
    any_sung = any(s.sung for s in segs)
    labels: list[str] = []
    for k, s in enumerate(segs):
        first, last = k == 0, k == len(segs) - 1
        if not s.sung and (first or last) and (any_sung or len(segs) >= 3):
            labels.append("intro" if first else "outro")
        elif s.sung:
            # The chorus is the section that comes back: most of its sung
            # lines are sung again elsewhere (with words), else most of its
            # sung melody recurs.
            again = chorus_share(f, s.a, s.b)
            if math.isfinite(again):
                hooked = again >= CHORUS_LINES_MIN
            else:
                hooked = math.isfinite(s.hook) and s.hook >= HOOK_MIN
            labels.append("chorus" if hooked else "verse")
        elif s.beat:
            labels.append("drop")
        elif s.rise:
            labels.append("build")
        else:
            labels.append("breakdown")
    out: list[dict] = []
    for s, lab in zip(segs, labels):
        if lab in ("intro", "outro"):
            r = lab
        elif s.beat:
            r = "drop"
        elif s.rise:
            r = "build"
        else:
            r = "breakdown"
        if (out and out[-1]["label"] == lab and out[-1]["role"] == r
                and s.b + f.bar0 - out[-1]["start_bar"] <= LONG_BARS):
            out[-1]["end_bar"] = s.b + f.bar0
            continue
        out.append({"label": lab, "role": r, "start_bar": s.a + f.bar0, "end_bar": s.b + f.bar0,
                    "beat": bool(s.beat), "sung": bool(s.sung), "source": SOURCE})
    # A bridge: new words, once, after the second chorus and before a later
    # one -- the last such verse (verse, chorus, verse, chorus, BRIDGE, chorus).
    choruses = [k for k, s in enumerate(out) if s["label"] == "chorus"]
    if len(choruses) >= 3:
        late = [k for k in range(choruses[1] + 1, choruses[-1]) if out[k]["label"] == "verse"]
        if late:
            out[late[-1]]["label"] = "bridge"
    return out


# --- reading the stems (offline I/O) --------------------------------------------------


def needs_stem_sections(ta, cache_dir: Path) -> bool:
    """Stems on disk, the structure not a person's, and the sections not
    already made by this version of :func:`find_sections`."""
    from djai import stems

    if getattr(ta, "structure_manually_corrected", False):
        return False
    if stems.cached(ta.track_id, Path(cache_dir)) is None:
        return False
    secs = getattr(ta, "sections", None) or []
    return not secs or any(s.get("source") != SOURCE for s in secs)


def bar_features(ta, cache_dir: Path) -> BarFeatures | None:
    """Per-bar stem levels, vocals and lyric repetition for ``ta``. OFFLINE:
    decodes the four stems. None without stems."""
    import soundfile as sf

    from djai import analysis, stems

    cache_dir = Path(cache_dir)
    if stems.cached(ta.track_id, cache_dir) is None:
        return None
    starts, bar0 = analysis._bar_starts(ta)
    folder = stems.stems_dir(ta.track_id, cache_dir)
    db: dict[str, np.ndarray] = {}
    mix_power = None
    vocal_mono, sr_v = None, 0
    for name in stems.STEM_NAMES:
        data, sr = sf.read(str(folder / f"{name}.flac"), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        del data
        edges = np.clip(np.round(starts * sr).astype(np.int64), 0, mono.size)
        power = np.array([float(np.mean(np.square(mono[a:b], dtype=np.float64))) if b > a else 0.0
                          for a, b in zip(edges[:-1], edges[1:])])
        db[name] = 10.0 * np.log10(power + 1e-12)
        mix_power = power if mix_power is None else mix_power[:power.size] + power[:mix_power.size]
        if name == "vocals":
            vocal_mono, sr_v = mono, sr
    n = min(v.size for v in db.values())
    level = 10.0 * np.log10(mix_power[:n] + 1e-12)

    vocal = np.zeros(n)
    for a, b in getattr(ta, "vocal_bars", None) or []:
        vocal[max(0, a - bar0):max(0, min(n, b - bar0))] = 1.0
    notes = []
    if getattr(ta, "vocal_source", "") != "stem":
        vocal = presence(db["vocals"][:n])
        notes.append("vocals from the stem level (vocal bars not measured from stems)")

    words = stems.words(ta.track_id, cache_dir)
    lines = None
    if words:
        lines = line_repeat(words, starts[:n + 1])[:n]
        lines[vocal < 0.5] = np.nan
        # Where sections change, by the same test the labels use: does each
        # sung line come back (1) or not (0)?
        hook = np.where(np.isfinite(lines), (lines >= LINE_REPEAT_MIN).astype(float), np.nan)
    else:
        notes.append("no trusted words: choruses from the vocal melody's repetition")
        import librosa

        hop = 2048
        chroma = librosa.feature.chroma_stft(y=vocal_mono, sr=sr_v, hop_length=hop)
        frames = np.clip(librosa.time_to_frames(starts[:n + 1], sr=sr_v, hop_length=hop),
                         0, chroma.shape[1] - 1)
        per_bar = np.stack([chroma[:, a:b].mean(axis=1) if b > a else chroma[:, min(a, chroma.shape[1] - 1)]
                            for a, b in zip(frames[:-1], frames[1:])], axis=1)
        hook = hook_from_chroma(per_bar, vocal)
    return BarFeatures(
        bar0=int(bar0), drums=presence(db["drums"][:n]), bass=presence(db["bass"][:n], 50.0),
        other=presence(db["other"][:n]), vocal=vocal, hook=hook[:n], level=level, notes=notes,
        lines=lines,
    )


def apply_stem_sections(ta, cache_dir: Path) -> bool:
    """Re-find ``ta``'s sections from its stems and words. In place.

    OFFLINE. False, and nothing changed, without stems, for a person's
    structure, or when nothing could be found (the old sections stand).
    """
    from djai import understanding

    if getattr(ta, "structure_manually_corrected", False):
        return False
    f = bar_features(ta, cache_dir)
    if f is None:
        return False
    found = find_sections(f)
    if not found:
        return False
    ta.sections = found
    understanding.derive(ta)
    return True
