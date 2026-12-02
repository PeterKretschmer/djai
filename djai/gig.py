"""What a song is to a crowd, and what tonight's gig allows.

THREADING CONTEXT: control threads only (REPL, UI server, autopilot tick).
Pure functions over small dicts; nothing here touches the engine.

Two things live here:

* **Tags** -- what the audio cannot say about a track: that the room knows it
  (``hit``), that it is one of the night's big moments (``anthem``), that it
  has explicit lyrics, its era and its genre block, and a 0-5 rating. Kept in
  ``<cache>/library/tags.json`` by track id, apart from the analysis sidecars,
  so a re-analysis never loses them. Set by hand (``djai tag``), or seeded from
  a Rekordbox export's Genre, Year and Rating without overwriting a hand tag.
* **The gig** -- a JSON file for one night: which tracks the autopilot may
  choose from (a crate, by playlist and/or by song), the songs that must play,
  the songs that must not, and whether the night is clean. It only limits the
  *autonomous* pick. A song the operator asks for still plays, with a warning
  when the gig says no: the operator is the DJ.

Scoring is a handful of terms on the selector's own scale (see
:func:`score`). Familiar songs earn a little, more when the floor is thinning
(:mod:`djai.crowd`). Anthems are held back until the set peaks. A genre block
or an era carries on until something better breaks it. Must-plays earn more
as the night runs out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from djai.analysis import TrackAnalysis

TAGS_FILE = "library/tags.json"

#: Familiar songs: a hit is fully familiar, a rating counts for up to this much.
RATING_FAMILIARITY: float = 0.8
#: Weight of familiarity, before the crowd multiplier. About a third of a key
#: relation: it breaks ties between mixable tracks, it does not make an
#: unmixable one mixable.
W_FAMILIAR: float = 0.8
#: An anthem at the peak earns this; before the peak it costs the same, so it
#: is kept for the moment it is for. An opener never reaches a peak, so an
#: opener never plays the headliner's records.
W_ANTHEM: float = 1.5
#: Intensity the set's target has to reach to count as its peak.
PEAK_TARGET: float = 0.75
#: Same genre block as the playing track: a block carries on until a better
#: pick breaks it. Same era earns less.
W_BLOCK: float = 0.6
W_ERA: float = 0.3
#: A must-play earns this at the start of the night and twice it at the end.
W_MUST: float = 1.5


# --- tags ---------------------------------------------------------------------


@dataclass(frozen=True)
class Tags:
    hit: bool = False
    anthem: bool = False
    explicit: bool = False
    era: str = ""
    block: str = ""
    rating: int = 0
    #: Where the tags came from: "hand" or "rekordbox". A hand tag is never
    #: overwritten by an import.
    source: str = "hand"

    @property
    def familiarity(self) -> float:
        """0..1: how well a room is likely to know it."""
        if self.hit or self.anthem:
            return 1.0
        return RATING_FAMILIARITY * max(0, min(5, self.rating)) / 5.0

    def describe(self) -> str:
        words = [w for w in ("hit", "anthem", "explicit") if getattr(self, w)]
        if self.era:
            words.append(f"era={self.era}")
        if self.block:
            words.append(f"block={self.block}")
        if self.rating:
            words.append(f"rating={self.rating}")
        return " ".join(words) or "no tags"

    @property
    def empty(self) -> bool:
        return self.describe() == "no tags"


def tags_path(cache_dir) -> Path:
    return Path(cache_dir) / TAGS_FILE


def load_tags(cache_dir) -> dict[str, Tags]:
    """Every track's tags by track id. A missing or broken file is no tags."""
    try:
        data = json.loads(tags_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    known = {f.name for f in fields(Tags)}
    out: dict[str, Tags] = {}
    for tid, raw in (data.items() if isinstance(data, dict) else ()):
        if isinstance(raw, dict):
            try:
                out[str(tid)] = Tags(**{k: v for k, v in raw.items() if k in known})
            except TypeError:
                continue
    return out


def save_tags(cache_dir, tags: dict[str, Tags]) -> Path:
    path = tags_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {tid: asdict(t) for tid, t in sorted(tags.items()) if not t.empty}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def parse_changes(words: list[str]) -> dict:
    """``hit -explicit era=2000s block=reggaeton rating=4 clear`` -> changes.

    A bare flag sets it, ``-flag`` (or ``no-flag``) clears it, ``key=`` with
    nothing clears a field, and ``clear`` clears everything. Raises
    ValueError with the word it could not read.
    """
    changes: dict = {}
    for word in words:
        w = word.strip().lower()
        if not w:
            continue
        if w == "clear":
            changes.update(hit=False, anthem=False, explicit=False, era="", block="", rating=0)
            continue
        if "=" in w:
            key, _, value = w.partition("=")
            if key in ("era", "block"):
                changes[key] = value.strip()
                continue
            if key == "rating":
                try:
                    rating = int(value or 0)
                except ValueError:
                    raise ValueError(f"rating takes 0-5, not {value!r}") from None
                if not 0 <= rating <= 5:
                    raise ValueError(f"rating takes 0-5, not {rating}")
                changes["rating"] = rating
                continue
            raise ValueError(f"unknown tag field {key!r}: use era=, block= or rating=")
        flag = w.removeprefix("-").removeprefix("no-")
        if flag == "clean":          # "clean" is the opposite of explicit
            changes["explicit"] = w != flag
            continue
        if flag in ("hit", "anthem", "explicit"):
            changes[flag] = w == flag
            continue
        raise ValueError(f"unknown tag {word!r}: use hit, anthem, explicit, clean, "
                         "era=, block=, rating= or clear")
    return changes


def apply_changes(tags: dict[str, Tags], track_id: str, changes: dict,
                  source: str = "hand") -> Tags:
    """Apply ``changes`` to one track's tags in ``tags`` and return the result.

    An import (``source`` other than "hand") fills only what a hand has not
    set: it never overwrites a hand tag.
    """
    now = tags.get(track_id, Tags())
    if source != "hand" and now.source == "hand" and not now.empty:
        return now
    new = replace(now, **changes, source=source)
    tags[track_id] = new
    return new


def rekordbox_changes(genre: str | None, year: str | None, rating: str | None) -> dict:
    """Tags from a Rekordbox COLLECTION entry: Genre, Year, Rating (0-255)."""
    changes: dict = {}
    if genre and genre.strip() and genre.strip().lower() not in ("music", "other", "unknown"):
        changes["block"] = genre.strip().lower()
    try:
        y = int(str(year or "").strip()[:4])
    except ValueError:
        y = 0
    if 1900 < y < 2100:
        changes["era"] = f"{y // 10 * 10}s"
    try:
        stars = round(int(rating or 0) / 51)
    except ValueError:
        stars = 0
    if stars:
        changes["rating"] = max(0, min(5, stars))
    return changes


# --- the gig ------------------------------------------------------------------


@dataclass
class Gig:
    name: str = ""
    #: Track ids the autopilot may choose from; None means the whole crate.
    crate_ids: frozenset[str] | None = None
    #: Must-play track ids, in the order the file gave them.
    must: tuple[str, ...] = ()
    never: frozenset[str] = frozenset()
    #: A clean night: tracks tagged explicit are not chosen.
    clean: bool = False
    #: Lines from the file that named no track, or more than one, said out loud.
    unresolved: list[str] = field(default_factory=list)

    def excluded(self, crate: list[TrackAnalysis], tags: dict[str, Tags]) -> set[str]:
        """Track ids the autopilot must not choose tonight.

        Do-not-play always wins. A must-play is never excluded by the crate
        or by a clean night: naming it in the file is the operator saying so
        (a file can't list one song as both; :func:`load_gig` refuses it).
        """
        out: set[str] = set()
        for t in crate:
            tid = t.track_id
            if self.crate_ids is not None and tid not in self.crate_ids:
                out.add(tid)
            elif self.clean and tags.get(tid, Tags()).explicit:
                out.add(tid)
        return (out - set(self.must)) | set(self.never)

    def objection(self, track: TrackAnalysis, tags: dict[str, Tags]) -> str:
        """Why tonight's gig would not choose ``track``, or "" when it would."""
        tid = track.track_id
        if tid in self.never:
            return "on tonight's do-not-play list"
        if tid in self.must:
            return ""
        if self.clean and tags.get(tid, Tags()).explicit:
            return "tagged explicit, and tonight is clean"
        if self.crate_ids is not None and tid not in self.crate_ids:
            return "not in tonight's crate"
        return ""

    def describe(self, played: set[str], crate_size: int) -> str:
        left = [m for m in self.must if m not in played]
        scope = (f"{len(self.crate_ids)} of {crate_size} tracks"
                 if self.crate_ids is not None else f"all {crate_size} tracks")
        return (f"gig {self.name or '(unnamed)'}: {scope}, "
                f"{len(left)} of {len(self.must)} must-play left, "
                f"{len(self.never)} do-not-play" + (", clean" if self.clean else ""))


def _resolve(crate: list[TrackAnalysis], queries, unresolved: list[str], what: str) -> list[str]:
    from djai import songs

    ids: list[str] = []
    for q in queries or []:
        found = songs.lookup(crate, str(q))
        if found.status == "match":
            ids.append(found.track.track_id)
        elif found.status == "ambiguous":
            names = ", ".join(t.title for t in found.tracks)
            unresolved.append(f"{what} {q!r} could be any of: {names}")
        else:
            unresolved.append(f"{what} {q!r} matches no track")
    return list(dict.fromkeys(ids))


def load_gig(path, crate: list[TrackAnalysis], cache_dir) -> Gig:
    """Read a gig file. Raises ValueError with what is wrong with it.

    ``{"name": "Friday main room", "playlist": "Friday" | ["A", "B"],
    "crate": ["song", ...], "must_play": [...], "do_not_play": [...],
    "clean": false}``. Every key is optional. With neither ``playlist`` nor
    ``crate`` the whole crate is allowed. Songs are named as at the prompt
    (fuzzy title and artist), or by track id.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"cannot read gig file {path}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"gig file {path} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"gig file {path} must hold a JSON object")
    known = {"name", "playlist", "crate", "must_play", "do_not_play", "clean"}
    extra = sorted(set(data) - known)
    if extra:
        raise ValueError(f"gig file {path}: unknown key(s) {', '.join(extra)}; "
                         f"known: {', '.join(sorted(known))}")
    unresolved: list[str] = []
    crate_ids: set[str] | None = None
    playlists = data.get("playlist")
    if playlists:
        from djai.library_import import load_playlists

        stored = load_playlists(cache_dir)
        crate_ids = set()
        for name in [playlists] if isinstance(playlists, str) else list(playlists):
            if name in stored:
                crate_ids |= set(stored[name])
            else:
                unresolved.append(f"playlist {name!r} is not imported"
                                  + (f" (have: {', '.join(sorted(stored))})" if stored else ""))
    if data.get("crate"):
        crate_ids = (crate_ids or set()) | set(_resolve(crate, data["crate"], unresolved, "crate"))
    must = _resolve(crate, data.get("must_play"), unresolved, "must-play")
    never = set(_resolve(crate, data.get("do_not_play"), unresolved, "do-not-play"))
    both = [m for m in must if m in never]
    if both:
        by_id = {t.track_id: t.title for t in crate}
        raise ValueError("gig file lists a song as both must-play and do-not-play: "
                         + ", ".join(by_id.get(b, b) for b in both))
    if crate_ids is not None:
        crate_ids |= set(must)
    return Gig(
        name=str(data.get("name") or Path(path).stem),
        crate_ids=frozenset(crate_ids) if crate_ids is not None else None,
        must=tuple(must), never=frozenset(never), clean=bool(data.get("clean", False)),
        unresolved=unresolved,
    )


# --- scoring ------------------------------------------------------------------


def score(track: TrackAnalysis, current: TrackAnalysis | None, ctx: dict,
          peak: bool) -> tuple[float, dict, list[str]]:
    """What tags and the gig add to one candidate: ``(score, terms, penalties)``.

    ``ctx``: ``{"tags": {id: Tags}, "must": set of must-play ids not yet
    played, "urgency": 0..1 how far through the night, "familiar":
    multiplier on familiarity, "block": multiplier on staying in the genre
    block (both from the crowd, :mod:`djai.crowd`)}``. ``peak`` says the set
    is at its peak now.
    """
    tags = ctx.get("tags") or {}
    mine = tags.get(track.track_id, Tags())
    theirs = tags.get(current.track_id, Tags()) if current is not None else Tags()
    total, terms, penalties = 0.0, {}, []
    fam = mine.familiarity
    if fam:
        add = W_FAMILIAR * fam * float(ctx.get("familiar", 1.0))
        total += add
        terms["familiar"] = round(add, 3)
    if mine.anthem:
        if peak:
            total += W_ANTHEM
            terms["anthem"] = W_ANTHEM
        else:
            total -= W_ANTHEM
            penalties.append("anthem held for the peak")
    if mine.block and mine.block == theirs.block:
        add = W_BLOCK * float(ctx.get("block", 1.0))
        total += add
        terms["block"] = round(add, 3)
    if mine.era and mine.era == theirs.era:
        total += W_ERA
        terms["era"] = W_ERA
    if track.track_id in (ctx.get("must") or ()):
        add = W_MUST * (1.0 + max(0.0, min(1.0, float(ctx.get("urgency", 0.0)))))
        total += add
        terms["must_play"] = round(add, 3)
    return total, terms, penalties
