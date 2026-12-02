"""The transition eval harness: `python -m djai eval`.

Renders every pair in an eval file (``eval/pairs.json``) through the live
Session -- the scheduler, autopilot, previews and workers that a set runs,
with no audio device open -- and measures each transition:

* low-end continuity: the lowest rolling low-band level inside the blend
  against the mean of the two tracks' own low band; a dip over
  ``EVAL_LOW_DIP_DB`` lasting ``EVAL_LOW_DIP_MIN_S`` is flagged;
* vocal overlap: milliseconds in which both decks' voices are audible;
* mid-word cuts: a deck's voice path cut (12 dB inside ``EVAL_CUT_WINDOW_S``)
  while its singer is mid-word (deck A) or mid-line (deck B);
* phrase alignment of the blend's start and end, in beats off the nearest
  ``EVAL_PHRASE_BARS`` line or section start (a drop is a section start);
* the transition type used against the one requested;
* run health: dead air, slow callbacks, supervisor resyncs.

Writes one FLAC per pair, ``report.json`` and a listening ``scorecard.md``.
A pair renders in real time by default, because what goes wrong live depends
on workers racing the music; ``--fast`` drops the pacing for quick checks.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from djai import config

#: Seconds of master kept either side of the blend.
PAD_S = 8.0
#: Longest wait for a blend to start, in seconds of music.
LIMIT_S = 240.0
#: A master block quieter than this is silent; 11 in a row (~0.13 s at 512) is
#: dead air, as the soak harnesses count it.
SILENT_PEAK = 1e-4
DEAD_AIR_BLOCKS = 11
#: Near-silence: the master's peak under -40 dBFS for QUIET_MIN_S or more.
QUIET_PEAK = 0.01
QUIET_MIN_S = 1.0


@dataclass
class Pair:
    id: int
    a: str
    b: str
    cue_bar: float
    kinds: list[str] = field(default_factory=list)
    style: str | None = None
    note: str = ""


def load_pairs(path: Path) -> list[Pair]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Pair(**p) for p in data["pairs"]]


# --------------------------------------------------------------------------
# rendering


@dataclass
class Trace:
    """Per-block state of one render, enough to measure it again later."""

    blocksize: int
    started: int  # block the blend started, in the kept audio
    ended: int
    decks: dict  # deck name -> {"track_id", "pos", "gain", "voice", "playing"}
    a_deck: str
    b_deck: str
    style_used: str
    rule: str
    slow_blocks: int
    worst_block_ms: float
    log_events: list[dict]


def _mix_registry():
    """Tag the stem mixes the session makes, so a trace knows which deck is
    playing a mix without vocals. Wraps stems.load_mix for this process."""
    from djai import stems

    tags: dict[int, str] = {}
    if getattr(stems.load_mix, "_eval_tagged", False):
        return stems.load_mix._eval_tags
    original = stems.load_mix

    def load_mix(track, cache_dir, mix, fade=None, *a, **k):
        out = original(track, cache_dir, mix, fade, *a, **k)
        if out is not None:
            tags[id(out)] = (mix, fade)
        return out

    load_mix._eval_tagged = True
    load_mix._eval_tags = tags
    stems.load_mix = load_mix
    return tags


def _has_vocals(track, tags, position: float) -> float:
    """How much of the singer this deck's buffer carries at ``position``:
    1 for a mix with vocals, 0 without, the ramp inside a faded move."""
    from djai import stems

    seen = 0
    while track is not None and seen < 8:
        tag = tags.get(id(track))
        if tag is not None:
            mix, fade = tag
            if "vocals" in stems.MIXES.get(mix, ("vocals",)):
                return 1.0
            if fade is None:
                return 0.0
            start, length = float(fade[0]), max(1.0, float(fade[1]))
            return float(min(1.0, max(0.0, 1.0 - (position - start) / length)))
        track = getattr(track, "source", None)
        seen += 1
    return 1.0


def render_pair(pair: Pair, crate, out_dir: Path, realtime: bool = True,
                cache_dir: Path | None = None):
    """Play one pair through a Session; returns ``(audio, trace)`` or None."""
    import soundfile as sf

    from djai import cli, phrase
    from djai.deck import CHANNELS, SAMPLE_RATE

    def find(name):
        return next((t for t in crate if t.title.startswith(name)), None)

    a, b = find(pair.a), find(pair.b)
    if a is None or b is None:
        raise LookupError(f"pair {pair.id}: no track {pair.a if a is None else pair.b!r}")
    tags = _mix_registry()
    # The session's own cache (stems, stretch copies) must be the crate's:
    # its default is relative to the working directory.
    session = cli.Session([a], log_dir=out_dir / "logs", cache_dir=cache_dir)
    if pair.style:
        session.transition_style = pair.style
    session.start_first_track()
    eng = session.engine
    block = eng.blocksize
    buf = np.zeros((block, CHANNELS), dtype=np.float32)
    for _ in range(4):
        eng.callback(buf, block, None, None)
    live_name = session.live_deck
    eng.deck(live_name).position = phrase.frame_at_bar(a, pair.cue_bar)
    session.crate.append(b)
    session._forced_next = b
    session.cue_next(origin="operator")

    out, rows = [], []
    started = ended = None
    slow = 0
    worst = 0.0
    budget = block / SAMPLE_RATE
    tick = max(1, int(SAMPLE_RATE / block * 0.5))
    wall0, frames0 = time.perf_counter(), eng.frames_played
    names = sorted(eng._decks)
    for i in range(int(LIMIT_S * SAMPLE_RATE / block)):
        t0 = time.perf_counter()
        eng.callback(buf, block, None, None)
        took = time.perf_counter() - t0
        worst = max(worst, took)
        slow += took > budget
        out.append(buf.copy())
        row = {}
        for n in names:
            d = eng._decks[n]
            tr = d.track
            row[n] = (
                tr.analysis.track_id if tr is not None else "",
                float(d.position),
                float(d.gain.cur) * float(d.trim),
                float(d.gain.cur) * float(d.trim) * float(d.eq_mid.cur)
                * (_has_vocals(tr, tags, float(d.position)) if tr is not None else 0.0),
                bool(d.playing),
                float(d.eq_low.cur),
                float(d.filter_pos.cur),
                bool(d.loop_active),
            )
        rows.append(row)
        session.scheduler.tick(eng.frames_played)
        sch = session.scheduler
        while True:
            try:
                c = sch._pre_roll_q.get_nowait()
            except Exception:
                break
            if c is not None and sch._on_pre_roll is not None:
                try:
                    sch._on_pre_roll(c)
                except Exception:
                    pass
        if i % tick == 0:
            session._autopilot_tick()
        # Deck B starts playing when its transition starts; a cut starts and
        # ends inside one callback, so _trans_active alone never shows it.
        if started is None and (eng._trans_active or any(
                d.playing and d.track is not None and d.track.analysis.track_id == b.track_id
                for d in eng._decks.values())):
            started = len(out)
        if started is not None and ended is None and not eng._trans_active:
            ended = len(out)
        if ended is not None and len(out) - ended > PAD_S * SAMPLE_RATE / block:
            break
        if realtime:
            ahead = (eng.frames_played - frames0) / SAMPLE_RATE - (time.perf_counter() - wall0)
            if ahead > 0.02:
                time.sleep(ahead)
    choice = session.last_transition_choice or ("?", "?")
    log_path = session.session_log.path
    session.shutdown()
    if started is None:
        return None
    if ended is None:
        ended = len(out)
    lo = max(0, started - int(PAD_S * SAMPLE_RATE / block))
    audio = np.concatenate(out[lo:])
    rows = rows[lo:]
    decks = {}
    for n in names:
        cols = list(zip(*(r[n] for r in rows)))
        decks[n] = {
            "track_id": [c for c in cols[0]],
            "pos": np.asarray(cols[1], dtype=np.float64),
            "gain": np.asarray(cols[2], dtype=np.float32),
            "voice": np.asarray(cols[3], dtype=np.float32),
            "playing": np.asarray(cols[4], dtype=bool),
            "eq_low": np.asarray(cols[5], dtype=np.float32),
            "filter": np.asarray(cols[6], dtype=np.float32),
            "loop": np.asarray(cols[7], dtype=bool),
        }
    a_deck = next(n for n in names if a.track_id in decks[n]["track_id"])
    b_deck = next((n for n in names if n != a_deck and b.track_id in decks[n]["track_id"]),
                  next(n for n in names if n != a_deck))
    events = []
    try:
        with open(log_path, "rb") as fh:
            for line in fh:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    trace = Trace(
        blocksize=block, started=started - lo, ended=ended - lo, decks=decks,
        a_deck=a_deck, b_deck=b_deck, style_used=str(choice[0]), rule=str(choice[1]),
        slow_blocks=int(slow), worst_block_ms=worst * 1000.0, log_events=events,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_dir / f"{pair.id:02d}.flac"), audio, SAMPLE_RATE, subtype="PCM_24")
    save_trace(out_dir / f"{pair.id:02d}.trace.pkl", trace)
    return audio, trace


def save_trace(path: Path, trace: Trace) -> None:
    import pickle

    with open(path, "wb") as fh:
        pickle.dump(trace, fh)


def load_render(out_dir: Path, pair_id: int):
    """A pair rendered earlier: ``(audio, trace)``, or None."""
    import pickle

    import soundfile as sf

    flac, pkl = out_dir / f"{pair_id:02d}.flac", out_dir / f"{pair_id:02d}.trace.pkl"
    if not flac.exists() or not pkl.exists():
        return None
    audio, _sr = sf.read(str(flac), dtype="float32", always_2d=True)
    with open(pkl, "rb") as fh:
        return audio, pickle.load(fh)


# --------------------------------------------------------------------------
# measuring

_bass_cache: dict[str, float] = {}



def _lowpass(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, config.EVAL_LOW_BAND_HZ, btype="low", fs=sr, output="sos")
    return sosfilt(sos, x)


def _rolling_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Level in dB of ``EVAL_WINDOW_S`` windows at half-window hops."""
    win = max(1, int(config.EVAL_WINDOW_S * sr))
    hop = max(1, win // 2)
    p = x.astype(np.float64) ** 2
    c = np.concatenate([[0.0], np.cumsum(p)])
    starts = np.arange(0, max(1, len(x) - win + 1), hop)
    power = (c[starts + win] - c[starts]) / win
    return 10 * np.log10(power + 1e-12), hop / sr


def track_low_db(analysis) -> float:
    """Mean low-band power of a track as a deck plays it (loudness gain on)."""
    if analysis.track_id in _bass_cache:
        return _bass_cache[analysis.track_id]
    from djai.deck import SAMPLE_RATE, load_track

    mono = load_track(analysis).audio.mean(axis=1)  # as decks play it, gain on
    low = _lowpass(mono, SAMPLE_RATE)
    db = 10 * np.log10(float(np.mean(low ** 2)) + 1e-12)
    _bass_cache[analysis.track_id] = db
    return db


def vocal_activity(track_id: str, cache_dir: Path):
    """``(active, hop_s, sr)``: :func:`djai.stems.vocal_activity`, the
    definition the hand-over rules use too."""
    from djai import stems
    from djai.deck import SAMPLE_RATE

    act = stems.vocal_activity(track_id, cache_dir)
    return None if act is None else (act[0], act[1], SAMPLE_RATE)


def _filter_voice(position: float) -> float:
    """How much of a voice (300 Hz - 3 kHz) a deck's filter knob lets through:
    1 open, 0 once a high-pass is over 3 kHz or a low-pass under 300 Hz,
    log-linear between."""
    from djai.deck import filter_cutoff_hz

    if abs(position) < 1e-3:
        return 1.0
    c = filter_cutoff_hz(position)
    x = float(np.log10(max(c, 1.0) / 300.0))  # 0 at 300 Hz, 1 at 3 kHz
    return float(min(1.0, max(0.0, 1.0 - x if position > 0 else x)))


def _active_at(act, frame: float, sr_deck: int) -> bool:
    if act is None:
        return False
    active, hop_s, _sr = act
    k = int(frame / sr_deck / hop_s)
    return 0 <= k < len(active) and bool(active[k])


def _cuts(voice: np.ndarray, block_s: float, falling: bool) -> list[int]:
    """Blocks where a voice path falls (or rises) 12 dB inside the cut window."""
    db = 20 * np.log10(np.maximum(voice, 1e-6))
    look = max(1, int(round(config.EVAL_CUT_WINDOW_S / block_s)))
    out = []
    for i in range(1, len(db)):
        if falling and db[i] < -18 <= db[i - 1] + 0 and db[max(0, i - look):i].max() >= -6:
            out.append(i)
        if not falling and db[i] >= -6 > db[i - 1] and db[max(0, i - look):i].min() <= -18:
            out.append(i)
    return out


_bass_curve: dict[str, tuple | None] = {}
#: Hop of the bass-stem curve the eval reads, in seconds, and how far under
#: the stem's median a window may sit and still be "the music has bass".
BASS_HOP_S = 0.25
BASS_UNDER_DB = 10.0


def stem_bass_at(analysis, cache_dir: Path, frame: float) -> bool | None:
    """Does the track's own music have bass at ``frame``, by its bass stem in
    :data:`BASS_HOP_S` windows (a per-bar flag misses a half-bar break)?
    None without stems."""
    import soundfile as sf

    from djai.deck import SAMPLE_RATE

    tid = analysis.track_id
    if tid not in _bass_curve:
        path = Path(cache_dir) / "stems" / tid / "bass.flac"
        if not path.exists():
            _bass_curve[tid] = None
        else:
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            m = x.mean(axis=1)
            hop = int(BASS_HOP_S * sr)
            n = len(m) // hop
            db = 10 * np.log10(np.mean(m[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
            loud = db[db > float(np.max(db)) - 40.0] if n else db
            _bass_curve[tid] = (db, float(np.median(loud)) if loud.size else 0.0)
    got = _bass_curve[tid]
    if got is None:
        return None
    db, median = got
    k = int(frame / SAMPLE_RATE / BASS_HOP_S)
    return bool(0 <= k < len(db) and db[k] >= median - BASS_UNDER_DB)


def _beats_off(analysis, frame: float) -> float:
    from djai import phrase

    from djai.cli import Session

    bar = phrase.bar_at_frame(analysis, frame)
    grid = config.EVAL_PHRASE_BARS
    # Phrase and drop boundaries (brief, Phase 4): the 8-bar grid from the
    # first downbeat, the grid the sections are on, every section start and
    # every drop (Session._phrase_lines when it exists).
    lines = [round(bar / grid) * grid] + [float(s["start_bar"]) for s in analysis.sections]
    if hasattr(Session, "_phrase_lines"):
        lines += list(Session._phrase_lines(analysis))
    nearest = min(lines, key=lambda x: abs(bar - x))
    return round((bar - nearest) * 4.0, 2)


#: Styles that drop the floor on purpose before the hand-over (a spin, an
#: echo out, a cut into the drop), and how many bars before the end of the
#: blend that break is theirs.
INTENDED_BREAK_STYLES = frozenset({"echo_out", "backspin", "brake", "loop_roll_out", "drop_swap",
                                   "cut", "reverb_out", "noise_riser", "filter_echo"})
INTENDED_BREAK_BARS = 2.0


def measure(pair: Pair, audio: np.ndarray, trace: Trace, a, b, cache_dir: Path) -> dict:
    from djai import analysis as an, phrase, transition

    armed = [e for e in trace.log_events if e.get("event") == "transition_armed"
             and e.get("track_pair") == [a.title, b.title]]
    mine_style = [str(armed[0].get("transition_style")) if armed else None]
    from djai.deck import SAMPLE_RATE

    sr = SAMPLE_RATE
    bs = trace.blocksize
    block_s = bs / sr
    s0, s1 = trace.started * bs, trace.ended * bs
    mono = audio.mean(axis=1)

    # low end
    low_db, hop_s = _rolling_db(_lowpass(mono, sr), sr)
    win = int(config.EVAL_WINDOW_S / hop_s)
    i0, i1 = int(s0 / sr / hop_s), max(int(s0 / sr / hop_s) + 1, int(s1 / sr / hop_s) - win)
    mix_low = low_db[i0:i1]
    ref = float(np.mean([track_low_db(a), track_low_db(b)]))
    under = mix_low < ref - config.EVAL_LOW_DIP_DB
    # A dip where neither track's own music has bass (analysis.bass_present
    # at each deck's bar) is a gap in the music, not one the mix made; it is
    # reported apart and not flagged.
    da0, db0 = trace.decks[trace.a_deck], trace.decks[trace.b_deck]

    def music_has_bass(k: int) -> bool:
        """The mix made this hole: a playing deck's own music has bass here
        and the mix holds it back -- its fader under transition.FLOOR_GAIN,
        its low EQ under 0.5, or a high-pass over FLOOR_HP_HZ. A hole with
        every deck that has bass fully open is the music's (quiet bass)."""
        from djai.deck import filter_cutoff_hz

        blk = min(len(da0["pos"]) - 1, int((i0 + k) * hop_s * sr / bs + win * hop_s * sr / bs / 2))
        for d, tk in ((da0, a), (db0, b)):
            if not (d["playing"][blk] and d["track_id"][blk] == tk.track_id):
                continue
            fine = stem_bass_at(tk, cache_dir, d["pos"][blk])
            if fine is None:
                got = an.bass_present(tk, int(phrase.bar_at_frame(tk, d["pos"][blk])), 1)
                fine = bool(not got or got[0])
            if not fine:
                continue
            filt = float(d["filter"][blk]) if "filter" in d else 0.0
            held = (d["gain"][blk] < transition.FLOOR_GAIN
                    or ("eq_low" in d and d["eq_low"][blk] < 0.5)
                    or (filt > 0 and filter_cutoff_hz(filt) > transition.FLOOR_HP_HZ))
            if held:
                return True
        return False

    def longest_run(mask) -> float:
        longest = run = 0
        for u in mask:
            run = run + 1 if u else 0
            longest = max(longest, run)
        return (longest + win - 1) * hop_s if longest else 0.0

    made = [bool(u) and music_has_bass(k) for k, u in enumerate(under)]
    # A short exit or drop style breaks the floor on purpose just before the
    # hand-over: the last INTENDED_BREAK_BARS of the blend are its effect.
    style = str(trace.style_used if not mine_style[0] else mine_style[0]).split("+", 1)[0]
    style = style[4:] if style.startswith("gen_") else style
    intended = [False] * len(made)
    if style in INTENDED_BREAK_STYLES:
        bar_s = 4 * 60.0 / max(1.0, b.bpm)
        last = (trace.ended * bs / sr) - INTENDED_BREAK_BARS * bar_s
        for k in range(len(made)):
            if made[k] and (i0 + k) * hop_s >= last:
                made[k], intended[k] = False, True
    dip_s, made_s = longest_run(under), longest_run(made)
    low = {
        "ref_db": round(ref, 1),
        "min_db": round(float(mix_low.min()), 1) if len(mix_low) else None,
        "dip_db": round(ref - float(mix_low.min()), 1) if len(mix_low) else None,
        "longest_dip_s": round(dip_s, 2),
        "longest_mix_hole_s": round(made_s, 2),
        "intended_break_s": round(longest_run(intended), 2),
        "music_gap_only": bool(dip_s >= config.EVAL_LOW_DIP_MIN_S > made_s),
        "flagged": bool(made_s >= config.EVAL_LOW_DIP_MIN_S),
    }

    # voices
    da, db_ = trace.decks[trace.a_deck], trace.decks[trace.b_deck]
    for d in (da, db_):
        if "filter" in d and "voice_raw" not in d:
            d["voice_raw"] = d["voice"]
            d["voice"] = d["voice"] * np.asarray([_filter_voice(f) for f in d["filter"]],
                                                 dtype=np.float32)
    act_a = vocal_activity(a.track_id, cache_dir)
    act_b = vocal_activity(b.track_id, cache_dir)
    aud = config.EVAL_VOCAL_AUDIBLE_GAIN
    both = 0
    for i in range(len(da["pos"])):
        if (da["voice"][i] >= aud and db_["voice"][i] >= aud
                and da["playing"][i] and db_["playing"][i]
                and da["track_id"][i] == a.track_id and db_["track_id"][i] == b.track_id
                and _active_at(act_a, da["pos"][i], sr) and _active_at(act_b, db_["pos"][i], sr)):
            both += 1
    hold = config.EVAL_WORD_HOLD_S * sr
    cuts, rolled = [], 0
    for i in _cuts(da["voice"] * da["playing"], block_s, falling=True):
        if da["track_id"][i] != a.track_id:
            continue
        p = da["pos"][i - 1]
        if _active_at(act_a, p, sr) and _active_at(act_a, p + hold, sr):
            if "loop" in da and da["loop"][max(0, i - 2)]:
                rolled += 1  # a loop roll on a sung word ending: the effect itself
                continue
            cuts.append({"deck": "A", "at_s": round(i * block_s, 2), "track_s": round(p / sr, 2)})
    for i in _cuts(db_["voice"] * db_["playing"], block_s, falling=False):
        if db_["track_id"][i] != b.track_id:
            continue
        p = db_["pos"][i]
        if _active_at(act_b, p, sr) and _active_at(act_b, p - hold, sr):
            cuts.append({"deck": "B", "at_s": round(i * block_s, 2), "track_s": round(p / sr, 2)})
    # The pair's own transition: the session goes on to cue and arm another
    # during the closing pad, so its last choice is not this one.
    mine = [e for e in trace.log_events if e.get("event") == "transition_armed"
            and e.get("track_pair") == [a.title, b.title]]
    used, rule = trace.style_used, trace.rule
    if mine:
        used = str(mine[0].get("transition_style"))
        rule = str(mine[0].get("style_rule", rule))
        after = trace.log_events[trace.log_events.index(mine[0]):]
        nxt = next((k for k, e in enumerate(after[1:], 1) if e.get("event") == "transition_armed"),
                   len(after))
        if any(e.get("event") == "preview_commit" and "revised" in str(e.get("action", ""))
               for e in after[:nxt]):
            used += "+preview"
    layered = used.split("+", 1)[0] in getattr(transition, "VOCAL_LAYER_STYLES", ())

    # phrase alignment
    # Where each playhead is as the blend starts and ends: deck B's entry is
    # where it starts playing, whatever its fader does after.
    b_on = next((i for i in range(len(db_["pos"]))
                 if db_["playing"][i] and db_["track_id"][i] == b.track_id), trace.started)
    end = max(trace.started, min(trace.ended, len(db_["pos"])) - 1)
    phrase_ = {
        "a_start_beats_off": _beats_off(a, da["pos"][trace.started]),
        "b_entry_beats_off": _beats_off(b, db_["pos"][b_on]),
        # A spin or a brake runs deck A backwards or slow at the end: its exit
        # is where it got furthest, the moment the gesture starts.
        "a_exit_beats_off": _beats_off(a, float(np.max(da["pos"][trace.started:end + 1]))
                                       if end >= trace.started else da["pos"][end]),
        "b_end_beats_off": _beats_off(b, db_["pos"][end]),
    }

    # health
    q = np.abs(audio).max(axis=1)
    blocks = q[: len(q) // bs * bs].reshape(-1, bs).max(axis=1) < SILENT_PEAK
    dead = run = 0
    for s in blocks[trace.started:trace.ended]:
        run = run + 1 if s else 0
        dead += run == DEAD_AIR_BLOCKS
    # Near-silence the room hears (pair 20: a 1.9 s gap under -40 dBFS that
    # the digital dead-air count missed), from the blend's start to the end.
    hop = int(0.05 * sr)
    pk = q[trace.started * bs:]
    n_hops = len(pk) // hop
    quiet = (pk[: n_hops * hop].reshape(n_hops, hop).max(axis=1) < QUIET_PEAK) if n_hops else []
    longest_quiet = run = 0
    for s in quiet:
        run = run + 1 if s else 0
        longest_quiet = max(longest_quiet, run)
    kinds = {e.get("kind") or e.get("event") for e in trace.log_events}
    resyncs = sum(1 for e in trace.log_events
                  if (e.get("kind") or e.get("event")) == "drift_resync")
    fallbacks = [e for e in trace.log_events
                 if (e.get("kind") or e.get("event")) in ("style_refused", "style_fallback")]
    return {
        "id": pair.id, "a": a.title, "b": b.title, "kinds": pair.kinds,
        "requested": pair.style, "used": used, "rule": rule,
        "type_matches": pair.style is None or pair.style == used.split("+", 1)[0],
        "style_explained": bool(fallbacks),
        "blend_s": round((trace.ended - trace.started) * block_s, 1),
        "low_end": low,
        "vocal_overlap_ms": round(both * block_s * 1000.0),
        "vocal_layered": layered,
        "mid_word_cuts": cuts,
        "rolled_word_ends": rolled,
        "phrase": phrase_,
        "health": {"dead_air_runs": int(dead), "longest_quiet_s": round(longest_quiet * 0.05, 2),
                   "slow_blocks": trace.slow_blocks,
                   "worst_block_ms": round(trace.worst_block_ms, 1),
                   "resyncs": int(resyncs)},
        "_log_kinds": sorted(k for k in kinds if k),
    }


#: Moves whose point is the gesture, not a smooth blend.
SHOWY = frozenset({"echo_out", "backspin", "brake", "loop_roll_out", "noise_riser", "riser",
                   "reverb_out", "filter_echo", "beat_repeat_in", "beat_repeat", "loop_roll",
                   "drop_swap", "double_drop", "cut", "acapella"})


def _showy_off(r: dict) -> bool:
    """A showy move's focal points off every phrase and drop line by over a
    beat: a double drop's are its start (both drops together), every other
    move's are deck A's exit and deck B's landing."""
    ph = r["phrase"]
    s = str(r["used"]).split("+", 1)[0]
    s = s[4:] if s.startswith("gen_") else s
    if s == "double_drop":
        return abs(ph["a_start_beats_off"]) > 1 or abs(ph["b_entry_beats_off"]) > 1
    if s in ("backspin", "brake"):
        # The spin (or the brake) is the lead-in; where it lands, on deck B's
        # line, is the move.
        return abs(ph["b_end_beats_off"]) > 1
    return abs(ph["a_exit_beats_off"]) > 1 or abs(ph["b_end_beats_off"]) > 1


def _is_showy(used: str) -> bool:
    s = str(used).split("+", 1)[0]
    return (s[4:] if s.startswith("gen_") else s) in SHOWY


def is_vocal_pair(pair: Pair) -> bool:
    return "vocal_vocal" in pair.kinds


def summarize(results: list[dict], pairs: list[Pair]) -> dict:
    by_id = {p.id: p for p in pairs}
    ok = [r for r in results if "error" not in r]
    vocal = [r for r in ok if is_vocal_pair(by_id[r["id"]]) and not r["vocal_layered"]]
    forced = [r for r in ok if r["requested"]]
    return {
        "pairs": len(results),
        "rendered": len(ok),
        "low_end_dips": sum(r["low_end"]["flagged"] for r in ok),
        "music_gap_dips": sum(r["low_end"].get("music_gap_only", False) for r in ok),
        "mid_word_cuts": sum(len(r["mid_word_cuts"]) for r in ok),
        "vocal_pairs_over_overlap": sum(
            r["vocal_overlap_ms"] > config.EVAL_VOCAL_OVERLAP_MS for r in vocal),
        "max_vocal_overlap_ms": max((r["vocal_overlap_ms"] for r in vocal), default=0),
        "forced_unexplained": sum(
            not r["type_matches"] and not r["style_explained"] for r in forced),
        # A showy move's focal points -- deck A's exit and deck B's landing --
        # each within a beat of a phrase line or a section start (Phase 4).
        "showy_moves": sum(_is_showy(r["used"]) for r in ok),
        "showy_misaligned": sum(_is_showy(r["used"]) and _showy_off(r) for r in ok),
        "phrase_misaligned": sum(
            abs(r["phrase"]["a_start_beats_off"]) > 1 or abs(r["phrase"]["b_entry_beats_off"]) > 1
            for r in ok),
        "dead_air_runs": sum(r["health"]["dead_air_runs"] for r in ok),
        "quiet_gaps": sum(r["health"].get("longest_quiet_s", 0.0) >= QUIET_MIN_S for r in ok),
        "slow_blocks": sum(r["health"]["slow_blocks"] for r in ok),
        "resyncs": sum(r["health"]["resyncs"] for r in ok),
    }


SCORECARD_HEAD = """# Listening scorecard: {tag}

PENDING-HUMAN. Listen to each FLAC in this folder and score 1-5.
Smoothness: no holes, no clashes. Impact: does the hand-over land.
DJ: would a club DJ do this. Leave notes for anything you would change.

| # | A -> B | used | smoothness | impact | DJ | notes |
|---|---|---|---|---|---|---|
"""


def write_outputs(out_dir: Path, tag: str, results: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps({"tag": tag, "summary": summary, "results": results}, indent=2,
                   default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8", newline="\n")
    rows = [SCORECARD_HEAD.format(tag=tag)]
    for r in results:
        if "error" in r:
            rows.append(f"| {r['id']} | {r.get('a', '?')} -> {r.get('b', '?')} | "
                        f"not rendered: {r['error']} | | | | |\n")
        else:
            rows.append(f"| {r['id']} | {r['a']} -> {r['b']} | {r['used']} |  |  |  |  |\n")
    (out_dir / "scorecard.md").write_text("".join(rows), encoding="utf-8", newline="\n")


def run(pairs_path: Path, out_dir: Path, cache_dir: Path, only=None,
        realtime: bool = True, tag: str = "", remeasure: bool = False) -> dict:
    """Render (or, with ``remeasure``, reload) every pair and measure it."""
    from djai.analysis import load_crate

    pairs = load_pairs(pairs_path)
    if only:
        pairs = [p for p in pairs if p.id in set(only)]
    crate = load_crate(cache_dir)
    results = []
    for pair in pairs:
        started = time.time()
        try:
            got = (load_render(out_dir, pair.id) if remeasure
                   else render_pair(pair, crate, out_dir, realtime=realtime,
                                    cache_dir=cache_dir))
            if got is None:
                results.append({"id": pair.id, "a": pair.a, "b": pair.b,
                                "error": f"no blend within {LIMIT_S:.0f} s"})
                continue
            audio, trace = got
            a = next(t for t in crate if t.title.startswith(pair.a))
            b = next(t for t in crate if t.title.startswith(pair.b))
            r = measure(pair, audio, trace, a, b, cache_dir)
        except Exception as exc:  # one broken pair must not lose the run
            results.append({"id": pair.id, "a": pair.a, "b": pair.b,
                            "error": f"{type(exc).__name__}: {exc}"})
            print(f"#{pair.id}: {type(exc).__name__}: {exc}", flush=True)
            continue
        results.append(r)
        print(f"#{pair.id} {r['a'][:22]} -> {r['b'][:22]}: {r['used']}"
              f"{' (asked ' + pair.style + ')' if pair.style else ''}, "
              f"low dip {r['low_end']['dip_db']} dB/{r['low_end']['longest_dip_s']} s"
              f" (mix-made {r['low_end']['longest_mix_hole_s']} s)"
              f"{' FLAG' if r['low_end']['flagged'] else ''}, "
              f"voices {r['vocal_overlap_ms']} ms, cuts {len(r['mid_word_cuts'])} "
              f"[{time.time() - started:.0f} s]", flush=True)
    summary = summarize(results, pairs)
    write_outputs(out_dir, tag or out_dir.name, results, summary)
    return summary
