"""Musical-time conversions: sample position <-> beat <-> bar <-> phrase.

THREADING CONTEXT: main and monitor threads. These are pure functions over a
deck's analysis; none of them are called from the audio thread, because
scheduling decisions are made ahead of time and handed to the engine as
already-resolved sample positions.

Two clocks exist and must not be confused:

* **Deck time** -- a frame index into a deck's own audio buffer. Advances at
  ``deck.rate`` frames per output frame. All the ``*_of_*`` helpers here work in
  deck time.
* **Engine time** -- frames since the audio stream started, shared by both decks
  and monotonic. Commands carry ``execute_at`` in engine time.

:func:`deck_frame_to_engine_frame` is the bridge, and it is only valid while
the deck's rate stays constant -- which is the case between scheduling a
command and firing it.

Bar 0 begins at the track's first estimated downbeat, so bar and phrase numbers
are musically meaningful rather than counted from the file's first sample.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from djai import sections as sections_mod
from djai.analysis import TrackAnalysis
from djai.deck import SAMPLE_RATE, Deck

log = logging.getLogger(__name__)

BEATS_PER_BAR: int = 4
BARS_PER_PHRASE: int = 32
BEATS_PER_PHRASE: int = BEATS_PER_BAR * BARS_PER_PHRASE

#: Automatic placement snaps to this grid. Finer than a 32-bar phrase on
#: purpose: snapping a 16-bar transition to 32 bars moves its start by up to a
#: full minute, which is what put hand-offs 39 s early or 3 s past the end.
PLACEMENT_GRID_BARS: int = 8

#: Shortest blend worth attempting. Below this a cut is more honest.
MIN_TRANSITION_BARS: float = 8.0


# --- deck-time conversions ---------------------------------------------------


def beat_at_frame(analysis: TrackAnalysis, frame: float) -> float:
    """Fractional beat index at a deck frame position. Beat 0 is the first beat
    of the grid (not necessarily a downbeat); may return a negative value for
    positions before the grid starts."""
    beats = analysis.beats_np
    if beats.size == 0:
        return 0.0
    # The grid is uniform by construction (see analysis._fine_tempo_and_phase),
    # so this is exact and needs no search. Deriving the step from `bpm` rather
    # than from the stored timestamps matters: both are rounded on the way to
    # JSON, and using two independently-rounded quantities here would make the
    # deck's beat position and the engine's beat clock disagree by ~1e-7 per
    # frame -- a slow phantom drift the supervisor would then chase.
    return (frame / SAMPLE_RATE - float(beats[0])) / analysis.beat_period


def frame_at_beat(analysis: TrackAnalysis, beat: float) -> float:
    """Inverse of :func:`beat_at_frame`."""
    beats = analysis.beats_np
    if beats.size == 0:
        return 0.0
    return (float(beats[0]) + beat * analysis.beat_period) * SAMPLE_RATE


def downbeat_offset_beats(analysis: TrackAnalysis) -> float:
    """How many beats past beat 0 the first downbeat sits (0 <= x < 4).

    Rounded before the modulo, and deliberately so: downbeats are grid points,
    so this is an integer by construction. Without the rounding, a first
    downbeat that coincides with beat 0 computes as a tiny *negative* float,
    and Python's ``%`` maps that to ~3.9999 rather than 0 -- which reports the
    cue point as bar -1 and shifts every phrase boundary by a bar.
    """
    if not analysis.downbeats or analysis.beats_np.size == 0:
        return 0.0
    off = beat_at_frame(analysis, analysis.first_downbeat * SAMPLE_RATE)
    return float(round(off) % BEATS_PER_BAR)


def bar_at_frame(analysis: TrackAnalysis, frame: float) -> float:
    """Fractional bar number, counted from the first downbeat (bar 0)."""
    beat = beat_at_frame(analysis, frame) - downbeat_offset_beats(analysis)
    return beat / BEATS_PER_BAR


def frame_at_bar(analysis: TrackAnalysis, bar: float) -> float:
    """Inverse of :func:`bar_at_frame`."""
    beat = bar * BEATS_PER_BAR + downbeat_offset_beats(analysis)
    return frame_at_beat(analysis, beat)


def phrase_at_frame(analysis: TrackAnalysis, frame: float) -> float:
    """Fractional 32-bar phrase number, counted from the first downbeat."""
    return bar_at_frame(analysis, frame) / BARS_PER_PHRASE


def next_phrase_boundary(deck: Deck, after_frame: float | None = None) -> int:
    """Deck-frame position of the next 32-bar phrase boundary.

    ``after_frame`` defaults to the deck's current playhead. Strictly *after*:
    sitting exactly on a boundary returns the following one, so a command can
    never be scheduled for a moment that has already passed.
    """
    if deck.track is None:
        return 0
    analysis = deck.track.analysis
    if after_frame is None:
        after_frame = deck.position
    bar = bar_at_frame(analysis, after_frame)
    phrase = bar / BARS_PER_PHRASE
    next_phrase = np.floor(phrase) + 1.0
    return int(round(frame_at_bar(analysis, next_phrase * BARS_PER_PHRASE)))


def next_downbeat(deck: Deck, after_frame: float | None = None) -> int:
    """Deck-frame position of the next bar line. Used for hard resyncs."""
    if deck.track is None:
        return 0
    analysis = deck.track.analysis
    if after_frame is None:
        after_frame = deck.position
    bar = bar_at_frame(analysis, after_frame)
    return int(round(frame_at_bar(analysis, np.floor(bar) + 1.0)))


# --- placement ---------------------------------------------------------------


@dataclass(frozen=True)
class TransitionPlan:
    """Where an automatic transition should happen, in deck-A frames."""

    #: Deck A frame at which the transition starts.
    start_frame: int
    #: Length actually planned. May be shorter than requested if the track was
    #: selected late.
    bars: float
    #: Deck B frame at which the incoming track starts playing: its mix-in.
    entry_frame_b: int
    #: True when there was not enough room left for a blend at all.
    is_cut: bool = False
    #: Why the plan differs from the ideal, for the session log. None if ideal.
    reason: str | None = None

    @property
    def end_frame(self) -> int:
        return self.start_frame


#: The phrase deck B enters on, in bars of its own grid. Eight is the unit DJs
#: count in (Digital DJ Tips: "bars are grouped into phrases of eight";
#: docs/dj_research.md section 1); deck A's start already sits on its own
#: 8-bar line (:data:`PLACEMENT_GRID_BARS`), so the two phrase grids line up.
ENTRY_PHRASE_BARS: int = 8


def phrase_entry_frame(analysis: TrackAnalysis) -> int:
    """Deck B's entry: its mix-in moved onto the nearest line of its own phrase.

    ``mix_in`` is the first downbeat where the energy comes up and stays up,
    which is a bar line but, on this crate, an 8-bar line for only 34 of 105
    tracks. Started there, deck B's phrases run 1-7 bars out of step with deck
    A's for the whole blend: the off-phrase mix every source says not to make
    ("start the track to be mixed in at a phrase boundary"; docs/dj_research.md
    1, A3/A5). So the entry moves to the nearest :data:`ENTRY_PHRASE_BARS`
    line, an earlier one on a tie (deck A is held until deck B's music
    arrives, so entering early costs nothing; entering late drops music).
    """
    mix_in = float(analysis.mix_in) * SAMPLE_RATE
    if analysis.beats_np.size == 0:
        return int(round(mix_in))
    bar = bar_at_frame(analysis, mix_in)
    line = max(0.0, math.ceil(bar / ENTRY_PHRASE_BARS - 0.5) * ENTRY_PHRASE_BARS)
    return max(0, int(round(frame_at_bar(analysis, line))))


def phrase_phase(analysis: TrackAnalysis, bar: float) -> int:
    """Bar (0-7) of the :data:`ENTRY_PHRASE_BARS` grid this track's phrases start
    on at ``bar``: where the last section starting at or before it began.

    Round 4: the grid counted from the first downbeat is the track's phrase
    grid only where its sections start on it. Body Talk's breakdown starts on
    bar 4, so its phrases there run four bars off that count; There She Goes
    starts sections on 4, 12, 32 and 45, so only the section in force says
    which grid a placement is on -- when the next one agrees. 0 otherwise.
    """
    starts = sorted(float(s["start_bar"]) for s in getattr(analysis, "sections", None) or [])
    before = [s for s in starts if s <= bar + 1e-6]
    if not before:
        return 0
    phase = int(round(before[-1])) % ENTRY_PHRASE_BARS
    after = [s for s in starts if s > bar + 1e-6]
    # Only when the next section starts on the same grid: Without You's
    # breakdown starts on 52 and its drop on 86, and boundaries that disagree
    # say nothing about which grid bar 80 is on.
    if after and int(round(after[0])) % ENTRY_PHRASE_BARS != phase:
        return 0
    return phase


def phrase_lines(analysis: TrackAnalysis) -> list[int]:
    """Every bar a phrase starts on, as the mixing sees it: bar ``n`` begins a
    phrase when it sits on the :data:`ENTRY_PHRASE_BARS` grid of the section
    in force there (:func:`phrase_phase`) -- the grid :func:`phrase_offset_bars`
    lines two decks up on. A track whose breakdown starts on bar 4 phrases on
    4, 12, 20 through it, not on 0, 8, 16 counted from bar 1.

    The booth draws these, so what it shows is what the AI mixes on. Whole
    bars from 0 to the track's last bar.
    """
    if analysis.beats_np.size == 0 or not analysis.bpm:
        return []
    total = int(math.floor(bar_at_frame(analysis, analysis.duration_s * SAMPLE_RATE)))
    return [n for n in range(0, total + 1)
            if (n - phrase_phase(analysis, float(n))) % ENTRY_PHRASE_BARS == 0]


def phrase_offset_bars(a: TrackAnalysis, start_frame: float, b: TrackAnalysis,
                       entry_frame_b: float) -> int:
    """Whole bars to move deck B's entry so the two decks' phrases line up, -3..4.

    0 when they already do, or when either point is off a bar line (a cue
    between bar lines is not on a phrase grid to match).
    """
    sa, eb = bar_at_frame(a, start_frame), bar_at_frame(b, entry_frame_b)
    if abs(sa - round(sa)) > 0.05 or abs(eb - round(eb)) > 0.05:
        return 0
    off = ((round(sa) - phrase_phase(a, sa)) - (round(eb) - phrase_phase(b, eb))) % ENTRY_PHRASE_BARS
    return int(off - ENTRY_PHRASE_BARS if off > ENTRY_PHRASE_BARS // 2 else off)


def section_lines(t: TrackAnalysis) -> list[float]:
    """Bars where something new starts: each section, and each return of the
    hook (``vocal_cues["hook_bars"]``, in seconds). The analyser labels by
    level alone, so a pop track's verses and choruses are one long "drop"
    (Forever: bars 4-132); the hook's returns are its chorus lines.
    """
    hooks = (getattr(t, "vocal_cues", None) or {}).get("hook_bars") or []
    return sorted([float(s["start_bar"]) for s in getattr(t, "sections", None) or []]
                  + [bar_at_frame(t, float(h) * SAMPLE_RATE) for h in hooks])


def section_offset_bars(b: TrackAnalysis, entry_frame_b: float, bars: float,
                        earliest: int = -8, latest: int = 4) -> int | None:
    """Whole bars to move deck B's entry so one of its :func:`section_lines`
    is the hand-over, ``bars`` after the entry; None when none is in reach.

    The pros' rule (Mixed In Key: "the first verse of your new song should
    start as the chorus of the outgoing track is ending"): deck A already
    leaves on a section line, so deck B's next section should arrive on it.
    On the 60-minute crate set only 8 of 26 blends did. Up to 8 bars earlier
    (deck A is held until deck B's music arrives, so entering early costs
    little) and 4 later (entering late drops deck B's music); the nearest
    start wins, the earlier on a tie. Off a bar line there is no grid: None.
    """
    eb = bar_at_frame(b, entry_frame_b)
    if abs(eb - round(eb)) > 0.05:
        return None
    end = round(eb) + bars
    offs = [round(line - end) for line in section_lines(b)]
    offs = [o for o in offs if earliest <= o <= latest and round(eb) + o >= 0]
    return min(offs, key=lambda o: (abs(o), o)) if offs else None


def intro_skip_bars(a: TrackAnalysis, a_start_frame: float, b: TrackAnalysis,
                    entry_frame_b: float, bars: float, latest: int = 4) -> int | None:
    """Whole bars to enter deck B later so a drop does not hand over to its
    intro; None when it does not, or when the intro is too long to skip.

    High energy into an intro is on every pro's avoid list (docs: Mixed In
    Key, DJ TechTools): the room drops to an intro's thin groove. Hot In
    Herre's drop handed over at bar 8 of Rock Your Body's 12-bar intro, 4
    bars before its drop. Up to ``latest`` bars of deck B's intro are
    skipped, so its next section is the hand-over; a longer intro stays.
    """
    a_end = bar_at_frame(a, a_start_frame) + bars
    b_end = bar_at_frame(b, entry_frame_b) + bars
    if section_label(a, a_end - 0.5) != "drop" or section_label(b, b_end + 0.5) != "intro":
        return None
    intro_end = next(float(s["end_bar"]) for s in b.sections
                     if float(s["start_bar"]) <= b_end + 0.5 < float(s["end_bar"]))
    off = math.ceil(intro_end - b_end - 0.05)
    return off if 0 < off <= latest else None


def section_label(analysis: TrackAnalysis, bar: float) -> str | None:
    """The energy role (djai.sections.role: intro, build, drop, breakdown,
    outro) of the section ``bar`` falls in, or None outside them all. The
    mixing rules reason in roles; the phrase name (verse, chorus, ...) is
    :func:`section_phrase`."""
    s = _section_at(analysis, bar)
    return sections_mod.role(s) if s is not None else None


def section_phrase(analysis: TrackAnalysis, bar: float) -> str | None:
    """The phrase name (verse, chorus, drop, ...) of the section at ``bar``."""
    s = _section_at(analysis, bar)
    return s["label"] if s is not None else None


def _section_at(analysis: TrackAnalysis, bar: float) -> dict | None:
    return next((s for s in getattr(analysis, "sections", None) or []
                 if float(s["start_bar"]) <= bar < float(s["end_bar"])), None)


def section_pair(a: TrackAnalysis, a_start_bar: float, b: TrackAnalysis,
                 b_entry_bar: float, bars: float) -> dict:
    """Which sections a blend lays over each other, for the log and the evals.

    ``a``: deck A's section where the blend starts and the one it leaves at
    the hand-over (``bars`` in). ``b``: deck B's section where it enters and
    the one it arrives in at the hand-over. ``*_on_section``: a section of
    that deck starts within half a bar of the hand-over -- the pros' rule
    that the incoming track's next section lands as the outgoing one ends
    (Mixed In Key: "the first verse of your new song should start as the
    chorus of the outgoing track is ending"). ``a`` and ``b`` are energy
    roles (intro, build, drop, breakdown, outro), the vocabulary the evals
    have always read; ``a_phrase`` and ``b_phrase`` the same places as
    phrases (verse, chorus, bridge, ...: djai.sections).
    """
    def starts_near(track, bar):
        return any(abs(float(s["start_bar"]) - bar) <= 0.5
                   for s in getattr(track, "sections", None) or [])

    a_end, b_end = a_start_bar + bars, b_entry_bar + bars
    return {
        "a": [section_label(a, a_start_bar), section_label(a, a_end - 0.5)],
        # Half a bar past the hand-over: what deck B arrives in, not the end
        # of what it leaves when the hand-over sits a hair before a line.
        "b": [section_label(b, b_entry_bar), section_label(b, b_end + 0.5)],
        "a_phrase": [section_phrase(a, a_start_bar), section_phrase(a, a_end - 0.5)],
        "b_phrase": [section_phrase(b, b_entry_bar), section_phrase(b, b_end + 0.5)],
        "a_on_section": starts_near(a, a_end),
        "b_on_section": starts_near(b, b_end),
        # Deck B's section or hook return on the hand-over, and the signed
        # bars from it to the nearest one (section_lines).
        "b_on_line": any(abs(line - b_end) <= 0.5 for line in section_lines(b)),
        "b_nearest_bars": min((round(line - b_end, 1) for line in section_lines(b)),
                              key=abs, default=None),
    }


#: Outro-over-intro placement is only used when deck A's outro starts at least
#: this far into the track, the same bar the supervisor holds every automatic
#: transition to. An "outro" found early is a mislabel, not an ending.
OUTRO_MIN_START_FRACTION: float = 0.40


def blend_end_bar(analysis: TrackAnalysis) -> float:
    """Where a blend out of this track ends: its outro's start, else mix-out.

    Phase 7a D13 (operator, ear check #2 re-listen, #3: "transition into
    second track should be earlier in the song"). Animals' mix-out is bar 160
    of 162, deep in a fading tail; its outro starts at 152. An outro that
    starts implausibly early (under :data:`OUTRO_MIN_START_FRACTION` of the
    track) is a mislabel and is ignored. This replaces step 4b's
    outro-over-intro placement, which started the blend at the outro.
    """
    end = float(analysis.mix_out_bar)
    outros = [s for s in getattr(analysis, "sections", None) or [] if sections_mod.role(s) == "outro"]
    if not outros:
        return end
    start = float(outros[-1]["start_bar"])
    total_bars = bar_at_frame(analysis, analysis.duration_s * SAMPLE_RATE)
    if total_bars <= 0 or start / total_bars < OUTRO_MIN_START_FRACTION:
        return end
    return min(end, start)


def plan_transition(
    deck_a: Deck, track_b: TrackAnalysis, transition_bars: float
) -> TransitionPlan | None:
    """Place a transition so it *finishes* where deck A's blend should end.

    This works backwards, and that is the whole point.
    :func:`next_phrase_boundary` answers "when is the next musically valid
    moment", which is an alignment question; it cannot answer "when should this
    track hand off", which is a placement question. Scheduling forwards from the
    moment a track happened to be selected is what put transitions in the middle
    of tracks.

    The steps are: take :func:`blend_end_bar` (the outro's start, else
    ``mix_out_bar``) as the target end, subtract the
    transition length, snap that start *down* to a
    :data:`PLACEMENT_GRID_BARS` boundary anchored at ``first_downbeat``.

    If that start has already passed -- the track was selected too late -- the
    next grid boundary is used instead and the transition is shortened to fit
    before mix-out, down to :data:`MIN_TRANSITION_BARS`. Below that floor there
    is no room to blend and a cut is planned instead.

    Returns None if deck A has no track loaded.
    """
    if deck_a.track is None:
        return None
    analysis = deck_a.track.analysis
    entry_b = phrase_entry_frame(track_b)

    end_bar = blend_end_bar(analysis)
    ideal_start_bar = end_bar - transition_bars
    start_bar = math.floor(ideal_start_bar / PLACEMENT_GRID_BARS) * PLACEMENT_GRID_BARS

    now_bar = bar_at_frame(analysis, deck_a.position)
    if start_bar > now_bar:
        # Snapping the start down leaves a remainder, so a fixed-length blend
        # would finish up to GRID-1 bars before mix-out. The length absorbs it
        # instead: the start stays on the 8-bar grid and the blend ends exactly
        # at mix-out, which is the point of planning backwards. The stretch is
        # bounded by the grid, so a 16-bar request becomes at most 23.
        bars = end_bar - start_bar
        return TransitionPlan(
            start_frame=int(round(frame_at_bar(analysis, start_bar))),
            bars=float(bars),
            entry_frame_b=entry_b,
            reason=(
                None
                if abs(bars - transition_bars) < 1e-6
                else f"stretched {transition_bars:.0f} -> {bars:.0f} bars so the "
                f"blend ends at bar {end_bar:.1f}"
            ),
        )

    # Selected too late: take the next grid boundary and fit what remains.
    start_bar = math.ceil(now_bar / PLACEMENT_GRID_BARS) * PLACEMENT_GRID_BARS
    if start_bar <= now_bar:
        start_bar += PLACEMENT_GRID_BARS
    available = end_bar - start_bar

    if available >= MIN_TRANSITION_BARS:
        # Use the whole remainder so it still ends on mix-out.
        bars = available
        reason = (
            f"late selection: {transition_bars:.0f} bars would start at "
            f"bar {ideal_start_bar:.1f}, already past (now bar {now_bar:.1f}); "
            f"shortened to {bars:.0f} bars from bar {start_bar:.0f}"
        )
        log.info(reason)
        return TransitionPlan(
            start_frame=int(round(frame_at_bar(analysis, start_bar))),
            bars=float(bars),
            entry_frame_b=entry_b,
            reason=reason,
        )

    reason = (
        f"no room to blend: only {available:.1f} bars left before the blend's end at "
        f"bar {end_bar:.1f} (now bar {now_bar:.1f}); cutting instead"
    )
    log.warning(reason)
    return TransitionPlan(
        start_frame=int(round(frame_at_bar(analysis, start_bar))),
        bars=0.0,
        entry_frame_b=entry_b,
        is_cut=True,
        reason=reason,
    )


# --- deck time <-> engine time ----------------------------------------------


def deck_frame_to_engine_frame(
    deck: Deck, engine_frame_now: float, target_deck_frame: float
) -> int:
    """Translate a deck-frame target into engine time at the deck's current rate.

    Valid only while the rate is unchanged. The supervisor's rate nudges are
    small (<=0.5%) and slow relative to a 32-bar phrase, so a command scheduled
    this way lands within a few milliseconds of its musical position -- well
    inside the tolerance of a 32-bar fade.
    """
    rate = deck.rate if deck.rate > 0 else 1.0
    delta_deck = target_deck_frame - deck.position
    return int(round(engine_frame_now + delta_deck / rate))


def bars_until(
    deck: Deck, engine_frame_now: float, execute_at_engine_frame: float
) -> float:
    """How many bars of *this deck's* music remain before an engine-time event.

    This is what the REPL prints when it tells the user when a queued command
    will fire.
    """
    if deck.track is None:
        return 0.0
    engine_frames = execute_at_engine_frame - engine_frame_now
    rate = deck.rate if deck.rate > 0 else 1.0
    target_deck_frame = deck.position + engine_frames * rate
    return bar_at_frame(deck.track.analysis, target_deck_frame) - bar_at_frame(
        deck.track.analysis, deck.position
    )
