r"""The one transition v1 implements: a bass-swap crossfade.

THREADING CONTEXT: :func:`gains_at` is called once per block from the **audio
thread**. It is pure float arithmetic over its argument -- no state, no
allocation beyond the small result tuple, no branching on anything but the
progress value. The engine owns the progress counter; this module owns the
shape.

The shape, in bars (default 16, see :data:`TRANSITION_BARS`)::

    bar    0      2      4      6      8     10     12     14     16
           |------|------|------|------|------|------|------|------|
    A gain 1.000                      0.707                    0.000
           `------------- cos, equal power ------------------------'
    B gain 0.000                      0.707                    1.000
           `------------- sin, equal power ------------------------'
    A low  1111111111111111111111111111|0000000000000000000000000000
    B low  0000000000000000000000000000|1111111111111111111111111111
                                       ^ bass hands over here

Two properties are load-bearing, and both were measured, not assumed:

**Constant power.** ``from_gain**2 + to_gain**2 == 1`` at every point, so two
uncorrelated tracks sum to the level of one. The previous shape held *both*
decks at unity gain from bar 8 to bar 20 -- 12 of 32 bars, ~23 s -- which
measured +5.1 to +8.8 dB over a single deck and drove the master limiter into
clipping on 26-45% of blocks. That was the "both tracks play over each other at
full level" fault.

**One bassline, always.** The low band hands over instantly at the midpoint
rather than crossfading. A crossfaded swap leaves both decks partially
attenuated for its duration; an instant handover means exactly one deck owns
the low end at every instant. The deck's own one-block parameter ramp
(:mod:`djai.deck`) declicks the step, so it is a ~46 ms transfer on a bar line,
which is what a DJ does with a bass kill.

Mid and high bands are never touched by the transition -- the engine leaves
them wherever the user or the LLM put them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

from djai import config

# --- shape constants ---------------------------------------------------------

#: Total length of the transition, in bars. Config-driven; default 16.
TRANSITION_BARS: float = config.TRANSITION_BARS


def parse_zones(text: str) -> tuple[tuple[float, float], ...]:
    """``"100:8,118:16"`` -> ``((100.0, 8.0), (118.0, 16.0))``, sorted by tempo.
    A pair that does not read is skipped rather than failing the set."""
    zones = []
    for part in (text or "").split(","):
        bpm, _, bars = part.strip().partition(":")
        try:
            zones.append((float(bpm), float(bars)))
        except ValueError:
            continue
    return tuple(sorted(z for z in zones if z[0] > 0 and z[1] > 0))


#: The longest generated blend per tempo zone (config.TRANSITION_ZONE_BARS).
TEMPO_ZONES: tuple[tuple[float, float], ...] = parse_zones(config.TRANSITION_ZONE_BARS)


def zone_max_bars(bpm: float | None,
                  zones: tuple[tuple[float, float], ...] | None = None) -> float | None:
    """The longest blend a set at ``bpm`` gets, or None when uncapped.

    Open-format craft: below ~100 BPM (hip-hop, R&B, reggaeton) a mix is a
    quick blend on a hook or a cut on the one; long blends belong to house and
    EDM. Unknown tempo is uncapped.
    """
    zones = TEMPO_ZONES if zones is None else zones
    if not bpm or bpm <= 0:
        return None
    for below, bars in zones:
        if bpm < below:
            return bars
    return None

#: Where the low band hands over, as a fraction of the transition. 0.5 puts it
#: at the midpoint, where both decks are at equal gain.
BASS_SWAP_AT: float = 0.5

_HALF_PI = math.pi / 2.0


class TransitionGains(NamedTuple):
    """Deck parameters at one instant of the transition."""

    from_gain: float
    from_low: float
    to_gain: float
    to_low: float


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def gains_at(
    progress_bars: float, transition_bars: float | None = None
) -> TransitionGains:
    """Deck gains and low-band levels ``progress_bars`` into the transition.

    Defined for any input: clamped before 0 and after the transition length, so
    a late or early call is still well behaved.
    """
    length = TRANSITION_BARS if transition_bars is None else transition_bars
    if length <= 0:
        return TransitionGains(from_gain=0.0, from_low=0.0, to_gain=1.0, to_low=1.0)

    progress = _clamp01(progress_bars / length)

    # Equal power: the squares sum to exactly 1 at every point.
    from_gain = math.cos(_HALF_PI * progress)
    to_gain = math.sin(_HALF_PI * progress)

    # Instant handover, so exactly one deck owns the low end at any instant.
    swapped = progress >= BASS_SWAP_AT
    from_low = 0.0 if swapped else 1.0
    to_low = 1.0 if swapped else 0.0

    return TransitionGains(
        from_gain=from_gain, from_low=from_low, to_gain=to_gain, to_low=to_low
    )


def transition_frames(
    bpm: float,
    sample_rate: int,
    beats_per_bar: int = 4,
    transition_bars: float | None = None,
) -> int:
    """How many output frames the transition lasts at ``bpm``."""
    length = TRANSITION_BARS if transition_bars is None else transition_bars
    seconds = length * beats_per_bar * 60.0 / bpm
    return int(round(seconds * sample_rate))


# =============================================================================
# The transition library
# =============================================================================
#
# Every style is expressed as a PRECOMPUTED ENVELOPE: a float32 array with one
# row per audio block, built on the control thread before the transition
# starts. The audio thread does one bounds-clamped row lookup per block and
# assigns the values. No curve maths, no branching on style, and no allocation
# ever happens in the callback -- which is what lets a filter sweep and an echo
# tail cost exactly what a bass swap costs.
#
# `bass_swap`'s shape is unchanged; it is now sampled from the same array as
# everything else rather than recomputed per block, which yields identical
# numbers by construction (see tests/test_transition_library.py).

#: The four curve styles. ``cue_jump_in`` is deliberately NOT here: it is an
#: entry method -- where deck B starts from -- and combines with any of these.
STYLES: tuple[str, ...] = (
    "bass_swap", "cut", "echo_out", "filter_sweep",
    # High-energy set. All five are shapes over the same envelope: the loop
    # ones move LOOP_BEATS, the backspin moves RATE_A, and the two drop
    # alignments are entry choices with a gain shape.
    "loop_roll_out", "drop_swap", "beat_repeat_in", "backspin", "double_drop",
    # Effects (Phase 3): a reverb tail fed by the echo, a turntable brake, a
    # noise riser into the incoming track, and a filter sweep with an echo on
    # its way out.
    "reverb_out", "brake", "noise_riser", "filter_echo",
)

#: Loop lengths `loop_roll_out` halves through, in bars. Round 2 (operator:
#: "getting into the loop right away and not playing audio after the end of
#: the loop and returning to the loop"): a 4-bar loop held for 2 bars never
#: repeats -- the track just plays on -- and the 2-bar one then jumps back to
#: audio already heard. From 1 bar down, every step repeats inside its own
#: two bars, the first after one bar. TRANSITION_LOOP_ROLL_SHORT=0 restores
#: 4, 2, 1, 1/2.
LOOP_ROLL_BARS: tuple[float, ...] = (
    (1.0, 0.5, 0.25, 0.125) if config.TRANSITION_LOOP_ROLL_SHORT else (4.0, 2.0, 1.0, 0.5))
#: Bars spent at each length before halving.
LOOP_ROLL_STEP_BARS: float = 2.0
#: `beat_repeat_in` stutters the final bar at this division by default.
BEAT_REPEAT_DIVISION: int = 16
#: How long the stutter runs, in bars, at the end of the window.
BEAT_REPEAT_BARS: float = 1.0
#: A backspin runs over this many bars by default.
BACKSPIN_BARS: float = 1.0
#: How far the record is dragged backwards, as a rate multiplier at the end.
BACKSPIN_END_RATE: float = -1.4
#: The spin-back (TRANSITION_BACKSPIN_FAST): this many beats (1.4 s at 128
#: BPM), yanked to BACKSPIN_PEAK_RATE within its first BACKSPIN_YANK, then
#: spinning down to BACKSPIN_COAST_RATE. Round 2 tuning from 1.5 beats at -1.4x.
BACKSPIN_BEATS: float = 3.0
BACKSPIN_PEAK_RATE: float = -3.0
BACKSPIN_COAST_RATE: float = -0.6
BACKSPIN_YANK: float = 0.2
#: Round 5: deck B comes in this much more than a beat before a cut backspin ends.
BACKSPIN_LEAD_S: float = 1.0
#: Two drops together, before deck A leaves. 16 since round 2: a drop is a
#: 16-bar section, and the old 12 bars had deck A fading out in the middle of
#: its own drop (operator: "first track fades out before the drop").
DOUBLE_DROP_BARS: float = 16.0 if config.TRANSITION_DOUBLE_DROP_WHOLE else 12.0
#: Extra headroom while two full-energy drops play together. Summed, two
#: mastered drops are ~6 dB hotter than one, and the limiter should be
#: catching transients rather than holding down the whole passage.
#:
#: 0.69 since 2026-10-24 (to-do 4.3: "both decks at full level"), 0.62
#: before; TRANSITION_DOUBLE_DROP_LOUDER=0 restores it. As loud as two drops
#: can play without the limiter: Wild Ones -> Animals, drop on drop, limited
#: 0 blocks at 0.62 and 0.7 each, 5 at 0.8, 121 at unity (renders/ab/4.3).
#: Kept equal on both decks and under unity summed, the shape the high-energy
#: tests pin.
#:
#: Round 2: 0.8 each with TRANSITION_DOUBLE_DROP_WHOLE (the operator heard
#: deck A "lowered" under deck B at 0.69). Summed, that is over one deck at
#: unity; on Wild Ones -> Animals it limits 5 blocks, the limiter catching
#: peaks rather than holding the passage down, which the operator accepted.
DOUBLE_DROP_HEADROOM: float = (0.8 if config.TRANSITION_DOUBLE_DROP_WHOLE
                               else 0.69 if config.TRANSITION_DOUBLE_DROP_LOUDER else 0.62)
#: Deck B's level through the shared drops with TRANSITION_DOUBLE_DROP_WHOLE,
#: as a share of deck A's (0.8 x 0.8625 = 0.69), rising to full as A leaves.
DOUBLE_DROP_B_SHARE: float = 0.8625

#: Gestures heard on their own and then cut, deck B landing on its drop
#: (round 3, TRANSITION_CUT_INTO_DROP).
CUT_STYLES: frozenset[str] = frozenset({"loop_roll_out", "backspin"})

#: Entry methods for the incoming deck.
ENTRIES: tuple[str, ...] = ("mix_in", "cue_jump_in")

#: Every name the intent layer and the supervisor will accept, plus "auto".
STYLE_CHOICES: tuple[str, ...] = STYLES + ("auto",)

# Envelope columns. Named indices rather than a record array: the audio thread
# reads these by integer, and an integer index cannot allocate.
FROM_GAIN, FROM_LOW, FROM_MID, FROM_HIGH = 0, 1, 2, 3
TO_GAIN, TO_LOW, TO_MID, TO_HIGH = 4, 5, 6, 7
#: How much of deck A is fed to the echo send. Zero for every style but
#: ``echo_out``, so the engine can skip the delay line entirely.
ECHO_SEND = 8
#: Deck A's loop length in BEATS for this block, or 0 for no loop. This is what
#: the shape functions write: a musical quantity, never a sample position. It is
#: not read by the audio thread -- :func:`_resolve_loops` turns it into the two
#: columns below before the envelope is ever handed over.
LOOP_BEATS = 9
#: The resolved region, in FRAMES, which is what the engine assigns. ``LOOP_LEN``
#: of 0 means no loop. ``LOOP_START`` is an offset from the outgoing deck's
#: position at the transition's first block, so the callback adds one float to
#: it and does nothing else: no division, no floor, no beat arithmetic.
LOOP_START = 10
LOOP_LEN = 11
#: Deck A's playback rate multiplier, 1.0 for normal. Negative plays backwards,
#: which is all `backspin` is.
RATE_A = 12
#: Each deck's filter knob, -1..1 (negative low-pass, positive high-pass, 0
#: open), and the resonance both decks use, 0..1. Knob positions, never
#: frequencies or coefficients: each deck's prebuilt table turns a position
#: into coefficients, so the callback assigns these like any other column.
FROM_FILTER = 13
TO_FILTER = 14
FILTER_RES = 15
#: How much of deck A, and of its echo tail, feeds the reverb. The reverb's
#: tail keeps ringing after this falls to zero; that is the point of it.
REVERB_SEND = 16
#: Level of the noise riser. The riser itself is rendered on the control
#: thread when the transition is armed; the callback only plays it back.
RISER_GAIN = 17
N_COLS = 18
#: Deck A's own columns: what a hold (7a D9) delays.
_DECK_A_COLS = [FROM_GAIN, FROM_LOW, FROM_MID, FROM_HIGH, ECHO_SEND, LOOP_BEATS,
                RATE_A, FROM_FILTER, REVERB_SEND]

#: Length of the two shorter styles, in bars.
#: echo_out: 4 bars since round 2 (operator: "echo out happens too fast", "isn't
#: noticeable"); TRANSITION_ECHO_OUT_LONG=0 restores 2.
ECHO_OUT_BARS: float = 4.0 if config.TRANSITION_ECHO_OUT_LONG else 2.0
FILTER_SWEEP_BARS: float = 8.0
#: How far `filter_sweep` turns deck A's knob toward high-pass. 0.9 of the way
#: is a cutoff near 6 kHz: the track is thinned to its hats, not muted.
FILTER_SWEEP_DEPTH: float = 0.9
#: And how much it rings: enough to hear the cutoff climb.
FILTER_SWEEP_RESONANCE: float = 0.4

# --- effects -------------------------------------------------------------------

#: `reverb_out`: deck A's last bars go into the echo, and the echo into a
#: reverb whose tail rings on over the incoming track.
REVERB_OUT_BARS: float = 4.0
#: How long the reverb keeps ringing after its send closes, in seconds.
REVERB_TAIL_SECONDS: float = 3.0
#: `brake`: the outgoing record stops over this many beats, like a turntable
#: with its motor switched off.
BRAKE_BEATS: int = 2
#: `noise_riser`: white noise swept upward over the bars before the hand-over.
NOISE_RISER_BARS: int = 8
#: The riser's level at its peak. Kept well under the music: it is tension on
#: top of a mix, not a second track.
RISER_LEVEL: float = 0.22
#: `filter_echo`: deck A filters out while an echo carries its last bars.
FILTER_ECHO_BARS: float = 8.0

#: Echo delay, in beats. A dotted eighth is the standard DJ delay: it fills the
#: bar without landing on the beat the incoming track is about to occupy.
ECHO_DELAY_BEATS: float = 0.75
#: How much of the delayed signal is fed back in. Below 1 so the tail dies.
ECHO_FEEDBACK: float = 0.45
#: Level the repeats come back into the mix at. Fixed, and deliberately not the
#: send: the send decides what goes INTO the delay line, and repeats already in
#: it must keep sounding and decay by themselves after the send closes. Scaling
#: the output by the send too was a bug -- closing the send silenced the tail.
ECHO_RETURN: float = 0.8
#: The echo keeps running until its repeats have decayed this far (-60 dB),
#: including past the hand-over into the incoming track.
ECHO_RING_OUT_DB: float = -60.0
#: `echo_out`'s own delay and feedback (to-do 4.4): repeats on the beat, each
#: 3.7 dB under the last, so they are still heard about two bars after the
#: send closes. 0.65 is the feedback that gives a 4-bar tail at a one-beat
#: delay (docs/mixxx-research.md, d).
ECHO_OUT_DELAY_BEATS: float = 1.0
#: Round 3: 0.6, from 0.65 -- "too much echo" on Low (a continuous vocal,
#: whose repeats pile up), while Wild Ones "sounds good"; the 4-bar window
#: is what made it noticeable there, and stays.
ECHO_OUT_FEEDBACK: float = 0.6
#: And the level its repeats come back at (every other echo: ECHO_RETURN).
#: Round 2: up from 0.8, the operator could not hear the throw on Wild Ones;
#: round 3: 0.9, for the same reason as the feedback.
ECHO_OUT_RETURN: float = 0.9 if config.TRANSITION_ECHO_OUT_LONG else ECHO_RETURN


# =============================================================================
# The transition parameter space
# =============================================================================
#
# The five named styles are presets in this space, not the only points in it.
# A model may design anywhere inside it; it may not step outside it, and it
# never sees a sample position, a bar boundary or an absolute time. Everything
# here is expressed relative to the transition's own length, and the length
# itself is an INPUT to `phrase.plan_transition`, which still decides where the
# transition sits by working backwards from mix-out.

#: Gain curve shapes. What each one does to the pair of faders.
CURVES: tuple[str, ...] = (
    "equal_power",   # cos/sin: two uncorrelated tracks sum to the level of one
    "linear",        # constant amplitude sum; dips in power through the middle
    "fast_in",       # the incoming deck arrives early and sits under the outgoing
    "slow_in",       # the incoming deck holds back, then lands late
    "s_curve",       # slow at both ends, quick through the middle
)

#: What, if anything, sweeps.
FILTER_SWEEPS: tuple[str, ...] = ("none", "hp_out", "lp_in")

#: Bounds. The supervisor enforces these; they live here because they describe
#: the space itself rather than any one caller's policy.
LENGTH_BARS_RANGE: tuple[float, float] = (4.0, 32.0)
LOW_SWAP_BARS_RANGE: tuple[int, int] = (1, 8)
DECK_B_LOW_DELAY_RANGE: tuple[int, int] = (0, 16)
ECHO_BARS_RANGE: tuple[int, int] = (0, 4)
INTENSITY_RANGE: tuple[float, float] = (0.0, 1.0)
FILTER_RESONANCE_RANGE: tuple[float, float] = (0.0, 1.0)
REVERB_BARS_RANGE: tuple[int, int] = (0, 4)
#: A brake is one or two beats, or none.
BRAKE_BEATS_CHOICES: tuple[int, ...] = (0, 1, 2)
#: A riser is 4 to 8 bars, or none.
RISER_BARS_CHOICES: tuple[int, ...] = (0, 4, 5, 6, 7, 8)
LOOP_OUT_BARS_RANGE: tuple[float, float] = (0.0, 8.0)
BACKSPIN_BARS_RANGE: tuple[float, float] = (0.0, 4.0)
DOUBLE_DROP_BARS_RANGE: tuple[float, float] = (0.0, 16.0)
#: Only these two divisions: a stutter coarser than an eighth is a loop, and
#: finer than a sixteenth is a buzz.
BEAT_REPEAT_DIVISIONS: tuple[int, ...] = (0, 8, 16)
ALIGN_MODES: tuple[str, ...] = ("phrase", "drop")

#: `drop_swap`, `beat_repeat_in` and `backspin` are short gestures: a bar or so
#: of something violent at the END of an otherwise ordinary window. The window
#: is the schema's minimum length rather than the gesture's own, for two
#: reasons. A deck needs a run-up -- the incoming track has to be somewhere
#: before it is slammed in -- and a preset that reported a shorter length than
#: the live path arms it with is exactly how :mod:`djai.render` and
#: :mod:`djai.cli` came to disagree about how long a transition was.
SHORT_GESTURE_BARS: float = LENGTH_BARS_RANGE[0]


@dataclass(frozen=True)
class TransitionParams:
    """One transition, as a shape rather than as a name.

    Every field is relative to the transition's own length. There is no field
    here that can carry a sample position, a frame, a bar number in the track,
    or a wall-clock time -- which is the structural reason a model working in
    this space cannot compute timing even if it tried to.
    """

    length_bars: float = TRANSITION_BARS
    curve: str = "equal_power"
    #: Bar within the transition where the low band hands over, or None for no
    #: managed swap (each deck's low band then follows its own fader).
    low_swap_bar: int | None = None
    #: How long that handover takes. 1 is effectively instant.
    low_swap_bars: int = 1
    deck_a_high_rolloff: bool = False
    #: Hold the incoming deck's low band out for this many bars.
    deck_b_low_delay_bars: int = 0
    #: Bars of beat-synced echo on the outgoing deck as it leaves.
    echo_bars: int = 0
    filter_sweep: str = "none"
    #: How much the swept filter rings at its cutoff, 0..1. Only heard when
    #: `filter_sweep` is not "none".
    filter_resonance: float = 0.0
    #: "mix_in", or "hot_cue_N" for a marker on the incoming track.
    entry_point: str = "mix_in"
    #: How far each effect is taken. Scales depth, never timing.
    intensity: float = 0.5

    # --- the high-energy set -------------------------------------------------
    #: Loop length deck A rolls out on, in bars. 0 for no loop.
    loop_out_bars: float = 0.0
    #: Halve that loop as it goes, building tension.
    loop_halving: bool = False
    #: Slice division for a stutter: eighths or sixteenths.
    beat_repeat_division: int = 0
    #: Bars a backspin runs over. 0 for none.
    backspin_bars: float = 0.0
    #: Bars both drops play together. 0 for none.
    double_drop_bars: float = 0.0
    #: "phrase" lines the transition up on a phrase boundary; "drop" lines the
    #: two tracks' drops up with each other.
    align_mode: str = "phrase"

    # --- effects -----------------------------------------------------------
    #: Bars of reverb, fed by deck A and its echo, over the end of the window.
    reverb_bars: int = 0
    #: Beats a brake stops deck A over, at the very end. 0 for none.
    brake_beats: int = 0
    #: Bars of noise riser ending at the hand-over. 0 for none.
    riser_bars: int = 0
    #: Ask placement to steer clear of two vocals at once. The supervisor
    #: refuses a clash either way; this decides whether placement tries to
    #: avoid one before it gets that far.
    vocal_aware: bool = True

    #: Bars deck A stays exactly as it starts (full, unfiltered) before its
    #: designed exit plays, squeezed into the rest of the blend. Set only by
    #: :func:`repair_floor` when deck B's music has not arrived yet (7a D9);
    #: not part of the schema a model returns.
    deck_a_hold_bars: int = 0

    #: Which preset this came from, or "llm" when a model designed it. Not
    #: part of the schema a model returns -- it is provenance, for the log.
    name: str = "llm"

    def to_schema(self) -> dict:
        """The twenty-one fields, in the shape the model is asked to return."""
        return {
            "length_bars": self.length_bars,
            "curve": self.curve,
            "low_swap_bar": self.low_swap_bar,
            "low_swap_bars": self.low_swap_bars,
            "deck_a_high_rolloff": self.deck_a_high_rolloff,
            "deck_b_low_delay_bars": self.deck_b_low_delay_bars,
            "echo_bars": self.echo_bars,
            "filter_sweep": self.filter_sweep,
            "filter_resonance": self.filter_resonance,
            "entry_point": self.entry_point,
            "intensity": self.intensity,
            "loop_out_bars": self.loop_out_bars,
            "loop_halving": self.loop_halving,
            "beat_repeat_division": self.beat_repeat_division,
            "backspin_bars": self.backspin_bars,
            "double_drop_bars": self.double_drop_bars,
            "align_mode": self.align_mode,
            "reverb_bars": self.reverb_bars,
            "brake_beats": self.brake_beats,
            "riser_bars": self.riser_bars,
            "vocal_aware": self.vocal_aware,
        }

    def hot_cue_index(self) -> int | None:
        """The cue number in ``entry_point``, or None for a mix-in entry."""
        if not self.entry_point.startswith("hot_cue_"):
            return None
        try:
            return int(self.entry_point.split("_")[-1])
        except ValueError:
            return None


#: Styles that are only themselves when both tracks' drops line up.
DROP_STYLES: frozenset = frozenset({"drop_swap", "double_drop"})
#: What a drop style plays when no drops line up (P1.3, DECISIONS.md): the
#: same low-end hand-over, on a phrase line.
DROP_STYLE_ALTERNATIVE: str = "bass_swap"


def preset_params(style: str, transition_bars: float | None = None) -> TransitionParams:
    """The named styles, expressed in the parameter space.

    These are what a model's design is compared against, what it falls back to
    when its answer is unusable, and what runs when there is no model at all.
    """
    length = TRANSITION_BARS if transition_bars is None else transition_bars
    if style == "cut":
        # A cut has no shape to speak of. It keeps the schema's floor for
        # length because the arm path measures it in blocks, not bars.
        return TransitionParams(
            length_bars=LENGTH_BARS_RANGE[0], curve="fast_in",
            low_swap_bar=0, low_swap_bars=1, intensity=1.0, name="cut",
        )
    if style == "echo_out":
        return TransitionParams(
            length_bars=ECHO_OUT_BARS, curve="fast_in",
            low_swap_bar=int(ECHO_OUT_BARS // 2), low_swap_bars=1,
            echo_bars=int(ECHO_OUT_BARS), intensity=0.8, name="echo_out",
        )
    if style == "filter_sweep":
        return TransitionParams(
            length_bars=FILTER_SWEEP_BARS, curve="s_curve",
            low_swap_bar=None, low_swap_bars=1,
            deck_a_high_rolloff=False, filter_sweep="hp_out",
            filter_resonance=FILTER_SWEEP_RESONANCE,
            intensity=FILTER_SWEEP_DEPTH, name="filter_sweep",
        )
    if style == "loop_roll_out":
        return TransitionParams(
            length_bars=style_bars(style), curve="fast_in",
            low_swap_bar=None, loop_out_bars=LOOP_ROLL_BARS[0],
            loop_halving=True, intensity=0.9, name="loop_roll_out",
        )
    if style == "drop_swap":
        # No entry_point here: the drop is found by `align_mode`, which works
        # off the cue's LABEL. A hot cue number would be a guess about a
        # particular track's cue list.
        return TransitionParams(
            length_bars=style_bars(style), curve="fast_in",
            low_swap_bar=None, align_mode="drop",
            intensity=1.0, name="drop_swap",
        )
    if style == "beat_repeat_in":
        return TransitionParams(
            length_bars=style_bars(style), curve="fast_in",
            low_swap_bar=None, beat_repeat_division=BEAT_REPEAT_DIVISION,
            intensity=0.95, name="beat_repeat_in",
        )
    if style == "backspin":
        return TransitionParams(
            length_bars=style_bars(style), curve="fast_in",
            low_swap_bar=None, backspin_bars=BACKSPIN_BARS,
            intensity=0.9, name="backspin",
        )
    if style == "double_drop":
        return TransitionParams(
            length_bars=style_bars(style), curve="equal_power",
            low_swap_bar=0, double_drop_bars=DOUBLE_DROP_BARS,
            align_mode="drop",
            intensity=0.8, name="double_drop",
        )
    if style == "reverb_out":
        return TransitionParams(
            length_bars=REVERB_OUT_BARS, curve="fast_in",
            low_swap_bar=int(REVERB_OUT_BARS // 2), low_swap_bars=1,
            echo_bars=2, reverb_bars=2, intensity=0.8, name="reverb_out",
        )
    if style == "brake":
        return TransitionParams(
            length_bars=SHORT_GESTURE_BARS, curve="fast_in",
            low_swap_bar=int(SHORT_GESTURE_BARS) - 1, low_swap_bars=1,
            brake_beats=BRAKE_BEATS, intensity=0.9, name="brake",
        )
    if style == "noise_riser":
        return TransitionParams(
            length_bars=float(NOISE_RISER_BARS), curve="slow_in",
            low_swap_bar=NOISE_RISER_BARS - 1, low_swap_bars=1,
            riser_bars=NOISE_RISER_BARS, intensity=0.9, name="noise_riser",
        )
    if style == "filter_echo":
        return TransitionParams(
            length_bars=FILTER_ECHO_BARS, curve="s_curve",
            low_swap_bar=None, filter_sweep="hp_out",
            filter_resonance=FILTER_SWEEP_RESONANCE, echo_bars=2,
            intensity=0.85, name="filter_echo",
        )
    if style != "bass_swap":
        import logging
        logging.getLogger(__name__).warning("unknown style %r: bass_swap preset", style)
    swap = bass_swap_bar(length) if config.TRANSITION_BASS_SWAP_ON_PHRASE else length * BASS_SWAP_AT
    return TransitionParams(
        length_bars=length, curve="equal_power",
        low_swap_bar=int(swap), low_swap_bars=1,
        intensity=0.5, name="bass_swap",
    )


PRESETS: tuple[str, ...] = STYLES


def style_bars(style: str, transition_bars: float | None = None) -> float:
    """How long a style runs, in bars. ``cut`` is sub-bar and reports 0.

    This has to agree with the ``length_bars`` of the same style's preset: the
    live path arms from the preset and the renderer arms from here, and when
    they disagree the render is not the transition that ships.
    """
    if style == "cut":
        return 0.0
    if style == "echo_out":
        return ECHO_OUT_BARS
    if style == "filter_sweep":
        return FILTER_SWEEP_BARS
    if style == "loop_roll_out":
        return LOOP_ROLL_STEP_BARS * len(LOOP_ROLL_BARS)
    if style in ("drop_swap", "beat_repeat_in", "backspin"):
        return SHORT_GESTURE_BARS
    if style == "double_drop":
        return DOUBLE_DROP_BARS
    if style == "reverb_out":
        return REVERB_OUT_BARS
    if style == "brake":
        return SHORT_GESTURE_BARS
    if style == "noise_riser":
        return float(NOISE_RISER_BARS)
    if style == "filter_echo":
        return FILTER_ECHO_BARS
    return TRANSITION_BARS if transition_bars is None else transition_bars


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * _clamp01(t)


def _segment(t: float, start: float, end: float) -> float:
    """Progress within a sub-window of the transition, clamped to 0..1."""
    if end <= start:
        return 1.0 if t >= end else 0.0
    return _clamp01((t - start) / (end - start))


def bass_swap_bar(length: float) -> float:
    """Where the default `bass_swap` hands the low end over, in bars.

    On the phrase line nearest the blend's midpoint, the later one on a tie:
    8-bar lines in a blend of 16 bars or more, 4-bar lines in a shorter one.
    The blend starts on deck A's phrase line and deck B enters on its own
    (:func:`djai.phrase.phrase_entry_frame`), so the line is a phrase of both.
    The midpoint of the default 24-bar blend is bar 12 -- the middle of an
    8-bar phrase (PROGRESS.md, musical weaknesses: "bass swaps at exactly the
    midpoint regardless of either track's phrases") -- so it moves to bar 16;
    a 16- or 32-bar blend's midpoint is already on a line and stays.
    Later, not earlier, on a tie: moved earlier, a swap has left the room
    without bass before (see :func:`bass_handover`).
    """
    line = 8.0 if length >= 16 else 4.0
    mid = length * BASS_SWAP_AT
    lower = math.floor(mid / line) * line
    upper = lower if lower == mid else lower + line
    pick = upper if upper - mid <= mid - lower else lower
    return pick if 0.0 < pick < length else mid


def _row_bass_swap(t: float, row) -> None:
    g = gains_at(t * TRANSITION_BARS, TRANSITION_BARS)
    row[FROM_GAIN] = g.from_gain
    row[FROM_LOW] = g.from_low
    row[TO_GAIN] = g.to_gain
    row[TO_LOW] = g.to_low
    if config.TRANSITION_BASS_SWAP_ON_PHRASE:
        # Same equal-power faders; the low end changes hands on a phrase line.
        swapped = t * TRANSITION_BARS >= bass_swap_bar(TRANSITION_BARS)
        row[FROM_LOW] = 0.0 if swapped else 1.0
        row[TO_LOW] = 1.0 if swapped else 0.0


def _row_cut(t: float, row) -> None:
    """A hard switch: deck A is already gone on the first row."""
    row[FROM_GAIN] = 0.0
    row[TO_GAIN] = 1.0


def _row_echo_out(t: float, row) -> None:
    """Dry A falls, its echo send rises and then decays, B enters clean."""
    if config.TRANSITION_ECHO_OUT_TAIL:
        # The throw (to-do 4.4; PROGRESS.md: "at 2 bars, very short for the
        # move"). Deck A plays into the echo and its fader and the send are
        # both down by three quarters of the window, on smooth curves: the
        # send is not ramped inside a block, and closing it over an eighth of
        # the window stepped it a third per block when the play-now path
        # squeezed the throw into one bar, and clicked (test_live_robustness,
        # test_actions fuzz). The last quarter is tail alone. From there the
        # repeats -- one beat apart, ECHO_OUT_FEEDBACK each --
        # decay by themselves over the incoming track, ringing on past the
        # hand-over: about four bars of echo in all. Mixxx lets a tail ring
        # the same way, by turning the send down and leaving the delay line
        # running (mixxx src/effects/backends/builtin/echoeffect.cpp,
        # EchoEffect::processChannel); djai's own implementation.
        row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.0, 0.75))
        row[ECHO_SEND] = (math.sin(_HALF_PI * _segment(t, 0.0, 0.25))
                          * math.cos(_HALF_PI * _segment(t, 0.25, 0.75)))
        row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
        row[TO_LOW] = 1.0 if t >= 0.5 else 0.0
        row[FROM_LOW] = 0.0 if t >= 0.5 else 1.0
        return
    # Dry signal down over the first three quarters, so the tail is audible
    # against B rather than fighting A's own dry output.
    row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.0, 0.75))
    # Send peaks early, then falls away so the repeats thin out.
    send_up = _segment(t, 0.0, 0.25)
    send_down = _segment(t, 0.5, 1.0)
    row[ECHO_SEND] = _clamp01(send_up * (1.0 - send_down))
    # B comes in clean and full-range underneath.
    row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
    row[TO_LOW] = 1.0 if t >= 0.5 else 0.0
    row[FROM_LOW] = 0.0 if t >= 0.5 else 1.0


def _row_filter_sweep(t: float, row) -> None:
    """Deck A's filter knob turns toward high-pass: the track thins from the bottom up.

    A real resonant high-pass on the deck, swept from 20 Hz to about 6 kHz --
    exponentially in frequency, because the knob is -- with a little resonance
    so the cutoff is heard climbing. It used to be imitated by dropping the
    three EQ bands in turn, which sounds like three steps rather than a sweep.
    """
    row[FROM_FILTER] = FILTER_SWEEP_DEPTH * _segment(t, 0.0, 0.9)
    row[FILTER_RES] = FILTER_SWEEP_RESONANCE
    # Level holds while the body thins, then closes out at the end.
    row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.75, 1.0))
    # B rises from the start -- it is what carries the bottom end once A's is
    # gone.
    row[TO_GAIN] = math.sin(_HALF_PI * _segment(t, 0.0, 0.6))
    if not config.TRANSITION_FILTER_SWEEP_BASS_HOLD:
        row[TO_LOW] = 1.0
        return
    # B's low band waits for A's high-pass to clear the bass range. B used to
    # enter full-range on the first bar while A's cutoff was still near
    # 20-100 Hz, and for those bars two basslines played (PROGRESS.md,
    # musical weaknesses). B's bass comes in on the first bar line after the
    # cutoff passes FLOOR_HP_HZ, the point where a high-pass has taken a
    # deck's bass away. A's EQ stays untouched: the filter does that work.
    row[TO_LOW] = 1.0 if t >= _filter_sweep_swap_t() else 0.0


def _filter_sweep_swap_t() -> float:
    """Where `filter_sweep` hands the bass over, as a fraction of its window.

    The first bar line after deck A's swept high-pass reaches
    :data:`FLOOR_HP_HZ` -- above that a high-pass has taken a deck's bass away
    -- and never before :data:`FILTER_SWEEP_BASS_BAR`.
    """
    from djai.deck import FILTER_HP_MAX_HZ, FILTER_HP_OPEN_HZ

    knob = math.log(FLOOR_HP_HZ / FILTER_HP_OPEN_HZ) / math.log(FILTER_HP_MAX_HZ / FILTER_HP_OPEN_HZ)
    cleared = knob / FILTER_SWEEP_DEPTH * 0.9   # the sweep's knob is linear in t to 0.9
    bar = max(math.ceil(cleared * FILTER_SWEEP_BARS), FILTER_SWEEP_BASS_BAR)
    return bar / FILTER_SWEEP_BARS


#: The earliest bar of `filter_sweep` deck B's bass may enter on: the
#: half-phrase line. Round 2: at bar 3, the first bar the cutoff allowed, the
#: operator heard B's bass "came in too early and masked the filter sweep".
FILTER_SWEEP_BASS_BAR: int = 4


def _low_handover(row, x: float) -> None:
    """Hand the low band from A to B across ``x`` in 0..1.

    The one thing none of the high-energy styles may do is let two basslines
    play at once, and the one thing they must not do either is leave a gap
    where neither has one.
    """
    row[FROM_LOW] = 1.0 - x
    row[TO_LOW] = x


def _held_entry(row, t: float, start: float) -> None:
    """Deck B kept out of deck A's gesture: silent, then low-passed, then open.

    To-do 4.7 (PROGRESS.md, musical weaknesses: "Deck B rises across the
    whole window, so its build is audible under deck A's gesture"). Silent
    until ``start``, where A's gesture reaches its last stretch; from there B
    rises under a low-pass that opens as it comes up, so what is heard of it
    is a muffled arrival, and it is only full and open as the gesture ends.
    Continuous, not a cut: every lane still moves at most a tenth per block.
    """
    x = _segment(t, start, 1.0)
    row[TO_GAIN] = math.sin(_HALF_PI * x)
    row[TO_FILTER] = -HELD_ENTRY_LOWPASS * (1.0 - x) if x > 0.0 else 0.0


#: How far deck B's filter is turned toward low-pass as a held entry begins:
#: a cutoff near 1 kHz, the track heard as through a wall.
HELD_ENTRY_LOWPASS: float = 0.6


def _row_loop_roll_out(t: float, row) -> None:
    """Deck A loops its last region, halving the loop as tension builds.

    4 bars, then 2, then 1, then half a bar, two bars at each length. Deck B
    rises underneath across the whole roll, so that when the loop releases on
    the final downbeat there is a track already there to release into -- the
    roll is the tension, the hand-over is its resolution.
    """
    total = LOOP_ROLL_STEP_BARS * len(LOOP_ROLL_BARS)
    bar = t * total
    index = min(len(LOOP_ROLL_BARS) - 1, int(bar // LOOP_ROLL_STEP_BARS))
    row[LOOP_BEATS] = LOOP_ROLL_BARS[index] * 4.0
    if config.TRANSITION_CUT_INTO_DROP:
        # Round 3 (operator: "the roll out on the second track should be a
        # direct cut to a high energy drop"): the roll plays alone at full,
        # deck B silent, and build_envelope cuts it over on the release.
        row[FROM_GAIN] = 1.0
        row[TO_GAIN] = 0.0
        row[TO_LOW] = 1.0   # silent until the cut; open so no band steps there
        return
    if config.TRANSITION_HOLD_INCOMING:
        # B waits out the long loops and arrives under a low-pass while the
        # short ones build; the roll stays whole until its last quarter and
        # the bass changes hands over the final bar, on the release.
        row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.75, 1.0))
        _held_entry(row, t, 0.5)
        _low_handover(row, _segment(t, 1.0 - 1.0 / total, 1.0))
        return
    # The roll stays up through the first half, then thins as B arrives. It is
    # never cut off: the last row hands over, and the deck's own gain ramp
    # carries the final step.
    row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.5, 1.0))
    row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
    _low_handover(row, _segment(t, 0.5, 0.55))


def _row_drop_swap(t: float, row) -> None:
    """A's last phrase into B's drop: A thins and goes, B lands on the drop.

    ``align_mode="drop"`` is what makes this a drop swap -- it puts the end of
    the window on both tracks' drop cues. Everything here is the run-up to
    that moment. A loses its top end through the back half and its level over
    the final bar, so the arrival sounds like a switch rather than the end of
    a fade; B rises underneath and is full when the drop lands.
    """
    row[FROM_HIGH] = 1.0 - _segment(t, 0.5, 1.0)
    row[FROM_GAIN] = math.cos(_HALF_PI * _segment(t, 0.75, 1.0))
    if config.TRANSITION_HOLD_INCOMING:
        # B stays out of the run-up and comes up, muffled, over its last
        # quarter, opening onto the drop.
        _held_entry(row, t, 0.75)
    else:
        row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
    _low_handover(row, _segment(t, 0.75, 1.0))


def _row_beat_repeat_in(t: float, row) -> None:
    """A's final bar stuttered in slices, then a hard hand-over to B.

    The stutter is a loop of one slice. A 1/16 division is a quarter-beat
    loop, which the deck handles like any other -- the slice length is in
    beats, so nothing here computes a sample position.
    """
    total = SHORT_GESTURE_BARS
    start = (total - BEAT_REPEAT_BARS) / total
    if t >= start:
        row[LOOP_BEATS] = 4.0 / BEAT_REPEAT_DIVISION
    x = _segment(t, start, 1.0)
    row[FROM_GAIN] = math.cos(_HALF_PI * x)
    if config.TRANSITION_HOLD_INCOMING:
        # B is silent until the stutter and comes up through it, muffled,
        # opening as the slices run out.
        _held_entry(row, t, start)
    else:
        row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
    _low_handover(row, x)


def _row_backspin(t: float, row) -> None:
    """A pitches down, reverses and decays over its final bar.

    Rate is an envelope column, not a branch in the callback: the engine
    assigns whatever the row says, and negative plays backwards.
    """
    total = SHORT_GESTURE_BARS
    if config.TRANSITION_BACKSPIN_FAST:
        # A hand on the platter, then the platter on its own. Over the last
        # BACKSPIN_BEATS -- 1.4 s at 128 BPM -- the hand yanks the record from
        # forward to BACKSPIN_PEAK_RATE backwards in the spin's first fifth
        # (a quarter sine, so the yank is sharp but never a step), and then
        # it spins down under friction to BACKSPIN_COAST_RATE as its level
        # falls. Round 2 (operator: 0.7 s was "way too short", not
        # convincing); the bar-long linear ramp before that was "seasick".
        start = 1.0 - BACKSPIN_BEATS / (total * 4.0)
        x = _segment(t, start, 1.0)
        yank = BACKSPIN_YANK
        if x < yank:
            rate = 1.0 + (BACKSPIN_PEAK_RATE - 1.0) * math.sin(_HALF_PI * x / yank)
        else:
            rate = BACKSPIN_PEAK_RATE + (BACKSPIN_COAST_RATE - BACKSPIN_PEAK_RATE) * (x - yank) / (1.0 - yank)
        row[RATE_A] = rate
        if config.TRANSITION_CUT_INTO_DROP:
            # Round 3 (operator: "spin doesn't work at all"): deck B rose
            # across the window and was at 93-100% through the spin, burying
            # it. Now the spin is heard alone, fading as it winds down, and
            # build_envelope cuts deck B in on its drop as the record stops.
            # (Held at full for its first half, a roll played on top of the
            # spin clicked at full level in the action fuzz.)
            row[FROM_GAIN] = (1.0 - x) ** 1.5
            row[TO_GAIN] = 0.0
            row[TO_LOW] = 1.0   # silent until the cut; open so no band steps there
            return
        row[FROM_GAIN] = (1.0 - x) ** 1.5
        row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
        # The bass changes hands in the spin's first 35%, as fast as the lanes
        # may move (a tenth a block): across all of a spin this long, both
        # basslines were up for a bar.
        _low_handover(row, _segment(x, 0.0, 0.35))
        return
    start = (total - BACKSPIN_BARS) / total
    x = _segment(t, start, 1.0)
    row[RATE_A] = 1.0 + (BACKSPIN_END_RATE - 1.0) * x
    # The spin decays so it does not fight the incoming track.
    row[FROM_GAIN] = 1.0 - x ** 1.5
    row[TO_GAIN] = math.sin(_HALF_PI * _clamp01(t))
    _low_handover(row, x)


def _row_double_drop(t: float, row) -> None:
    """Both drops together, then A leaves.

    Held below unity throughout: two mastered drops summed are far hotter than
    one, and the master limiter should be catching transients here rather than
    riding the whole passage down.
    """
    head = DOUBLE_DROP_HEADROOM
    # Deck A plays its whole drop phrase and goes over the last bar; it used to
    # fade across the last quarter, from the middle of its drop. Deck B starts
    # a little under deck A (round 2: deck A was the one heard as "lowered")
    # and rises to full as A leaves.
    whole = config.TRANSITION_DOUBLE_DROP_WHOLE
    leave = 1.0 - 1.0 / DOUBLE_DROP_BARS if whole else 0.75
    b_head = head * DOUBLE_DROP_B_SHARE if whole else head
    row[FROM_GAIN] = head * (1.0 - _segment(t, leave, 1.0))
    row[TO_GAIN] = b_head + (1.0 - b_head) * _segment(t, leave, 1.0)
    # Both basslines at once is the one thing that will not work, so A's low
    # goes immediately and B carries the bottom end.
    row[FROM_LOW] = 0.0
    row[TO_LOW] = 1.0


_ROW_BUILDERS = {
    "bass_swap": _row_bass_swap,
    "cut": _row_cut,
    "echo_out": _row_echo_out,
    "filter_sweep": _row_filter_sweep,
    "loop_roll_out": _row_loop_roll_out,
    "drop_swap": _row_drop_swap,
    "beat_repeat_in": _row_beat_repeat_in,
    "backspin": _row_backspin,
    "double_drop": _row_double_drop,
    # The effect styles are points in the parameter space and are built by the
    # same maths a designed transition uses, so a preset and a design asking
    # for the same effect cannot drift apart.
    "reverb_out": lambda t, row: _row_from_params(preset_params("reverb_out"), t, row),
    "brake": lambda t, row: _row_from_params(preset_params("brake"), t, row),
    "noise_riser": lambda t, row: _row_from_params(preset_params("noise_riser"), t, row),
    "filter_echo": lambda t, row: _row_from_params(preset_params("filter_echo"), t, row),
}


def _curve_pair(shape: str, t: float) -> tuple[float, float]:
    """Outgoing and incoming fader positions at ``t`` in 0..1."""
    t = _clamp01(t)
    if shape == "linear":
        return 1.0 - t, t
    if shape == "fast_in":
        # The incoming deck arrives early and waits underneath.
        return math.cos(_HALF_PI * t), math.sin(_HALF_PI * math.sqrt(t))
    if shape == "slow_in":
        # It holds back, then lands.
        return math.cos(_HALF_PI * (t * t)), math.sin(_HALF_PI * t * t)
    if shape == "s_curve":
        s = t * t * (3.0 - 2.0 * t)
        return math.cos(_HALF_PI * s), math.sin(_HALF_PI * s)
    if shape == "hold_out":
        # Floor repair only, never designed (not in CURVES): the outgoing deck
        # holds like slow_in, the incoming arrives on the s_curve. slow_in held
        # deck B down too, and She Makes Me Go came in "a bit weak" (D39).
        s = t * t * (3.0 - 2.0 * t)
        return math.cos(_HALF_PI * (t * t)), math.sin(_HALF_PI * s)
    # equal_power, and anything unrecognised, which the supervisor will have
    # rejected long before it reaches here.
    return math.cos(_HALF_PI * t), math.sin(_HALF_PI * t)


def _row_from_params(p: TransitionParams, t: float, row) -> None:
    """One envelope row for an arbitrary point in the parameter space.

    Control thread only, and only ever at build time. Everything here is
    ordinary float maths over ``t``; the audio thread reads the finished array.
    """
    length = max(1e-6, p.length_bars)
    bar = t * length
    depth = _clamp01(p.intensity)

    from_gain, to_gain = _curve_pair(p.curve, t)
    row[FROM_GAIN] = from_gain
    row[TO_GAIN] = to_gain

    # --- low band -----------------------------------------------------------
    # The incoming deck's low can be held out for a while regardless of the
    # swap: that is what stops two basslines arriving together.
    b_low_open = 1.0
    if p.deck_b_low_delay_bars > 0:
        b_low_open = 1.0 if bar >= p.deck_b_low_delay_bars else 0.0

    if p.low_swap_bar is None:
        # No managed swap: each deck's low band simply follows its fader.
        row[FROM_LOW] = 1.0
        row[TO_LOW] = b_low_open
    else:
        swap_at = float(p.low_swap_bar)
        over = max(1e-6, float(p.low_swap_bars))
        # Ramps across `low_swap_bars`, so 1 bar is effectively the instant
        # handover the original bass swap does.
        x = _clamp01((bar - swap_at) / over)
        row[FROM_LOW] = 1.0 - x
        row[TO_LOW] = x * b_low_open

    # --- deck A's high band --------------------------------------------------
    if p.deck_a_high_rolloff:
        # Rolls away over the back half, as far as intensity asks.
        row[FROM_HIGH] = 1.0 - depth * _segment(t, 0.4, 1.0)
    else:
        row[FROM_HIGH] = 1.0

    # --- sweeps ---------------------------------------------------------------
    if p.filter_sweep == "hp_out":
        # Deck A's filter turns toward high-pass, as far as intensity asks --
        # from the bass swap on, when there is one: swept from the first bar,
        # it took deck A's bass away before deck B's arrived (Phase 7b D24;
        # ear check: #5's "gap with no energy", #6). Swap the bass, then
        # filter the outgoing.
        # From the swap's END: from its start, deck A was high-passed out of
        # its bass while deck B's low band was still ramping up (eval pair 6,
        # 1.5 s with neither).
        # The old 0.85 cap started it before a late swap (bar 21 of 24).
        if p.low_swap_bar is None:
            start, end = 0.0, 0.9
        elif config.TRANSITION_HP_AFTER_SWAP:
            start = (float(p.low_swap_bar) + float(p.low_swap_bars)) / length
            end = max(0.9, start + 0.05)
        else:
            start, end = min(0.85, float(p.low_swap_bar) / length), 0.9
        row[FROM_FILTER] = depth * _segment(t, start, end)
        row[FILTER_RES] = p.filter_resonance
    elif p.filter_sweep == "lp_in":
        # Deck B arrives low-passed and opens up.
        row[TO_FILTER] = -depth * (1.0 - _segment(t, 0.1, 0.85))
        row[FILTER_RES] = p.filter_resonance

    # --- echo send ------------------------------------------------------------
    if p.echo_bars > 0:
        # Runs over the final `echo_bars`, rising as the dry signal leaves and
        # falling away before the end so the tail does not run into deck B.
        start = max(0.0, length - float(p.echo_bars))
        x = _clamp01((bar - start) / max(1e-6, length - start))
        row[ECHO_SEND] = depth * _clamp01(x * 2.0) * _clamp01((1.0 - x) * 2.5)

    # --- the high-energy set --------------------------------------------------
    # Every one of these is a gesture at the END of the window, sized in bars of
    # the window's own length. A designed value arrives already bounded by the
    # supervisor; it is clamped to the window again here because a 4-bar spin
    # inside a 4-bar transition and a 4-bar spin inside a 32-bar one are
    # different gestures, and only the second is what was asked for.
    if p.loop_out_bars > 0:
        # Deck A loops its last region. Halving spends LOOP_ROLL_STEP_BARS at
        # each length, so the roll's span is set by how many halvings there are;
        # without halving the one length simply runs twice.
        span = (
            LOOP_ROLL_STEP_BARS * len(LOOP_ROLL_BARS)
            if p.loop_halving
            else 2.0 * float(p.loop_out_bars)
        )
        span = min(span, length)
        start = length - span
        if bar >= start:
            loop = float(p.loop_out_bars)
            if p.loop_halving:
                loop /= 2.0 ** int((bar - start) // LOOP_ROLL_STEP_BARS)
            # A quarter beat is the floor. Below that a loop stops being a loop
            # and becomes a pitched buzz.
            row[LOOP_BEATS] = max(0.25, loop * 4.0)

    if p.beat_repeat_division > 0:
        # A stutter is a one-slice loop. It wins over a roll if both are asked
        # for, being the shorter and later gesture of the two.
        if bar >= length - BEAT_REPEAT_BARS:
            row[LOOP_BEATS] = 4.0 / float(p.beat_repeat_division)

    if p.backspin_bars > 0:
        spin = min(float(p.backspin_bars), length)
        x = _segment(bar, length - spin, length)
        row[RATE_A] = 1.0 + (BACKSPIN_END_RATE - 1.0) * x
        # `min` rather than assignment: whatever the curve was already doing to
        # deck A's level, a spin may take it down further but never back up.
        row[FROM_GAIN] = min(row[FROM_GAIN], 1.0 - x ** 1.5)

    if p.double_drop_bars > 0:
        # Two drops together, both held below unity, and then A leaves. This
        # overrides the curve on purpose: the whole point is that for these
        # bars neither deck is fading.
        head = DOUBLE_DROP_HEADROOM
        together = min(float(p.double_drop_bars), length)
        # A leaves across whatever is left of the window, or across its final
        # quarter when the two drops fill the window completely.
        out = _segment(bar, together if together < length else length * 0.75, length)
        row[FROM_GAIN] = head * (1.0 - out)
        row[TO_GAIN] = head + (1.0 - head) * out
        # Two full-range basslines at once is the one thing that will not work.
        row[FROM_LOW] = 0.0
        row[TO_LOW] = b_low_open

    # --- effects -----------------------------------------------------------
    # All three are gestures at the end of the window, sized in its own bars
    # or beats, and each moves continuously: nothing here steps.
    if p.reverb_bars > 0:
        span = min(float(p.reverb_bars), length)
        x = _segment(bar, length - span, length)
        # The send opens over the first half of its span and holds; the dry
        # signal leaves across the second half, so what is left of deck A at
        # the end is its reverb. The send itself closes over the last fifth,
        # ahead of the hand-over: deck A's raw signal still feeds it, and a
        # send slammed shut in one block would click inside the tail.
        row[REVERB_SEND] = depth * _clamp01(x * 2.0) * _clamp01((1.0 - x) * 5.0)
        row[FROM_GAIN] = min(row[FROM_GAIN], 1.0 - _clamp01((x - 0.5) * 2.0))

    if p.brake_beats > 0:
        beats = length * BEATS_PER_BAR_T
        span = min(float(p.brake_beats), beats)
        x = _segment(bar * BEATS_PER_BAR_T, beats - span, beats)
        # Linear deceleration to a stop; the level falls away at the very end
        # so the stopped record is not left droning.
        row[RATE_A] = min(row[RATE_A], 1.0 - x)
        row[FROM_GAIN] = min(row[FROM_GAIN], 1.0 - x ** 3)

    if p.riser_bars > 0:
        span = min(float(p.riser_bars), length)
        x = _segment(bar, length - span, length)
        # Squared, so most of the rise is in the last bars, where it builds.
        row[RISER_GAIN] = RISER_LEVEL * max(depth, 0.25) * x * x

    # --- headroom for the sends ------------------------------------------------
    # The echo and the reverb both take deck A from before its fader and its
    # filter, so they re-inject what the dry path is taking away. Measured: in
    # a 20-minute run of nothing but `filter_echo` the master reached 1.091
    # before the limiter, and `reverb_out` 1.026, while every other style
    # stayed under 0.89. Capping each send at the headroom the dry signal
    # leaves keeps deck A, with its sends, at unity or below.
    headroom = max(0.0, 1.0 - float(row[FROM_GAIN]))
    row[ECHO_SEND] = min(row[ECHO_SEND], headroom)
    row[REVERB_SEND] = min(row[REVERB_SEND], headroom)


#: Beats per bar, for the brake. transition.py counts in bars everywhere else.
BEATS_PER_BAR_T: float = 4.0


def _resolve_loops(env, blocksize: int, bpm: float, sample_rate: int) -> None:
    """Turn each row's loop length in beats into a region in frames.

    **Control thread, at build time.** This is why the audio thread does no
    loop arithmetic: it reads a start offset and a length and assigns them.

    The start is the beat line at or before the point where a loop first
    engages, and it is held for as long as the loop stays engaged. Halving a
    loop moves its end, never its beginning -- which is what a CDJ does, and
    what stops a roll walking forward through the track.

    Offsets are relative to the outgoing deck's position at the transition's
    first block. That lands them on its beat grid because every transition is
    placed on a downbeat of that deck.

    Precision: values are stored as float32. A 32-bar offset is exact to a
    quarter of a frame and a loop length to a thirtieth, and neither error
    accumulates -- the deck wraps against the stored numbers every lap.
    """
    import math

    env[:, LOOP_START] = 0.0
    env[:, LOOP_LEN] = 0.0
    if bpm <= 0.0 or sample_rate <= 0:
        # No tempo, no grid: a loop could not be placed on a beat, so none is.
        env[:, LOOP_BEATS] = 0.0
        return
    frames_per_beat = 60.0 / bpm * sample_rate
    start = 0.0
    engaged = False
    for i in range(env.shape[0]):
        beats = float(env[i, LOOP_BEATS])
        if beats <= 0.0:
            engaged = False
            continue
        if not engaged:
            # The engine advances its frame count before it looks a row up, so
            # row i is read for the block that starts (i - 1) blocks in.
            here = max(0, i - 1) * blocksize
            start = math.floor(here / frames_per_beat) * frames_per_beat
            engaged = True
        env[i, LOOP_START] = start
        env[i, LOOP_LEN] = beats * frames_per_beat


#: The floor under a blend (Phase 7a step 4a): at every bar the decks together
#: play at least this much low end and beat, as gain x low-band level summed
#: over the decks whose mix still has drums and bass.
FLOOR_GAIN: float = 0.25  # -12 dB: a crossfade's middle dips to about 0.5, a cut-out to 0
#: Deck B's music has "arrived" at this level against its own median (7a D9):
#: -6 dB. Ear check #2's #2 entered Animals on its kick-less intro, 9-23 dB
#: under, while deck A was filtered away, and the room heard a 10 dB hole.
ARRIVED_LEVEL: float = 0.5
#: A high-pass above this has taken a deck's bass away.
FLOOR_HP_HZ: float = 150.0


def mix_carries(mix: str | None) -> bool:
    """Does this stem mix (None or "original": the whole track) keep drums and bass?"""
    from djai.stems import MIXES

    if mix in (None, "original", "full"):
        return True
    names = MIXES.get(mix, ())
    return "drums" in names and "bass" in names


def floor_bars(env, bars: float, a_mixes=(), b_mixes=(), a_bass=None, b_bass=None) -> list[int]:
    """Bars of a blend where neither deck carries the floor. Pure; control thread.

    The cut-out the operator heard (transitions #5 and #6, 2026-09-28): deck A
    thinned -- to an acapella, or high-passed -- while deck B's bass was held
    back for 8-12 bars, so for those bars nothing played a low end or a beat.

    ``env`` is the blend's envelope (one row per block). ``a_mixes`` and
    ``b_mixes`` are ``(bar, mix)`` stem moves in bars from the blend's start,
    in order; each deck starts on its whole track. A deck contributes its gain
    times its low band when its filter is not high-passing above
    :data:`FLOOR_HP_HZ` and its mix keeps drums and bass; the bar holds the
    floor when the contributions reach :data:`FLOOR_GAIN`. Summed, because a
    crossfade's middle has each deck near half and the pair at full. Sampled
    at the middle of each bar.

    ``a_bass``/``b_bass`` (Phase 7b D24): per bar, does that deck's music
    carry bass there (:func:`djai.analysis.bass_present`)? A deck whose music
    has none holds no floor, whatever its faders say. None: not known.
    """
    from djai.deck import filter_cutoff_hz

    n = int(env.shape[0])
    whole = int(bars)
    if n == 0 or whole <= 0:
        return []

    def mix_at(moves, bar):
        current = None
        for at, mix in moves:
            if at <= bar:
                current = mix
        return current

    def floor(row, gain, low, filt, mix) -> float:
        pos = float(row[filt])
        if (pos > 0.0 and filter_cutoff_hz(pos) > FLOOR_HP_HZ) or not mix_carries(mix):
            return 0.0
        return float(row[gain]) * float(row[low])

    def has(bass, i) -> float:
        return 1.0 if bass is None or i >= len(bass) or bass[i] else 0.0

    out = []
    for i in range(whole):
        row = env[min(n - 1, int((i + 0.5) / bars * n))]
        held = (floor(row, FROM_GAIN, FROM_LOW, FROM_FILTER, mix_at(a_mixes, i + 0.5)) * has(a_bass, i)
                + floor(row, TO_GAIN, TO_LOW, TO_FILTER, mix_at(b_mixes, i + 0.5)) * has(b_bass, i))
        if held < FLOOR_GAIN:
            out.append(i)
    return out


def bass_overlap_bars(env, bars: float, a_bass=None, b_bass=None) -> int:
    """Bars of a blend where both decks play a bassline. Pure; control thread.

    A deck plays one where its fader times its low band is at least
    :data:`FLOOR_GAIN`, its filter is not high-passing above
    :data:`FLOOR_HP_HZ`, and its music has bass there (``a_bass``/``b_bass``
    per bar; None: assumed). Sampled at the middle of each bar.
    """
    from djai.deck import filter_cutoff_hz

    n = int(env.shape[0])
    if n == 0 or int(bars) <= 0:
        return 0

    def plays(row, gain, low, filt, bass, i) -> bool:
        pos = float(row[filt])
        if pos > 0.0 and filter_cutoff_hz(pos) > FLOOR_HP_HZ:
            return False
        if bass is not None and i < len(bass) and not bass[i]:
            return False
        return float(row[gain]) * float(row[low]) >= FLOOR_GAIN

    count = 0
    for i in range(int(bars)):
        row = env[min(n - 1, int((i + 0.5) / bars * n))]
        if (plays(row, FROM_GAIN, FROM_LOW, FROM_FILTER, a_bass, i)
                and plays(row, TO_GAIN, TO_LOW, TO_FILTER, b_bass, i)):
            count += 1
    return count


def bar_levels(analysis, first_bar: float, bars: float) -> list[float]:
    """A deck's music per bar from ``first_bar``, 0..1 against its median beat.

    From the analysis's ``beat_rms`` (full band: a kick-less intro or a
    breakdown reads low). Capped at 1; an empty analysis reads full. Pure.
    """
    import numpy as np

    rms = np.asarray(getattr(analysis, "beat_rms", None) or [], dtype=float)
    whole = int(bars)
    if rms.size == 0 or whole <= 0:
        return [1.0] * max(whole, 0)
    median = float(np.median(rms)) or 1.0
    beats_per_bar = 4
    out = []
    for k in range(whole):
        b = int(round((first_bar + k) * beats_per_bar))
        seg = rms[max(0, b):max(0, b) + beats_per_bar]
        out.append(min(1.0, float(seg.mean()) / median) if seg.size else 1.0)
    return out


def fit_to_bars(params: "TransitionParams", bars: float) -> "TransitionParams":
    """The design re-laid over ``bars`` real bars. Round 8 (#11).

    Placement shortened #11's 24-bar design to 8 bars and the envelope
    squeezed it: its bass swap, at design bar 5, landed at bar 1.7, where
    deck B was at 0.31 -- the room lost Rock My Body's bass with nothing in
    its place. Positions in the window scale with it (the swap, deck B's bass
    delay, deck A's hold); gestures at the window's end keep their length,
    capped at it.
    """
    import dataclasses

    old = float(params.length_bars)
    bars = float(bars)
    if old <= 0 or abs(old - bars) < 1e-6:
        return params
    s = bars / old
    cap = lambda v: min(v, bars) if isinstance(v, float) else min(v, int(bars))
    return dataclasses.replace(
        params, length_bars=bars,
        low_swap_bar=None if params.low_swap_bar is None
        else max(0, min(int(bars) - 1, int(round(params.low_swap_bar * s)))),
        low_swap_bars=max(1, min(params.low_swap_bars, int(bars))),
        deck_b_low_delay_bars=int(round(params.deck_b_low_delay_bars * s)),
        deck_a_hold_bars=int(round(params.deck_a_hold_bars * s)),
        echo_bars=cap(params.echo_bars), reverb_bars=cap(params.reverb_bars),
        riser_bars=cap(params.riser_bars), loop_out_bars=cap(params.loop_out_bars),
        backspin_bars=cap(params.backspin_bars), double_drop_bars=cap(params.double_drop_bars))


#: Round 7: deck A's bass gone for at least this many bars running ...
CARRY_GAP_BARS: int = 4


def carry_when_a_thins(params: "TransitionParams", a_bass=None, b_bass=None,
                       voice_exit_bar: float | None = None):
    """Bring deck B up in full where deck A's music thins out early in a blend.

    Returns ``(params, note)``. Round 7 (#11, Rock My Body -> I'm Good:
    "still some dead space in the transition"): Rock My Body drops into a
    16-bar build without bass at bar 6 of 24, while the design kept I'm Good
    low-passed under 1.4-3 kHz on a slow equal-power rise -- holding back a
    track that was the only one with anything to give. When deck A's bass is
    gone for :data:`CARRY_GAP_BARS` bars running, starting by the blend's
    middle, and deck B's music has bass there, deck B arrives early
    (``fast_in``) and its ``lp_in`` low-pass is dropped. Designed blends only,
    and not where deck A is held whole (D9/D23): a build held to the drop is
    the tension, and Wild Ones -> Animals (#2) was approved that way.
    ``config.TRANSITION_B_CARRIES_A_BREAK`` off, or without bass bars: as is.

    ``voice_exit_bar``: where deck A's voice hands over (its vocal-handoff
    stem move). Rock My Body's build is nearly all voice -- its instrumental
    22-37 dB down -- so it fading on its curve over deck B's instrumental was
    still a dead space. Deck A is held whole to that bar instead, an acapella
    over the incoming instrumental, but no later than its bass gap's end, or
    its bass would come back under deck B's.
    """
    import dataclasses

    if (not config.TRANSITION_B_CARRIES_A_BREAK or not a_bass or not b_bass
            or params.double_drop_bars > 0 or params.deck_a_hold_bars > 0):
        return params, None
    n, run = min(len(a_bass), len(b_bass)), CARRY_GAP_BARS
    gap = next((k for k in range(0, min(n - run, int(params.length_bars // 2)) + 1)
                if not any(a_bass[k:k + run]) and all(b_bass[k:k + run])), None)
    if gap is None:
        return params, None
    changed = {}
    if params.curve != "fast_in":
        changed["curve"] = "fast_in"
    if params.filter_sweep == "lp_in":
        changed["filter_sweep"] = "none"
    if voice_exit_bar is not None:
        gap_end = gap
        while gap_end < n and not a_bass[gap_end]:
            gap_end += 1
        hold = int(min(float(voice_exit_bar), float(gap_end)))
        if gap < hold < params.length_bars:
            changed["deck_a_hold_bars"] = hold
    if not changed:
        return params, None
    what = ", ".join(f"{k} {getattr(params, k)} -> {v}" for k, v in changed.items())
    return (dataclasses.replace(params, **changed),
            f"deck B carries from bar {gap}, where deck A's music loses its bass ({what})")


#: Blend presets the floor repair covers (djai-perform P1.1): their whole
#: point is a continuous low end. Short exits and drop styles break the
#: floor on purpose.
FLOOR_PRESETS: frozenset = frozenset({"bass_swap", "filter_sweep"})

#: In the floor repair's choice, one bar with no bass at all costs as much as
#: this many bars of two basslines (djai-perform P1.1): a hole is dead space
#: in the room, a doubled bar is mud. Only options that add no doubled bar
#: are weighed, so today this orders holes alone.
FLOOR_HOLE_COST: float = 2.0


def repair_floor(params: "TransitionParams", total_frames: int, blocksize: int,
                 bpm: float, sample_rate: int = 44100, a_level=None, b_level=None,
                 a_bass=None, b_bass=None, a_voice_until: float | None = None):
    """Bring deck B's low end in where a designed blend would leave no floor.

    ``a_voice_until``: the design bar by which deck A's voice has gone (its
    instrumental stem move). Only then may deck A be kept up for bars only
    it can fill (``TRANSITION_FLOOR_HOLDS_A``): kept up while it still sings,
    its voice rides over deck B's (eval pair 15, 1.8 s). None: not kept up.

    Returns ``(params, note)``; the note is None when nothing changed. The
    envelope-only cut-out is a high-pass taking deck A's bass away before
    deck B's arrives (9% of generated blends, all ``filter_blend``/hp_out,
    measured in scratch/phase7a/floor_sim.py; the operator's transition #6).
    The incoming bass delay is shortened first, then the bass swap is moved
    earlier -- so its ramp finishes by the first bar without a floor -- until
    none is left or the swap is at the blend's start.

    With each deck's music per bar (``a_level``/``b_level``, 7a D9): while
    deck B's music has not arrived (under :data:`ARRIVED_LEVEL`) and deck A
    has more to give, deck A is held whole, and plays its designed exit
    after that. Deck B still waiting at the blend's end -- its drop is the
    arrival -- holds deck A to the end: the hand-over is the drop itself (ear
    check #2, #2: a one-bar exit "cuts off the first track when building
    tension for the drop").

    ``a_bass``/``b_bass`` (per design bar, :meth:`djai.cli.Session._bass_bars`)
    let the floor count a deck only where its music has bass
    (:func:`floor_bars`); None counts faders and EQ alone, as before 7c.
    """
    import dataclasses

    if not config.TRANSITION_FLOOR_READS_BASS:
        a_bass = b_bass = None
    bars = float(params.length_bars)
    before = (params.deck_b_low_delay_bars, params.low_swap_bar)
    curve_before = params.curve

    def repaired(params, a_bass, b_bass):
        for _ in range(10):
            env = build_envelope_from_params(params, total_frames, blocksize, bpm, sample_rate)
            bad = floor_bars(env, bars, a_bass=a_bass, b_bass=b_bass)
            faded = []
            # Bars only deck A can fill: its music has bass there and deck B's
            # has none yet, but deck A's fader is already too low (pair 6 of
            # the eval: There She Goes faded to 0.18 two bars before She Makes
            # Me Go's bass arrived, 6 s with none). Deck B's levers cannot help.
            a_only = ([k for k in bad if int(k) < min(len(a_bass), len(b_bass))
                       and a_bass[int(k)] and not b_bass[int(k)]]
                      if a_bass is not None and b_bass is not None else [])
            if b_bass is not None:
                # Round 6 (#11, "some dead zone between tracks"): only a bar
                # deck B's low end can fill -- its music has bass there, before
                # its low band opens. I'm Good's own break in its last bar is
                # no such bar, and chasing it walked the swap to bar 0, which
                # the guard below then threw away, dead zone and all.
                ramp = int(-(-float(params.low_swap_bars) // 1))
                reach = max(float(params.deck_b_low_delay_bars),
                            float(params.low_swap_bar + ramp) if params.low_swap_bar is not None else 0.0)
                fillable = [k for k in bad if int(k) < len(b_bass) and b_bass[int(k)]]
                bad = [k for k in fillable if k < reach]
                # djai-perform P1.1: past the swap, deck B's low end is open
                # and its music has bass, but its fader is too low to carry
                # the floor -- deck A's music lost its bass early (Wild Ones
                # into Animals: 11 bars with none). Only deck B's fader can
                # fill those bars.
                faded = [k for k in fillable if k >= reach]
            if not bad and not faded:
                if (a_only and config.TRANSITION_FLOOR_HOLDS_A
                        and a_voice_until is not None and a_voice_until <= a_only[0]
                        and params.curve not in ("slow_in", "fast_in", "hold_out")):
                    # Deck A stays up (hold_out), the mirror of the fast_in
                    # lever below; deck B still arrives on time. Kept by the
                    # choice at the end only if it leaves fewer holes.
                    params = dataclasses.replace(params, curve="hold_out")
                    continue
                break
            if not bad:
                # Only with a managed swap: without one both low bands stay
                # open, and a louder deck B under deck A's returning bass is
                # two basslines (to-do 4.9).
                if params.curve == "fast_in" or params.low_swap_bar is None:
                    break
                params = dataclasses.replace(params, curve="fast_in")
                continue
            first = int(bad[0])
            if params.deck_b_low_delay_bars > first:
                params = dataclasses.replace(params, deck_b_low_delay_bars=first)
            elif params.low_swap_bar is not None and params.low_swap_bar > 0:
                # The swap ramps over low_swap_bars, so it has to be finished --
                # not just begun -- by the first bar without a floor.
                ramp = int(-(-float(params.low_swap_bars) // 1))
                params = dataclasses.replace(
                    params, low_swap_bar=max(0, min(int(params.low_swap_bar) - 1, first - ramp))
                )
            elif b_bass is not None and params.curve != "fast_in":
                # The swap is at the start (low_swap_bar 0) and the floor is
                # still missing: deck B's fader has to come up sooner.
                params = dataclasses.replace(params, curve="fast_in")
            else:
                break
        return params

    plain = repaired(params, None, None)
    if a_bass is not None or b_bass is not None:
        # Reading the bass finds holes the faders alone miss, and opens deck
        # B's low end earlier to fill them -- which can put it under deck A's
        # bass where A's comes back. Kept only when it brings no more bars of
        # two basslines than the faders-only repair (to-do 4.9, measured:
        # Rock Your Body -> Down, hp_out, gained a bar of overlap).
        aware = repaired(params, a_bass, b_bass)

        def doubled(p):
            env = build_envelope_from_params(p, total_frames, blocksize, bpm, sample_rate)
            return bass_overlap_bars(env, bars, a_bass, b_bass)

        def holes(p):
            env = build_envelope_from_params(p, total_frames, blocksize, bpm, sample_rate)
            return len(floor_bars(env, bars, a_bass=a_bass, b_bass=b_bass))

        # Nor may it move the swap earlier than the faders-only repair: its only
        # other lever, and the wrong one -- swapped near the blend's start,
        # deck B's fader is still nearly closed, the hole BLOCKERS.md records
        # for Bailando's bar-0 swap ("empty space"). Measured on the ear-check
        # pairs: without this, #1/#10/#11/#12 swapped at bar 0, #6/#8 at 4.
        earlier = (aware.low_swap_bar is not None and plain.low_swap_bar is not None
                   and aware.low_swap_bar < plain.low_swap_bar)
        if earlier:
            # Round 6: earlier only where deck B's fader can carry the floor
            # by then. The blanket rule it replaces also refused #11's swap
            # at bar 5 of 24, where deck B is at 0.32 -- and left 10 bars of
            # neither deck's bass (Rock My Body's build).
            env = build_envelope_from_params(aware, total_frames, blocksize, bpm, sample_rate)
            row = min(env.shape[0] - 1, int(float(aware.low_swap_bar) / max(1e-6, bars) * env.shape[0]))
            earlier = float(env[row, TO_GAIN]) < FLOOR_GAIN
        # djai-perform P1.1: a repair that leaves fewer bars with no bass at
        # all is kept even when it moves the swap earlier -- a hole is what
        # the room hears as dead space. Scored as holes x FLOOR_HOLE_COST + doubled bars; the old rule
        # breaks a tie. A third option: a swap that hands the low end over
        # just before a gap in deck B's own bass (deck A still has some) waits
        # until deck B's bass is back for two bars (Animals into Club Can't
        # Handle Me: swapped at 12, B's bass gone at 15).
        options = [plain if earlier or doubled(aware) > doubled(plain) else aware, aware, plain]
        if aware.low_swap_bar is not None and a_bass is not None and b_bass is not None:
            env = build_envelope_from_params(aware, total_frames, blocksize, bpm, sample_rate)
            swap = int(aware.low_swap_bar)
            late = [k for k in floor_bars(env, bars, a_bass=a_bass, b_bass=b_bass)
                    if k >= swap and k < len(a_bass) and k < len(b_bass)
                    and a_bass[k] and not b_bass[k]]
            if late:
                back = next((k for k in range(late[0] + 1, int(bars) - 1)
                             if k + 1 < len(b_bass) and b_bass[k] and b_bass[k + 1]), None)
                if back is not None:
                    options.append(dataclasses.replace(aware, low_swap_bar=back))

        def cost(p):
            return holes(p) * FLOOR_HOLE_COST + doubled(p)

        # Never more bars of two basslines than the faders-only repair (to-do
        # 4.9); among the rest, the fewest holes. min keeps the first of equals.
        limit = doubled(plain)
        params = min([o for o in options if doubled(o) <= limit] or [plain], key=cost)
    else:
        params = plain
    notes = []
    after = (params.deck_b_low_delay_bars, params.low_swap_bar)
    if after != before:
        notes.append(f"floor kept: incoming bass delay {before[0]} -> {after[0]} bars, "
                     f"bass swap bar {before[1]} -> {after[1]}")
    if params.curve != curve_before:
        who = ("deck A carries longer" if params.curve == "hold_out"
               else "deck B carries sooner")
        notes.append(f"floor kept: {who} (curve {curve_before} -> {params.curve})")
    if b_level is not None and len(b_level) and bars >= 2:
        waiting = next((k for k, v in enumerate(b_level) if v >= ARRIVED_LEVEL), len(b_level))
        hold = min(waiting, int(bars))
        a_side = list(a_level[:hold]) if a_level is not None else [1.0] * hold
        if hold > 0 and sum(a_side) > sum(b_level[:hold]):
            params = dataclasses.replace(params, deck_a_hold_bars=hold)
            notes.append(f"deck A held {hold} bar(s) until deck B's music arrives")
    return params, ("; ".join(notes) or None)


def bass_handover(params: "TransitionParams", a_bass, b_bass):
    """Hand the low end over where the music has it (Phase 7b D24).

    Returns ``(params, note)``; the note is None when nothing changed.
    ``a_bass``/``b_bass`` say, per bar of the blend, whether each deck's music
    carries bass there (:func:`djai.analysis.bass_present`; None: unknown).

    The designed swap sat at a fixed share of the blend whatever either track
    was doing: The Groovy Cat has no bass for the blend's first 8 bars and
    took it over at bar 12, four bars with none (ear check, #5). So the swap
    waits until deck B's bass has arrived (two bars running). With no bass
    from deck B inside the blend, deck A keeps it to the last bar. The swap
    never comes earlier: moved up to where deck A's bass stem had dipped,
    deck B's fader was still near closed and the room lost the bass for 26 s
    (round 2, #10). A design without a managed swap is left alone unless it
    high-passes deck A over an incoming bass that is not there yet. Double
    drops are left alone: their basses are managed apart.
    """
    import dataclasses

    if a_bass is None or b_bass is None or params.double_drop_bars > 0:
        return params, None
    length = int(params.length_bars)
    if length < 2:
        return params, None
    managed = params.low_swap_bar is not None

    def run(xs, k, want: bool) -> bool:
        return k < len(xs) and xs[k] == want and (k + 1 >= len(xs) or xs[k + 1] == want)

    b_from = next((k for k in range(length) if run(b_bass, k, True)), None)
    if not managed and (params.filter_sweep != "hp_out" or b_from == 0):
        return params, None
    swap = int(params.low_swap_bar) if managed else 0
    if b_from is None:
        target = length - 1
    elif swap < b_from:
        target = b_from
    else:
        target = swap
    target = max(0, min(target, length - 1))
    if managed and target == swap:
        return params, None
    params = dataclasses.replace(
        params, low_swap_bar=target,
        deck_b_low_delay_bars=min(int(params.deck_b_low_delay_bars), target))
    why = "deck B has no bass in the blend" if b_from is None else "deck B's bass arrives"
    return params, f"bass swap bar {swap if managed else 'none'} -> {target} ({why})"


#: The bass changes hands on a line of this many bars inside the blend. The
#: blend starts on deck A's 8-bar line and deck B enters on its own
#: (:func:`djai.phrase.phrase_entry_frame`), so a 4-bar line is a phrase or
#: half-phrase of both. Sources: "swap on a phrase boundary, at the start of a
#: new 8, 16 or 32-bar section, timed to the downbeat"; "bass re-entry is
#: almost always an increment of 8 bars"; the hard EQ swap trades bands "at the
#: start of a 4-bar section" (docs/dj_research.md 4, A1). Four, not eight:
#: rounding a bar-15 swap in a 24-bar blend up to 24 would end the blend with
#: two basslines.
SWAP_LINE_BARS: int = 4


def phrase_swap(params: "TransitionParams") -> tuple["TransitionParams", str | None]:
    """Move a managed bass swap onto the next :data:`SWAP_LINE_BARS` line.

    Returns ``(params, note)``; the note is None when nothing moved. Only ever
    later, never earlier (the swap moved earlier once and the room lost its
    bass for 26 s; see :func:`bass_handover`), and only inside blends of at
    least 8 bars: the 4-bar gestures (echo, brake, spin) place their swap on
    purpose, and double drops manage their basses apart. A line past the end
    falls back to the swap as designed.
    """
    import dataclasses

    swap = params.low_swap_bar
    length = int(params.length_bars)
    if swap is None or length < 8 or params.double_drop_bars > 0:
        return params, None
    line = math.ceil(int(swap) / SWAP_LINE_BARS) * SWAP_LINE_BARS
    if config.TRANSITION_SWAP_NEAR_LINE and line - int(swap) > 2:
        # Round 3 (#8 on the new stems, "some quiet space in between
        # tracks"): 9 rounded up to 12 left three bars where deck A was
        # fading and deck B's bass was still held out. A swap one bar past a
        # line stays where the music put it. Any rule that moved 9 to 10 would
        # also have to send a design's own 10 on to 12, and this runs twice
        # (on arming and again when the envelope is built), so it would not
        # give the same bar on the second run.
        line = int(swap)
    if line == swap or line > length - 1:
        return params, None
    return (dataclasses.replace(params, low_swap_bar=line),
            f"bass swap bar {swap} -> {line} (on a {SWAP_LINE_BARS}-bar line)")


#: Experiment (to-do 6.2, TRANSITION_MID_DIP): how far the outgoing deck's mid
#: band is taken down at the middle of a long blend -- 0.3 is about -3 dB --
#: and the shortest blend, in bars, that gets it.
MID_DIP_DEPTH: float = 0.3
MID_DIP_MIN_BARS: float = 16.0


def _mid_dip(env, bars: float) -> None:
    """Dip deck A's mids through the middle of a long blend, gently. In place.

    Off by default (``config.TRANSITION_MID_DIP``). Two full mid-ranges over
    each other for a long blend is the clash `spectral_clash` measures; the
    gentlest fix a DJ makes is a small cut on the outgoing mid, deepest where
    both decks are up (docs/dj_research.md: "a small mid reduction"). A
    half-sine over the blend: nothing at either end, MID_DIP_DEPTH at the
    middle. Control thread, at build time.
    """
    import numpy as np

    if not config.TRANSITION_MID_DIP or bars < MID_DIP_MIN_BARS or env.shape[0] < 3:
        return
    t = np.linspace(0.0, 1.0, env.shape[0], dtype=np.float32)
    env[:, FROM_MID] *= 1.0 - MID_DIP_DEPTH * np.sin(np.pi * t)


def build_envelope_from_params(
    params: TransitionParams,
    total_frames: int,
    blocksize: int,
    bpm: float = 0.0,
    sample_rate: int = 44100,
):
    """Precompute a transition from validated parameters. Control thread only.

    Same contract as :func:`build_envelope`: a float32 array of one row per
    audio block, which the engine indexes and assigns. Nothing about the
    callback changes because the parameter space exists.

    Every designed or generated envelope passes here, so this is where the
    bass swap is put on a phrase line (:func:`phrase_swap`) whichever path
    -- generator, model, preview revision, render -- set it.
    """
    import numpy as np

    params, _ = phrase_swap(params)

    blocksize = max(1, int(blocksize))
    total_frames = max(1, int(total_frames))
    rows = max(2, total_frames // blocksize + 2)

    env = np.zeros((rows, N_COLS), dtype=np.float32)
    env[:, (FROM_LOW, FROM_MID, FROM_HIGH, TO_MID, TO_HIGH)] = 1.0
    env[:, RATE_A] = 1.0        # normal speed unless a style says otherwise

    last = rows - 1
    for i in range(rows):
        t = _clamp01((i * blocksize) / total_frames)
        if i == last:
            t = 1.0
        _row_from_params(params, t, env[i])
    hold = min(max(0.0, float(params.deck_a_hold_bars)), float(params.length_bars))
    if hold > 0 and params.length_bars > 0:
        # Deck A's side of the envelope on a delayed clock: as at t=0 for the
        # hold, then its whole designed exit over what is left (7a D9).
        h = hold / float(params.length_bars)
        row = np.zeros(N_COLS, dtype=np.float32)
        for i in range(last):
            t = _clamp01((i * blocksize) / total_frames)
            row[:] = 0.0
            row[[FROM_LOW, FROM_MID, FROM_HIGH, TO_MID, TO_HIGH]] = 1.0
            row[RATE_A] = 1.0
            _row_from_params(params, 0.0 if t <= h or h >= 1.0 else (t - h) / (1.0 - h), row)
            env[i, _DECK_A_COLS] = row[_DECK_A_COLS]
    _mid_dip(env, float(params.length_bars))

    # However it ends, it ends handed over.
    env[last, FROM_GAIN] = 0.0
    env[last, ECHO_SEND] = 0.0
    env[last, TO_GAIN] = 1.0
    env[last, TO_LOW] = 1.0
    env[last, TO_MID] = 1.0
    env[last, TO_HIGH] = 1.0
    # Whatever a style did to deck A, it hands back a deck with no loop and
    # playing forwards. The next track to land on it inherits neither.
    env[last, LOOP_BEATS] = 0.0
    env[last, RATE_A] = 1.0
    # And with both filters open. The reverb's send and the riser close; the
    # reverb's tail rings on by itself.
    env[last, FROM_FILTER] = 0.0
    env[last, TO_FILTER] = 0.0
    env[last, REVERB_SEND] = 0.0
    env[last, RISER_GAIN] = 0.0
    _resolve_loops(env, blocksize, bpm, sample_rate)
    return env


def build_envelope(
    style: str,
    total_frames: int,
    blocksize: int,
    bpm: float = 0.0,
    sample_rate: int = 44100,
    loop_delay_beats: int = 0,
    loop_word_beats: float = 0.0,
):
    """Precompute the whole transition, one row per audio block.

    **Control thread only.** Returns a C-contiguous float32 array of shape
    ``(rows, N_COLS)``; the engine indexes it and assigns, and does nothing
    else. An extra final row is appended holding the settled end state, so an
    overrun of a block or two reads a sane value instead of clamping onto a
    mid-curve one. ``loop_delay_beats``: a loop engages that many beats into
    the window, so it starts on that beat (round 4: on the beat a word starts).
    ``loop_word_beats``: the roll loops only that slice -- one word -- and its
    later loops halve it (round 5).
    """
    import numpy as np  # local: transition.py stays importable without numpy

    if style not in _ROW_BUILDERS:
        raise ValueError(f"unknown transition style {style!r}")
    blocksize = max(1, int(blocksize))
    total_frames = max(1, int(total_frames))
    rows = max(2, total_frames // blocksize + 2)

    env = np.zeros((rows, N_COLS), dtype=np.float32)
    # Bands default to unity; a style only writes the ones it moves.
    env[:, (FROM_LOW, FROM_MID, FROM_HIGH, TO_MID, TO_HIGH)] = 1.0
    env[:, RATE_A] = 1.0        # normal speed unless a style says otherwise
    build = _ROW_BUILDERS[style]

    last = rows - 1
    for i in range(rows):
        t = _clamp01((i * blocksize) / total_frames)
        if i == last:
            t = 1.0
        build(t, env[i])
    if bpm > 0:
        _mid_dip(env, total_frames / (4.0 * 60.0 / bpm * sample_rate))

    # The same send headroom a designed transition gets (see _row_from_params):
    # deck A plus its sends at unity or below. Applied here too because the
    # presets keep their own row builders. Measured before: `echo_out` forced
    # for 20 minutes reached 1.154 into the limiter with its send at full while
    # the dry signal was still at 0.73 -- a breach older than Phase 3, found
    # only when the effect styles were soaked one at a time.
    headroom = np.maximum(0.0, 1.0 - env[:, FROM_GAIN])
    np.minimum(env[:, ECHO_SEND], headroom, out=env[:, ECHO_SEND])
    np.minimum(env[:, REVERB_SEND], headroom, out=env[:, REVERB_SEND])

    if style in CUT_STYLES and config.TRANSITION_CUT_INTO_DROP and rows >= 3:
        # A direct cut (round 3): deck A out and deck B in, full range, one
        # row before the end -- the deck's one-block gain ramp declicks it --
        # so the last row's loop release and rate reset happen with deck A
        # already silent. Released on the same row, the loop let a block of
        # deck A's straight-through audio out ("a little bit of words
        # afterwards"). Only the faders move: both low bands stay open (deck
        # B is silent until here), because an EQ band stepped in one block
        # clicks where a fader does not (the action fuzz heard it).
        cut = last - 1
        env[cut:, FROM_GAIN] = 0.0
        env[cut:, TO_GAIN] = 1.0
        if style == "backspin" and bpm > 0:
            # Round 4 (operator: "a little bit of silence between the end of
            # the backspin and the second track -- it should already be
            # running"): the spin's last beat is 15 dB down, so deck B comes in
            # at full a beat before the end -- its last beat before the drop --
            # with the spin's tail fading over it. Round 5 (operator, both
            # pairs: "play the second track a second earlier"): BACKSPIN_LEAD_S
            # more, so deck B is up under nearly all of the spin.
            lead_rows = int(round((60.0 / bpm + BACKSPIN_LEAD_S) * sample_rate / blocksize))
            env[max(1, cut - lead_rows):cut, TO_GAIN] = 1.0

    # However a style ends, it ends handed over: B at unity and full range, A
    # silent. Anything else strands the mix on the last row.
    env[last, FROM_GAIN] = 0.0
    env[last, ECHO_SEND] = 0.0
    env[last, TO_GAIN] = 1.0
    env[last, TO_LOW] = 1.0
    env[last, TO_MID] = 1.0
    env[last, TO_HIGH] = 1.0
    # Whatever a style did to deck A, it hands back a deck with no loop and
    # playing forwards. The next track to land on it inherits neither.
    env[last, LOOP_BEATS] = 0.0
    env[last, RATE_A] = 1.0
    # And with both filters open. The reverb's send and the riser close; the
    # reverb's tail rings on by itself.
    env[last, FROM_FILTER] = 0.0
    env[last, TO_FILTER] = 0.0
    env[last, REVERB_SEND] = 0.0
    env[last, RISER_GAIN] = 0.0
    if loop_word_beats > 0:
        # Round 5 (operator: "enter the loop and not play anything after it
        # ... loop a specific word"): the roll's bar-long first loops carried
        # the three beats sung after the word. Its loops are the word's slice,
        # the first two stages whole, then a half and a quarter of it.
        lengths = env[:, LOOP_BEATS]
        env[:, LOOP_BEATS] = np.where(lengths > 0, loop_word_beats * np.minimum(1.0, lengths / 2.0), 0.0)
    if loop_delay_beats > 0 and bpm > 0:
        # Row i is read for the block that starts (i - 1) blocks in, so the
        # first row engaged is the one whose block starts on or after the beat.
        engage = math.ceil(loop_delay_beats * 60.0 / bpm * sample_rate / blocksize) + 1
        env[:min(engage, last), LOOP_BEATS] = 0.0
    _resolve_loops(env, blocksize, bpm, sample_rate)
    return env


def echo_delay_frames(bpm: float, sample_rate: int, beats: float = ECHO_DELAY_BEATS) -> int:
    """Beat-synced delay time, derived from deck A's BPM."""
    if bpm <= 0:
        bpm = 128.0
    return int(round(beats * 60.0 / bpm * sample_rate))


def echo_settings(style: str) -> tuple[float, float, float]:
    """``(delay in beats, feedback)`` for a style's echo. Control thread.

    `echo_out` repeats on the beat with a longer tail; every other echo keeps
    the dotted eighth and the shorter feedback it was measured with.
    """
    if style == "echo_out" and config.TRANSITION_ECHO_OUT_TAIL:
        return ECHO_OUT_DELAY_BEATS, ECHO_OUT_FEEDBACK, ECHO_OUT_RETURN
    return ECHO_DELAY_BEATS, ECHO_FEEDBACK, ECHO_RETURN


def echo_ring_repeats(feedback: float) -> int:
    """Repeats until a tail at ``feedback`` is :data:`ECHO_RING_OUT_DB` down."""
    return int(math.ceil((ECHO_RING_OUT_DB / 20.0) / math.log10(feedback))) + 1


# --- choosing a style ---------------------------------------------------------

#: Below this grid confidence on either track, a blend cannot be trusted to
#: stay in phase for its whole length, so the switch is made instant instead.
#:
#: No longer the preflight floor. Preflight asks whether a track is analysable
#: at all and fails the whole run; this asks whether one blend can hold phase.
#: They became different questions when v5 changed what the number measures.
MIN_GRID_CONFIDENCE: float = config.TRANSITION_MIN_GRID_CONFIDENCE

#: Tempo gap beyond which a blend is not attempted. Matches the stretch limit:
#: past this the incoming deck cannot be matched without audible artefacts.
MAX_BPM_DELTA: float = 0.08

#: "BPM close" for the filter-sweep rule.
CLOSE_BPM_DELTA: float = 0.03

#: How much of a rise counts as rising energy.
ENERGY_RISE: float = 1.05

#: On the 1-10 energy scale (djai.energy): within this is a long blend, and
#: at least ENERGY_SWING either way is a build/drop or an echo-out.
ENERGY_BLEND: float = 1.0
ENERGY_SWING: float = 2.0

#: How far into deck A's track counts as its outro, in bars before mix-out.
OUTRO_BARS: float = 32.0


class TransitionChoice(NamedTuple):
    """A style, how the incoming deck enters, and the rule that decided it."""

    style: str
    entry: str
    hot_cue_index: int | None
    rule: str


def camelot_compatible(x: str | None, y: str | None) -> bool:
    """Harmonic compatibility on the Camelot wheel.

    Compatible means the same key, its relative major/minor, or one step
    around the wheel in the same mode. Anything else clashes.
    """
    if not x or not y:
        return False
    import re

    mx = re.fullmatch(r"(\d{1,2})([AB])", x.strip().upper())
    my = re.fullmatch(r"(\d{1,2})([AB])", y.strip().upper())
    if not mx or not my:
        return False
    nx, lx = int(mx.group(1)), mx.group(2)
    ny, ly = int(my.group(1)), my.group(2)
    step = min((nx - ny) % 12, (ny - nx) % 12)
    if step == 0:
        return True           # same key, or its relative major/minor
    return step == 1 and lx == ly


def _energy_falling(analysis, position_s: float) -> bool:
    """Is deck A's per-beat energy lower than it was a phrase ago?"""
    beats = analysis.beats_np
    rms = analysis.beat_rms
    if beats.size == 0 or len(rms) < 32:
        return False
    import numpy as np

    i = int(np.searchsorted(beats, position_s))
    i = max(32, min(i, len(rms)))
    recent = rms[i - 16:i]
    earlier = rms[i - 32:i - 16]
    if not recent or not earlier:
        return False
    mean_recent = sum(recent) / len(recent)
    mean_earlier = sum(earlier) / len(earlier)
    return mean_earlier > 1e-9 and mean_recent < mean_earlier * 0.95


def _in_outro(analysis, position_s: float) -> bool:
    bar_s = 4 * 60.0 / analysis.bpm if analysis.bpm > 0 else 2.0
    return position_s >= analysis.mix_out - OUTRO_BARS * bar_s


#: A cue_jump_in entry must leave at least this many bars of track after it,
#: measured to mix-out. Learned from a soak: entering on a drop three quarters
#: of the way through a track meant the deck ran out almost as soon as it
#: became live, and the recovery path's gap was audible as dead air. A drop cue
#: is for skipping an intro, not for starting near the end.
MIN_ENTRY_RUNWAY_BARS: float = 48.0

#: And it has to be far enough in to be skipping anything at all.
MIN_ENTRY_SKIP_BARS: float = 8.0


def drop_cue(track) -> dict | None:
    """The hot cue marking this track's drop, if it has one.

    Drop-aligned transitions need one on BOTH tracks -- there is nothing to
    line up otherwise -- so this is what the supervisor asks before letting a
    `double_drop` or a `drop_swap` run.
    """
    for cue in getattr(track, "hot_cues", None) or []:
        if cue.get("label") == "drop":
            return cue
    return None


def entry_has_runway(track_b, seconds: float) -> bool:
    """Is there enough of the incoming track left after this entry point?

    One rule, used by both routes into a deck. The rule-based chooser asks it
    when it picks a drop cue, and the supervisor asks it of any cue a model
    names -- because a deck that enters near its own mix-out runs out shortly
    after the blend hands over, and the recovery that follows is audible as
    dead air. That happened twice: once through each route.
    """
    bar_s = 4 * 60.0 / track_b.bpm if track_b.bpm > 0 else 2.0
    return seconds <= track_b.mix_out - MIN_ENTRY_RUNWAY_BARS * bar_s


def _drop_cue(track_b) -> int | None:
    """A hot cue that starts deck B at a drop rather than at its intro.

    Returns the earliest qualifying cue, so the entry skips the intro without
    eating the track.
    """
    bar_s = 4 * 60.0 / track_b.bpm if track_b.bpm > 0 else 2.0
    earliest = MIN_ENTRY_SKIP_BARS * bar_s
    best = None
    for cue in getattr(track_b, "hot_cues", None) or []:
        if cue.get("label") != "drop":
            continue
        seconds = float(cue["sample_position"]) / 44100.0
        if seconds < earliest or not entry_has_runway(track_b, seconds):
            continue
        if best is None or seconds < best[1]:
            best = (int(cue["index"]), seconds)
    return best[0] if best else None


def choose_transition(deck_a, track_b, context=None) -> TransitionChoice:
    """Pick a transition style. Pure, rule-based, and never the LLM's job.

    The model may ask for a style by name (``context["style"]``); it may not
    compute one, and it never sees timing or curves. With no request, or with
    ``"auto"``, the rules below decide in order and the first match wins.
    """
    context = context or {}
    requested = context.get("style") or "auto"
    entry, cue_index, entry_rule = "mix_in", None, ""

    track_a = deck_a.track.analysis if deck_a.track is not None else None

    # Entry method is chosen independently of the curve, because it is a
    # question about deck B alone: is there a better place to start it than
    # its mix-in?
    drop = _drop_cue(track_b)
    if drop is not None:
        entry, cue_index = "cue_jump_in", drop
        entry_rule = f" + cue_jump_in (deck B hot cue {drop} lands a drop)"

    if requested in STYLES:
        return TransitionChoice(
            requested, entry, cue_index,
            f"style requested explicitly: {requested}{entry_rule}",
        )

    if track_a is None:
        return TransitionChoice("cut", entry, cue_index,
                                f"no track on deck A{entry_rule}")

    conf_a = float(track_a.grid_confidence)
    conf_b = float(track_b.grid_confidence)
    # A grid a person corrected is trusted, whatever the measured confidence
    # (``regrid`` has no audio to measure one): Levels, fixed by hand at 0.0,
    # was cut out of every blend (Phase 7b step 7). As ``quarantined`` does.
    weak_a = conf_a < MIN_GRID_CONFIDENCE and not getattr(track_a, "grid_manually_corrected", False)
    weak_b = conf_b < MIN_GRID_CONFIDENCE and not getattr(track_b, "grid_manually_corrected", False)
    if weak_a or weak_b:
        return TransitionChoice(
            "cut", entry, cue_index,
            f"grid confidence below {MIN_GRID_CONFIDENCE:.2f} "
            f"(A {conf_a:.2f}, B {conf_b:.2f}){entry_rule}",
        )

    bpm_a = float(track_a.bpm) * float(getattr(deck_a, "rate", 1.0) or 1.0)
    delta = abs(float(track_b.bpm) - bpm_a) / bpm_a if bpm_a > 0 else 1.0
    # The planner may already have a way to meet this tempo -- riding the
    # playing deck toward it, or counting the incoming track half or double --
    # in which case it says what is actually left to bridge. Without this a
    # half-time pair reads as 50% apart and a ride that has not finished yet
    # reads as the gap it was planned to close. See djai.selector.tempo_path.
    planned = context.get("bpm_delta")
    if isinstance(planned, (int, float)):
        delta = abs(float(planned))
    if delta > MAX_BPM_DELTA:
        return TransitionChoice(
            "cut", entry, cue_index,
            f"BPM delta {delta:.1%} above {MAX_BPM_DELTA:.0%}{entry_rule}",
        )

    # The 1-10 energy of both tracks (djai.energy), when the session has it:
    # a step this size is a long blend, a big rise a build or a drop, a big
    # fall an echo-out -- or a blend, if deck A has already broken down to
    # deck B's level where it mixes out (``energy_a_tail``, its phrase curve).
    ea, eb = context.get("energy_a"), context.get("energy_b")
    if ea is not None and eb is not None:
        rise = float(eb) - float(ea)
        tail = context.get("energy_a_tail")
        if rise >= ENERGY_SWING:
            style = "drop_swap" if entry == "cue_jump_in" else "filter_sweep"
            return TransitionChoice(
                style, entry, cue_index,
                f"energy up {rise:+.1f} ({ea:g} -> {eb:g}): "
                f"{'swap on the drop' if style == 'drop_swap' else 'filter build'}{entry_rule}",
            )
        if rise <= -ENERGY_SWING:
            if tail is not None and abs(float(tail) - float(eb)) <= ENERGY_BLEND:
                return TransitionChoice(
                    "bass_swap", entry, cue_index,
                    f"energy down {rise:+.1f} but deck A's breakdown ({tail:g}) is at "
                    f"deck B's level{entry_rule}",
                )
            return TransitionChoice(
                "echo_out", entry, cue_index,
                f"energy down {rise:+.1f} ({ea:g} -> {eb:g}): echo out{entry_rule}",
            )
        if abs(rise) <= ENERGY_BLEND and camelot_compatible(track_a.camelot, track_b.camelot):
            return TransitionChoice(
                "bass_swap", entry, cue_index,
                f"energy level ({ea:g} -> {eb:g}) and keys compatible: long blend{entry_rule}",
            )

    position_s = float(getattr(deck_a, "position", 0.0)) / 44100.0
    if _in_outro(track_a, position_s) and _energy_falling(track_a, position_s):
        return TransitionChoice(
            "echo_out", entry, cue_index,
            f"deck A in its outro with falling energy{entry_rule}",
        )

    compatible = camelot_compatible(track_a.camelot, track_b.camelot)
    if track_b.energy > track_a.energy * ENERGY_RISE and compatible:
        return TransitionChoice(
            "bass_swap", entry, cue_index,
            f"energy rising and keys compatible "
            f"({track_a.camelot} -> {track_b.camelot}){entry_rule}",
        )

    if not compatible and delta <= CLOSE_BPM_DELTA:
        return TransitionChoice(
            "filter_sweep", entry, cue_index,
            f"keys clash ({track_a.camelot} vs {track_b.camelot}) but BPM is "
            f"within {CLOSE_BPM_DELTA:.0%}{entry_rule}",
        )

    return TransitionChoice(
        "bass_swap", entry, cue_index, f"default{entry_rule}"
    )


# =============================================================================
# Contextual generation (SPEC §4)
# =============================================================================
#
# The presets above are thirteen points in the parameter space. A set built
# only from them repeats itself within the hour. `generate_transition` builds
# a transition for the PAIR in front of it: which family suits the context
# (key clash, tempo residual, energy direction, mix-point quality, outro), then
# the family's fields set from that context and varied inside the schema's
# ranges by a seeded RNG. Same inputs and same seed, same transition.
#
# It is a heuristic. The weights below were set by hand against the rules
# `choose_transition` already encodes; no model was trained. The critic
# (djai.critic) still gets the last word in the pre-roll, and the supervisor
# vets every candidate before one is returned.

#: The two modes. Invisible: long, effect-free blends the room should not
#: notice. Showy: short, effect-led gestures it should.
MODES: tuple[str, ...] = ("invisible", "showy")

#: Families, each a region of the parameter space, and the mode it belongs to.
FAMILIES: dict[str, str] = {
    "blend": "invisible",
    "long_blend": "invisible",
    "filter_blend": "invisible",
    "lp_blend": "invisible",
    "echo_out": "showy",
    "filter_echo": "showy",
    "loop_roll": "showy",
    "riser": "showy",
    "reverb_out": "showy",
    "beat_repeat": "showy",
    "backspin": "showy",
    "brake": "showy",
    "double_drop": "showy",
    # djai-perform 4.3: deck A's voice alone over deck B's instrumental, only
    # where the vocals stem shows clean line boundaries (PairContext).
    "acapella": "showy",
}

#: Generated shapes that layer two decks' vocal material on purpose.
VOCAL_LAYER_STYLES: frozenset = frozenset({"gen_acapella"})

#: Families the autopilot never designs (operator, 2026-09-29: "loop isn't
#: good"). The named preset ``loop_roll_out`` stays for the operator to ask for.
#: Round 2 (operator, 2026-10-26): "beat repeat doesn't really make any sense
#: here", on both reference pairs; it stays for the operator to ask for.
AUTOPILOT_EXCLUDED: frozenset[str] = frozenset({"loop_roll", "beat_repeat"})

#: A shape may not come back within this many transitions. At ~3.5 minutes a
#: track, that is about a quarter of an hour of set.
DIVERSITY_WINDOW: int = 4
#: Softer penalty for the same FAMILY in that window: a different curve or
#: length is a different shape, but it is still the same idea.
FAMILY_REPEAT_PENALTY: float = 0.6
#: Candidates drawn per call. Enough that every family appears several times.
GENERATE_CANDIDATES: int = 24


@dataclass(frozen=True)
class PairContext:
    """What generation knows about the pair. All numbers, no audio."""

    #: The rule-based style for this pair, from `choose_transition`.
    base_style: str = "bass_swap"
    #: Tempo left to bridge after the deck has stretched, as a fraction.
    bpm_residual: float = 0.0
    #: Incoming energy over outgoing energy, minus one.
    energy_delta: float = 0.0
    keys_compatible: bool = True
    #: Best mix-out quality of A times best mix-in quality of B, 0..1, or None.
    mix_quality: float | None = None
    #: Deck A in its outro with falling energy.
    outro_falling: bool = False
    #: Both tracks carry a drop cue, so a drop-aligned family can run.
    drops: bool = False
    #: Phase 7b reason inputs. Neither deck sings over a nominal blend: deck
    #: A's last bars before its blend end, deck B's first after its entry.
    vocal_gap: bool = False
    #: Deck B's hook (a lyric or hook cue) arrives within that blend.
    hook_entry: bool = False
    #: Deck B is key-shifted out of a clash (7a step 8).
    key_shifted: bool = False
    #: Both decks' drop cues are drops the room hears (7a D19/D21), not just
    #: markers: an energy lift. ``drops`` alone only lets a double drop run.
    real_drops: bool = False
    #: djai-perform 4.3: how clean the vocal hand-over points are, 0..1 --
    #: deck A's line ending and deck B's next line starting in the vocals
    #: stem near the blend's 3/4 point (cli.Session._vocal_confidence).
    vocal_confidence: float = 0.0
    #: The longest blend this set's tempo zone wants (:func:`zone_max_bars`),
    #: or None. Blend families are built inside it rather than filtered out.
    max_bars: float | None = None


class Generated(NamedTuple):
    params: TransitionParams
    shape: str
    score: float
    rule: str
    #: Why this transition (:func:`transition_reason`); "<reason> (relaxed)"
    #: when the supervisor refused every family the reason allows.
    reason: str = ""
    #: The best few families weighed, best first, as ``(name, score, why)``:
    #: the chosen one and its runners-up, for the decision log.
    candidates: tuple = ()


#: Phase 7b (operator-approved table, Q7): why a transition is the shape it
#: is. Precedence order -- the first reason that applies wins -- and the
#: families each allows. A clash is a safety rule; energy direction is what
#: the room feels; hook, gap and shift are about how the overlap sounds.
#: Every blend already ends on a phrase line (D13), so "phrase" is the default.
REASONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("key_clash", ("filter_blend", "filter_echo", "echo_out", "reverb_out", "brake")),
    ("energy_lift", ("double_drop", "riser", "beat_repeat", "backspin", "blend")),
    ("energy_drop", ("echo_out", "reverb_out", "filter_echo", "brake", "lp_blend")),
    # A plain blend into the hook "just happens, no build up" (ear check #4,
    # #10): the incoming filter opening, a riser or a stutter builds to it.
    ("lyric_hook", ("lp_blend", "riser", "beat_repeat")),
    ("vocal_gap", ("long_blend", "blend", "lp_blend", "acapella")),
    ("key_shift", ("blend", "long_blend", "filter_blend")),
    ("phrase", ("blend", "filter_blend", "lp_blend", "echo_out", "acapella")),
)


#: How far the incoming track's energy must sit from the outgoing one's for
#: the energy reasons. Not :data:`ENERGY_RISE` (5%), which still steers shape
#: scoring and the rule-based style: at 5%, 72% of transitions got an energy
#: reason, and every invisible energy drop was an lp_blend -- 39% of the set
#: (Phase 7b, operator decision 3: "require a bigger energy change").
REASON_ENERGY_CHANGE: float = 0.15


def transition_reason(ctx: PairContext) -> tuple[str, tuple[str, ...]]:
    """The pair's reason and the families it allows. Pure, deterministic.

    Deck A in its outro with falling energy is an energy drop only when the
    incoming track also sits at least half the threshold lower: live, deck A
    is near its outro whenever a blend arms, so on its own it made almost
    every transition an energy drop.
    """
    rising = ctx.energy_delta > REASON_ENERGY_CHANGE
    falling = ctx.energy_delta < -REASON_ENERGY_CHANGE or (
        ctx.outro_falling and ctx.energy_delta < -REASON_ENERGY_CHANGE / 2)
    applies = {
        "key_clash": not ctx.keys_compatible and not ctx.key_shifted,
        "energy_lift": rising or ctx.real_drops,
        "energy_drop": falling,
        "lyric_hook": ctx.hook_entry,
        "vocal_gap": ctx.vocal_gap,
        "key_shift": ctx.key_shifted,
        "phrase": True,
    }
    return next((name, families) for name, families in REASONS if applies[name])


def shape_signature(p: TransitionParams) -> str:
    """What makes two transitions sound like the same move.

    Family, fader curve, length bucket and which effects are on. Intensity and
    exact bar positions are deliberately not in it: a 0.62 and a 0.66 filter
    sweep are the same move to a listener.
    """
    family = p.name[4:] if p.name.startswith("gen_") else p.name
    length = "short" if p.length_bars <= 8 else ("mid" if p.length_bars <= 16 else "long")
    fx = [
        name for name, on in (
            ("echo", p.echo_bars > 0), ("reverb", p.reverb_bars > 0),
            ("riser", p.riser_bars > 0), ("loop", p.loop_out_bars > 0),
            ("repeat", p.beat_repeat_division > 0), ("spin", p.backspin_bars > 0),
            ("brake", p.brake_beats > 0), ("dd", p.double_drop_bars > 0),
            (p.filter_sweep, p.filter_sweep != "none"),
            ("roll", p.deck_a_high_rolloff),
        ) if on
    ]
    return f"{family}/{p.curve}/{length}/{'+'.join(fx) or 'dry'}"


def _family_fit(family: str, ctx: PairContext) -> tuple[float, str]:
    """How well a family suits this pair, and why. Hand-set weights."""
    q = 0.6 if ctx.mix_quality is None else ctx.mix_quality
    rising = ctx.energy_delta > ENERGY_RISE - 1.0
    falling = ctx.energy_delta < -(ENERGY_RISE - 1.0) or ctx.outro_falling
    fit, why = 1.0, []
    if family in ("blend", "long_blend", "lp_blend"):
        if not ctx.keys_compatible:
            fit -= 1.0
            why.append("keys clash under a long overlap")
        if ctx.bpm_residual > CLOSE_BPM_DELTA:
            fit -= 0.8
            why.append("tempo residual over a long overlap")
        fit += 0.6 * (q - 0.5)
        why.append(f"mix-point quality {q:.2f}")
        if family == "long_blend" and q < 0.6:
            fit -= 0.5
    if family in ("filter_blend", "filter_echo") and not ctx.keys_compatible:
        fit += 0.6
        why.append("filter hides the key clash")
    if family in ("echo_out", "reverb_out", "filter_echo", "brake") and falling:
        fit += 0.7
        why.append("energy falling or outro")
    if family in ("riser", "loop_roll", "beat_repeat", "backspin") and rising:
        fit += 0.7
        why.append("energy rising")
    if family in ("echo_out", "reverb_out", "brake", "backspin", "beat_repeat") and q < 0.4:
        fit += 0.4
        why.append("weak mix point, short gesture")
    if family == "acapella":
        if ctx.vocal_confidence < VOCAL_CONFIDENCE_MIN:
            return -9.0, "vocal line boundaries not clear enough"
        fit += 0.4
        why.append(f"clean vocal lines ({ctx.vocal_confidence:.2f})")
    if family == "double_drop":
        if not ctx.drops:
            return -9.0, "no drop cues to line up"
        fit += 0.5 if rising else -0.3
    base = {"bass_swap": "blend", "filter_sweep": "filter_blend",
            "echo_out": "echo_out"}.get(ctx.base_style)
    if base == family:
        fit += 0.3
        why.append(f"rule-based choice is {ctx.base_style}")
    return fit, ", ".join(why) or "neutral"


#: An acapella is offered only at this vocal confidence or more, 0..1.
VOCAL_CONFIDENCE_MIN: float = 0.7


def _build_family(family: str, ctx: PairContext, rng) -> TransitionParams:
    """One point in the family's region, set from context and varied by rng."""
    q = 0.6 if ctx.mix_quality is None else ctx.mix_quality
    if family == "acapella":
        # A plain 16-bar blend under the stem moves that make it an acapella:
        # deck B carries the low end from the middle, deck A's voice rides
        # over it (cli.Session._acapella_moves).
        return TransitionParams(length_bars=16, curve="equal_power", low_swap_bar=8,
                                low_swap_bars=1, intensity=0.6, name="gen_acapella")

    def jitter(x: float, d: float) -> float:
        return round(_clamp01(x + rng.uniform(-d, d)), 3)

    name = f"gen_{family}"
    if family in ("blend", "long_blend", "lp_blend", "filter_blend"):
        if family == "long_blend":
            length = 32.0
        else:
            # A good mix point earns a longer overlap.
            length = rng.choice((16.0, 24.0) if q >= 0.5 else (8.0, 16.0))
        if ctx.max_bars:
            # A slow set's zone: the blend is as long as the zone allows, on
            # a 4-bar line, and never under the 8 bars a blend needs to land.
            cap = max(8.0, math.floor(float(ctx.max_bars) / 4.0) * 4.0)
            length = min(length, cap)
        curve = rng.choice(
            ("equal_power", "slow_in") if family == "lp_blend"
            else ("equal_power", "s_curve", "linear")
        )
        swap = int(length * rng.choice((0.5, 0.5, 0.625, 0.75)))
        return TransitionParams(
            length_bars=length, curve=curve,
            low_swap_bar=min(swap, int(length) - 1),
            low_swap_bars=rng.choice((1, 1, 2)),
            deck_a_high_rolloff=family != "filter_blend" and rng.random() < 0.4,
            filter_sweep={"filter_blend": "hp_out", "lp_blend": "lp_in"}.get(family, "none"),
            filter_resonance=jitter(0.15, 0.1),
            intensity=jitter(0.5, 0.15),
            name=name,
        )
    # djai-perform: a short exit with a setup -- SHOWY_SETUP_BARS of riser
    # building into the gesture, then the drop -- not a 4-bar snippet
    # (operator scorecard: "feels more like a drop snippet than a full
    # hand-over", "minimal content, incomplete").
    setup = int(config.SHOWY_SETUP_BARS)
    if family == "echo_out":
        return TransitionParams(
            length_bars=4.0 + setup, curve="fast_in", low_swap_bar=2 + setup,
            echo_bars=rng.choice((2, 4)), riser_bars=setup,
            intensity=jitter(0.8, 0.1), name=name,
        )
    if family == "filter_echo":
        return TransitionParams(
            length_bars=rng.choice((8.0, 12.0)), curve="s_curve",
            filter_sweep="hp_out", filter_resonance=jitter(0.4, 0.15),
            echo_bars=2, intensity=jitter(0.85, 0.1), name=name,
        )
    if family == "loop_roll":
        return TransitionParams(
            length_bars=8.0, curve="fast_in", loop_out_bars=rng.choice((2.0, 4.0)),
            loop_halving=True, intensity=jitter(0.9, 0.08), name=name,
        )
    if family == "riser":
        bars = rng.choice((4, 6, 8))
        return TransitionParams(
            length_bars=float(bars), curve="slow_in", low_swap_bar=bars - 1,
            riser_bars=bars, deck_a_high_rolloff=rng.random() < 0.5,
            intensity=jitter(0.85, 0.1), name=name,
        )
    if family == "reverb_out":
        return TransitionParams(
            length_bars=rng.choice((4.0, 8.0)), curve="fast_in", low_swap_bar=2,
            echo_bars=rng.choice((0, 2)), reverb_bars=2,
            intensity=jitter(0.8, 0.1), name=name,
        )
    if family == "beat_repeat":
        return TransitionParams(
            length_bars=4.0, curve="fast_in",
            beat_repeat_division=rng.choice((8, 16)),
            intensity=jitter(0.9, 0.08), name=name,
        )
    if family == "backspin":
        return TransitionParams(
            length_bars=4.0 + setup, curve="fast_in", backspin_bars=rng.choice((0.5, 1.0)),
            riser_bars=setup, intensity=jitter(0.9, 0.08), name=name,
        )
    if family == "brake":
        return TransitionParams(
            length_bars=4.0 + setup, curve="fast_in", low_swap_bar=3 + setup,
            brake_beats=rng.choice((1, 2)), riser_bars=setup, intensity=0.9, name=name,
        )
    # double_drop
    return TransitionParams(
        length_bars=16.0, curve="equal_power", low_swap_bar=0,
        double_drop_bars=rng.choice((8.0, 12.0)), align_mode="drop",
        intensity=jitter(0.8, 0.1), name=name,
    )


#: How far a learned family weight moves a family's fit: half its log2, so the
#: weight range 0.25..4 (feedback.WEIGHT_RANGE) is -1..+1 of fit -- about what
#: one of the hand-set reasons in `_family_fit` is worth.
FAMILY_LEARN_SCALE: float = 0.5


def generate_transition(
    ctx: PairContext,
    mode: str,
    seed: int,
    recent: list[str] | tuple[str, ...] = (),
    accept=None,
    family_weights: dict[str, float] | None = None,
) -> Generated | None:
    """Build the transition for this pair. Pure and deterministic in ``seed``.

    ``recent`` is the shape signatures of the last transitions, oldest first.
    A shape inside the last :data:`DIVERSITY_WINDOW` is never returned while
    any other candidate is acceptable. ``accept(params) -> (ok, reason)`` is
    the supervisor's vetting; a candidate it refuses is not returned.
    Returns None only when every candidate is refused.

    Phase 7b: candidates come only from the families the pair's reason
    allows (:data:`REASONS`), within the mode where any are; the reason rides
    back on the result.

    ``family_weights`` (:func:`djai.feedback.family_weights`, already bounded)
    tilts each family's fit by what the operator kept and rejected.
    """
    import random

    window = list(recent)[-DIVERSITY_WINDOW:]
    recent_families = {s.split("/", 1)[0] for s in window}
    reason, allowed = transition_reason(ctx)

    def pick(families: list[str]) -> Generated | None:
        rng = random.Random(seed)
        scored: list[tuple[float, int, TransitionParams, str]] = []
        for i in range(GENERATE_CANDIDATES):
            family = families[i % len(families)]
            fit, why = _family_fit(family, ctx)
            if fit <= -9.0:
                continue
            learned = (family_weights or {}).get(family)
            if learned and learned > 0:
                fit += FAMILY_LEARN_SCALE * math.log2(learned)
                why += f"; operator verdicts x{learned:.2f}"
            params = _build_family(family, ctx, rng)
            shape = shape_signature(params)
            score = fit + rng.uniform(0.0, 0.2)   # seeded tie-break, not taste
            if shape in window:
                # Never inside the window if avoidable; if every allowed shape
                # is, the reason wins and the least recent of them plays.
                age = len(window) - 1 - max(k for k, s in enumerate(window) if s == shape)
                score -= 100.0 + (DIVERSITY_WINDOW - age)
                why += "; shape used recently"
            elif window and FAMILIES.get(family) == "showy" and window[-1].split("/", 1)[0] == family:
                # djai-perform Phase 5: the same showy move twice running is a
                # gimmick; never while anything else is acceptable.
                score -= 50.0
                why += "; same showy move as the last"
            elif family in recent_families:
                score -= FAMILY_REPEAT_PENALTY
                why += "; family used recently"
            scored.append((score, i, params, why))
        scored.sort(key=lambda s: (-s[0], s[1]))
        weighed, seen = [], set()
        for score, _i, params, why in scored:
            if params.name not in seen and len(weighed) < 5:
                seen.add(params.name)
                weighed.append((params.name, round(score, 3), why))
        for score, _i, params, why in scored:
            if accept is not None and not accept(params)[0]:
                continue
            return Generated(params, shape_signature(params), round(score, 3),
                             f"{mode}: {params.name} ({why})", candidates=tuple(weighed))
        return None

    usable = [f for f in allowed if f in FAMILIES and f not in AUTOPILOT_EXCLUDED]
    in_mode = [f for f in usable if mode not in MODES or FAMILIES[f] == mode]
    chosen = pick(in_mode or usable)
    if (chosen is None and in_mode and in_mode != usable
            and all(_family_fit(f, ctx)[0] <= -9.0 for f in in_mode)):
        # The mode's families all refused themselves (an acapella without
        # clean vocal lines): the reason's other families before relaxing.
        chosen = pick(usable)
    if (chosen is not None and window and FAMILIES.get(chosen.params.name[4:]) == "showy"
            and window[-1].split("/", 1)[0] == chosen.params.name[4:]):
        # The mode offered only the move just played: the reason's other
        # families, rather than the same showy move twice running.
        other = pick([f for f in usable if f != chosen.params.name[4:]])
        if other is not None:
            chosen = other
    if chosen is not None:
        return chosen._replace(reason=reason)
    # The supervisor refused every family the reason allows: today's whole
    # family set rather than no transition, and the log says so.
    every = [f for f, m in FAMILIES.items()
             if (mode not in MODES or m == mode) and f not in AUTOPILOT_EXCLUDED]
    chosen = pick(every)
    return None if chosen is None else chosen._replace(reason=f"{reason} (relaxed)")
