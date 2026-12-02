"""The set as a story: segments, aggression, taste, tension (djai-perform Phase 5).

Everything here is deterministic arithmetic on the analysis and the clock;
the model only ever nudges the inputs (a persona, an energy request).

* **Segments.** A set runs warmup -> rise -> peak -> cooldown over
  ``NARRATIVE_SEGMENTS`` (minutes each). Selection is scored against the
  segment and how far into it the set is (:func:`segment_target`), not only
  against the track before.
* **Aggression.** One number per persona, 0..1, replacing the separate risk
  and showiness knobs (:class:`djai.planner.Persona`). The segment and the
  operator's energy requests nudge it, within ``AGGRESSION_SPAN`` of the
  persona's own (:func:`aggression`).
* **Taste.** Per persona: transition-family preferences and selection
  biases (:data:`TASTE`).
* **Tension.** Before a hand-over the planner may hold (extend a section,
  Phase 3), cut early, or let a breakdown breathe (:func:`tension_move`);
  each comes with its reason for the log.
"""

from __future__ import annotations

from dataclasses import dataclass

from djai import config
from djai.sections import role

SEGMENTS: tuple[str, ...] = ("warmup", "rise", "peak", "cooldown")
#: The selector's name for each segment (selector.SET_PHASES).
SELECTOR_PHASE = {"warmup": "warmup", "rise": "build", "peak": "peak", "cooldown": "cooldown"}

#: Intensity each segment aims at, from its start to its end (0..1).
SEGMENT_RAMP: dict[str, tuple[float, float]] = {
    "warmup": (0.25, 0.45),
    "rise": (0.45, 0.75),
    "peak": (0.75, 0.9),
    "cooldown": (0.7, 0.45),
}

#: How each segment nudges aggression.
SEGMENT_NUDGE: dict[str, float] = {"warmup": -0.2, "rise": 0.0, "peak": 0.25, "cooldown": -0.15}


def timeline() -> list[tuple[str, float]]:
    """``[(segment, minutes)]`` from ``NARRATIVE_SEGMENTS`` ("warmup:15,...")."""
    out = []
    for part in str(config.NARRATIVE_SEGMENTS).split(","):
        name, _, minutes = part.strip().partition(":")
        if name in SEGMENTS:
            out.append((name, max(0.1, float(minutes or 0))))
    return out or [("warmup", 15.0), ("rise", 15.0), ("peak", 20.0), ("cooldown", 10.0)]


def segment_at(minutes: float) -> tuple[str, float]:
    """``(segment, progress 0..1)`` at ``minutes`` into the set; past the end,
    the last segment at 1.0."""
    t = max(0.0, float(minutes))
    for name, length in timeline():
        if t < length:
            return name, t / length
        t -= length
    return timeline()[-1][0], 1.0


def segment_target(segment: str, progress: float) -> float:
    lo, hi = SEGMENT_RAMP.get(segment, (0.5, 0.5))
    p = min(1.0, max(0.0, float(progress)))
    return lo + (hi - lo) * p


def aggression(base: float, segment: str | None, nudge: float = 0.0) -> float:
    """Effective aggression: the persona's, nudged by the segment and the
    operator, never more than ``AGGRESSION_SPAN`` from the persona's own."""
    span = config.AGGRESSION_SPAN
    raw = float(base) + SEGMENT_NUDGE.get(segment or "", 0.0) + float(nudge)
    return round(min(1.0, max(0.0, min(base + span, max(base - span, raw)))), 3)


def landing_floor(aggr: float) -> float:
    """The landing confidence a showy move needs (Phase 4's gate), lowered
    for a bolder DJ: SHOWY_MIN_CONFIDENCE at aggression 0.5 or less, less
    by up to SHOWY_AGGRESSION_SLACK at 1.0."""
    return config.SHOWY_MIN_CONFIDENCE - config.SHOWY_AGGRESSION_SLACK * max(0.0, (aggr - 0.5) / 0.5)


def mode_for(aggr: float) -> str | None:
    """showy at 0.6 or more, invisible at 0.25 or less, else None (context decides)."""
    if aggr >= 0.6:
        return "showy"
    if aggr <= 0.25:
        return "invisible"
    return None


@dataclass(frozen=True)
class Taste:
    #: Multipliers on generated families' learned weights (>1 favours).
    families: dict
    #: Added to a candidate's selector score: per unit intensity, per unit
    #: vocal share.
    intensity_bias: float = 0.0
    vocal_bias: float = 0.0


#: Hand-set, from the operator's description of the reference DJs (SPEC):
#: Guetta -- drop to drop at peak energy; Hype -- live edits, loops,
#: acapella over instrumental.
TASTE: dict[str, Taste] = {
    "default": Taste({}),
    "guetta": Taste({"double_drop": 1.6, "riser": 1.4, "backspin": 1.2, "long_blend": 0.7},
                    intensity_bias=0.3),
    "hype": Taste({"acapella": 1.8, "echo_out": 1.3, "brake": 1.2, "loop_roll": 1.3,
                   "long_blend": 0.6}, vocal_bias=0.3),
    "warmup": Taste({"long_blend": 1.5, "blend": 1.2, "backspin": 0.5, "brake": 0.5},
                    intensity_bias=-0.2),
}


def taste(persona: str) -> Taste:
    return TASTE.get(persona, TASTE["default"])


def family_weights(persona: str, learned: dict | None) -> dict:
    """The persona's family taste times what feedback learned."""
    out = dict(learned or {})
    for fam, mult in taste(persona).families.items():
        out[fam] = float(out.get(fam, 1.0)) * float(mult)
    return out


# --- tension -----------------------------------------------------------------

@dataclass(frozen=True)
class Move:
    kind: str           # "hold", "breathe", "early_cut"
    reason: str
    phrases: int = 0    # hold / breathe: phrases to extend
    section: dict | None = None


def tension_move(segment: str, aggr: float, a, bar_now: float, b, used: set) -> Move | None:
    """A deliberate tension move before the next hand-over, or None.

    * **hold** (rise, aggression 0.4+): deck A is in a breakdown or build
      whose next section is a drop: one more phrase of it, so the drop is
      waited for.
    * **breathe** (warmup or cooldown): deck A is in a breakdown: two more
      phrases, the room gets air.
    * **early_cut** (peak, aggression 0.6+): deck A is in its last drop
      (8+ bars before its end, so it is decided before the hand-over is
      armed), an outro or a breakdown next, ending 8+ bars before mix-out,
      and deck B has a confident drop: hand over as the drop ends instead of
      riding A's tail to mix-out.

    ``used`` holds the kinds already used on this track; each fires once.
    """
    from djai import structure

    secs = list(getattr(a, "sections", None) or [])
    cur = next((s for s in secs if float(s["start_bar"]) <= bar_now < float(s["end_bar"])), None)
    nxt = next((s for s in secs if float(s["start_bar"]) >= (float(cur["end_bar"]) if cur else 1e9)),
               None)
    if cur is None:
        return None
    left = float(cur["end_bar"]) - bar_now
    if left < 2.0:
        return None
    # Energy roles (djai.sections.role): a chorus sung over no beat is a
    # breakdown here, and a verse with the full beat a drop.
    if (segment == "rise" and aggr >= 0.4 and "hold" not in used
            and role(cur) in ("breakdown", "build") and nxt is not None and role(nxt) == "drop"):
        return Move("hold", f"tease: one more phrase of the {cur['label']} before the drop "
                            f"(rise, aggression {aggr:.2f})", 1, cur)
    if (segment in ("warmup", "cooldown") and "breathe" not in used
            and role(cur) == "breakdown"):
        return Move("breathe", f"let the breakdown breathe: two more phrases ({segment})", 2, cur)
    if segment == "peak" and aggr >= 0.6 and "early_cut" not in used:
        # Deck A's last drop is ending into an outro or a breakdown: no drop
        # ahead, nothing big left to ride.
        ahead = [s for s in secs if float(s["start_bar"]) >= float(cur["end_bar"])]
        end = float(cur["end_bar"])
        if (role(cur) == "drop" and end - bar_now >= 8.0
                and end <= float(getattr(a, "mix_out_bar", 0.0) or 0.0) - 8.0
                and ahead and role(ahead[0]) in ("outro", "breakdown")
                and not any(role(s) == "drop" for s in ahead)):
            # Deck B's drop is checked once it is cued (Session._tension_tick).
            sure = (max((d.confidence for d in structure.drops(b)), default=0.0)
                    if b is not None else None)
            if sure is None or sure >= config.SHOWY_MIN_CONFIDENCE:
                return Move("early_cut", f"release: deck A's last drop ends at bar {end:g} into its "
                                         f"{ahead[0]['label']}; hand over to deck B there, not at "
                                         f"mix-out (peak)", section=cur)
    return None
