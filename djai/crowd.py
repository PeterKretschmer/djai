"""The operator's word on the dance floor, and what it does to the next pick.

THREADING CONTEXT: control threads only. Pure lookups.

djai can measure what it plays (:mod:`djai.room`) but not who is dancing to
it. Until a sensor can, the person in the booth says it with one tap: the
floor is **full**, **thinning** or **empty**. A reading is fresh for
``CROWD_FRESH_MINUTES`` and then expires, because a floor changes and an old
word about it is worse than none.

What each reading does, through levers that already exist:

* **full** -- keep doing what is working: stay in the genre block (its weight
  doubles), no energy push.
* **thinning** -- reach for what the room knows: familiar songs count double,
  and the next pick leans one step up in energy.
* **empty** -- change something: familiar songs count triple, the genre block
  stops holding the set, the next pick leans harder up, transitions get bolder
  by one step, and the cued track is re-chosen if no blend is armed yet.

Readings are given by the operator, so they are labelled as theirs in the log;
nothing here guesses one.
"""

from __future__ import annotations

from dataclasses import dataclass

READINGS: tuple[str, ...] = ("full", "thinning", "empty")

#: What people say, to the reading it means.
ALIASES: dict[str, str] = {
    "full": "full", "packed": "full", "good": "full", "busy": "full", "rammed": "full",
    "thinning": "thinning", "thin": "thinning", "thinning out": "thinning",
    "dying": "thinning", "quiet": "thinning", "losing": "thinning", "losing them": "thinning",
    "empty": "empty", "dead": "empty", "nobody": "empty", "gone": "empty",
    "clear": "", "off": "", "none": "", "reset": "",
}


@dataclass(frozen=True)
class Effect:
    #: Multiplier on familiarity's weight (djai.gig.W_FAMILIAR).
    familiar: float = 1.0
    #: Multiplier on staying in the genre block (djai.gig.W_BLOCK).
    block: float = 1.0
    #: Energy direction the autopilot's next pick leans by, -1..+1.
    energy: float = 0.0
    #: Aggression steps to nudge, once, when the reading is given.
    bolder: int = 0
    #: Re-choose a cued track that no blend has been armed for yet.
    recue: bool = False


EFFECTS: dict[str, Effect] = {
    "": Effect(),
    "full": Effect(block=2.0),
    "thinning": Effect(familiar=2.0, energy=0.3),
    "empty": Effect(familiar=3.0, block=0.0, energy=0.5, bolder=1, recue=True),
}


def parse(text: str) -> str | None:
    """A reading from what the operator typed, "" for clear, None if not one."""
    words = (text or "").strip().lower().removeprefix("floor").strip()
    words = words.removeprefix("is").strip()
    return ALIASES.get(words)


def effect(reading: str) -> Effect:
    return EFFECTS.get(reading or "", Effect())
