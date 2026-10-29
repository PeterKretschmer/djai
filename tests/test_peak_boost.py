"""The planner asks for one Camelot energy boost at each arc peak (to-do 5.1)."""

from __future__ import annotations

from djai import planner, selector
from tests.test_integration import make_analysis

# Everything at 124 BPM in 8A, plus +2 (10A) and +7 (3A) lifts in tempo, and a
# +2 lift that would need a tempo ride.
PERSONA = planner.Persona("peaky", ((0.0, 0.3), (0.5, 0.9), (1.0, 0.3)))


def _crate(tmp_path, ride_only=False):
    crate = []
    for i in range(24):
        crate.append(make_analysis(f"n{i:02d}", 124.0, "8A", 0.3 + 0.02 * i, tmp_path / f"n{i}.wav"))
    lifts = [("ride", 131.0, "10A")] if ride_only else [
        ("up2", 124.0, "10A"), ("up7", 124.0, "3A"), ("ride", 131.0, "10A")]
    for tid, bpm, cam in lifts:
        crate.append(make_analysis(tid, bpm, cam, 0.8, tmp_path / f"{tid}.wav"))
    return crate


def test_arc_peaks_are_the_local_highs():
    assert planner.arc_peaks(PERSONA) == [0.5]
    assert planner.arc_peaks(planner.PERSONAS["default"]) == [0.5, 0.85]
    assert planner.arc_peaks(planner.PERSONAS["warmup"]) == []


def test_one_in_tempo_boost_at_the_peak(tmp_path):
    crate = _crate(tmp_path)
    plan = planner.plan_set(crate, crate[0], [], [], PERSONA, minutes=60.0)
    boosts = [s for s in plan.slots if s.boost]
    assert len(boosts) == 1, [s.as_dict() for s in plan.slots]
    slot = boosts[0]
    assert slot.track.track_id in ("up2", "up7")
    assert slot.start_min >= 30.0 - planner.PEAK_LEAD_MINUTES
    before = plan.slots[plan.slots.index(slot) - 1].track if plan.slots.index(slot) else crate[0]
    assert selector.energy_boost(before.camelot, slot.track.camelot)
    assert slot.ride_pct == 0.0


def test_no_boost_when_the_only_lift_needs_a_tempo_ride(tmp_path):
    crate = _crate(tmp_path, ride_only=True)
    plan = planner.plan_set(crate, crate[0], [], [], PERSONA, minutes=60.0)
    assert not any(s.boost for s in plan.slots)
    assert all(not (s.track.track_id == "ride" and s.boost) for s in plan.slots)


def test_a_peak_already_behind_the_set_asks_for_nothing(tmp_path):
    crate = _crate(tmp_path)
    plan = planner.plan_set(crate, crate[0], [], [], PERSONA, minutes=60.0, elapsed_min=40.0)
    assert not any(s.boost for s in plan.slots)
