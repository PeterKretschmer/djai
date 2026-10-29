"""Round 2: fixes from the operator's listening (docs/round2-progress.md)."""

from __future__ import annotations

import types

import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE

BPM = 120.0
BAR = 4 * 60.0 / BPM * SAMPLE_RATE


# --- R1: deck B's drop lands on the hand-over ------------------------------------


@pytest.fixture
def track_b(monkeypatch):
    drops = [16 * BAR, 60 * BAR]
    monkeypatch.setattr(cli.Session, "_drop_frames", staticmethod(lambda t: drops))
    monkeypatch.setattr(cli.Session, "_is_real_drop", staticmethod(lambda t, f: True))
    return types.SimpleNamespace(bpm=BPM, first_downbeat=0.0)


def test_an_entry_on_a_drop_moves_back_by_whole_phrases(track_b):
    # A 16-bar intro in a 24-bar blend: 16 bars back, the drop on bar 16.
    assert cli.Session._drop_at_handover(track_b, 16 * BAR, 24) == pytest.approx(0, abs=1)
    # A 16-bar blend into the second drop: the drop exactly at the hand-over.
    assert cli.Session._drop_at_handover(track_b, 60 * BAR, 16) == pytest.approx(44 * BAR, abs=1)
    # Within a bar of the drop still counts.
    assert cli.Session._drop_at_handover(track_b, 59.5 * BAR, 16) == pytest.approx(44 * BAR, abs=1)


def test_no_move_off_a_drop_with_no_room_or_with_the_flag_off(track_b, monkeypatch):
    assert cli.Session._drop_at_handover(track_b, 30 * BAR, 16) is None, "not on a drop"
    track_b.first_downbeat = 10 * BAR / SAMPLE_RATE           # only 6 bars before bar 16
    assert cli.Session._drop_at_handover(track_b, 16 * BAR, 16) is None
    track_b.first_downbeat = 0.0
    monkeypatch.setattr(config, "TRANSITION_DROP_AT_HANDOVER", False)
    assert cli.Session._drop_at_handover(track_b, 16 * BAR, 16) is None


# --- R8: the autopilot never stutters ----------------------------------------------


def test_the_generator_never_designs_a_beat_repeat():
    from djai import transition as tr
    assert "beat_repeat" in tr.AUTOPILOT_EXCLUDED
    ctx = tr.PairContext(energy_delta=0.5, real_drops=False, drops=False)   # an energy lift
    for seed in range(40):
        g = tr.generate_transition(ctx, "showy", seed)
        assert g is not None and g.params.beat_repeat_division == 0, g.params.name
    # The operator can still ask for it by name.
    assert tr.preset_params("beat_repeat_in").beat_repeat_division > 0
