"""djai-perform Phase 2: drops and phrase lines with a confidence each."""

from __future__ import annotations

from djai import structure
from tests.test_integration import make_analysis


def _track(drop_bar=32, bass_return=True, sections=True):
    t = make_analysis("t", 128.0, "8A", 0.5, "t.wav")
    beats_per_bar = 4
    rms = [0.2] * len(t.beats)
    for i in range(drop_bar * beats_per_bar, min(len(rms), (drop_bar + 16) * beats_per_bar)):
        rms[i] = 1.0
    t.beat_rms = rms
    n_bars = len(t.downbeats)
    t.bass_bars = {"bar0": 0, "db": [(-30.0 if k < drop_bar else 0.0) if bass_return else 0.0
                                     for k in range(n_bars)]}
    t.sections = ([{"label": "intro", "start_bar": 0, "end_bar": drop_bar},
                   {"label": "drop", "start_bar": drop_bar, "end_bar": drop_bar + 16}]
                  if sections else [])
    return t


def test_a_drop_with_every_kind_of_evidence_is_found_and_confident():
    got = structure.drops(_track())
    assert [round(d.bar) for d in got] == [32]
    assert got[0].confidence > 0.8
    assert 0.0 <= got[0].confidence <= 1.0


def test_a_drop_the_section_labeller_missed_is_found_from_the_bass():
    got = structure.drops(_track(sections=False))
    assert [round(d.bar) for d in got] == [32]


def test_a_loudness_jump_alone_off_the_grid_is_less_sure():
    on = structure.drop_confidence(_track(drop_bar=32), structure.drops(_track(drop_bar=32))[0].frame)
    flat = _track(drop_bar=29, bass_return=False, sections=False)
    t = flat
    from djai import phrase

    off = structure.drop_confidence(t, phrase.frame_at_bar(t, 29))
    assert off < on


def test_the_phrase_grid_follows_the_section_starts():
    t = _track()
    t.sections = [{"label": s, "start_bar": b, "end_bar": b + 8}
                  for s, b in (("intro", 0), ("build", 4), ("drop", 12), ("break", 20), ("drop", 28))]
    t.bass_bars = {"bar0": 0, "db": [0.0] * len(t.downbeats)}
    offset, conf = structure.phrase_grid(t)
    assert offset == 4
    assert conf > 0.7
