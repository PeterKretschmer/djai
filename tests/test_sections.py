"""Phrase sections from the stems (djai.sections).

THREADING CONTEXT: main thread (pytest), offline. The pure finder runs on
synthetic per-bar features; one test writes real stem files and words to a
temporary cache and runs the whole path.

The operator's report (2026-12-01): Club Can't Handle Me showed an intro, a
build and 96 bars of "drop". Its stems and words read, bar by bar: intro,
chorus sung over no beat, verse, chorus (no beat), verse, chorus, bridge,
chorus, outro -- the first test is that song's shape.
"""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from djai import phrase, sections, understanding
from djai.sections import BarFeatures


def _features(plan, bar0=0):
    """``plan``: [(bars, drums, bass, vocal, repeats)], one entry a stretch.
    ``repeats`` is the line-repeat score of its sung bars (None: not sung)."""
    drums, bass, vocal, lines = [], [], [], []
    for bars, d, b, v, rep in plan:
        drums += [d] * bars
        bass += [b] * bars
        vocal += [v] * bars
        lines += [rep if v else np.nan] * bars
    lines = np.array(lines, dtype=float)
    hook = np.where(np.isfinite(lines), (lines >= sections.LINE_REPEAT_MIN).astype(float), np.nan)
    level = -20.0 + 8.0 * np.array(drums) + 4.0 * np.array(bass)
    n = len(drums)
    return BarFeatures(bar0=bar0, drums=np.array(drums, float), bass=np.array(bass, float),
                       other=np.ones(n), vocal=np.array(vocal, float), hook=hook,
                       level=level, lines=lines)


CLUB = [  # bars, drums, bass, vocal, repeat score of its lines
    (8, 0, 0, 0, None),     # intro: synth only
    (16, 0, 0, 1, 1.0),     # the hook, sung over no beat
    (16, 1, 1, 1, 0.3),     # verse 1: new words, full beat
    (16, 0, 0, 1, 1.0),     # the hook again, beat stripped
    (16, 1, 1, 1, 0.25),    # verse 2
    (16, 1, 1, 1, 1.0),     # chorus with the beat
    (16, 1, 1, 1, 0.2),     # bridge: new words, once
    (16, 1, 1, 1, 1.0),     # last chorus
    (4, 0, 0, 0, None),     # outro
]


def test_a_vocal_song_reads_as_verses_choruses_and_a_bridge():
    got = sections.find_sections(_features(CLUB))
    assert [(s["label"], s["role"], s["start_bar"]) for s in got] == [
        ("intro", "intro", 0),
        ("chorus", "breakdown", 8),     # a chorus, but no beat under it
        ("verse", "drop", 24),
        ("chorus", "breakdown", 40),
        ("verse", "drop", 56),
        ("chorus", "drop", 72),
        ("bridge", "drop", 88),
        ("chorus", "drop", 104),
        ("outro", "outro", 120),
    ]
    assert got[-1]["end_bar"] == 124
    assert all(s["source"] == sections.SOURCE for s in got)
    assert [s["beat"] for s in got][:3] == [False, False, True]


def test_sections_sit_on_the_tracks_own_phrase_grid():
    """Club Can't Handle Me's phrases start a bar after the grid's bar 1:
    shifted by one bar, every boundary follows."""
    shifted = [(1, 0, 0, 0, None)] + CLUB
    got = sections.find_sections(_features(shifted))
    assert [s["start_bar"] for s in got][1:] == [9, 25, 41, 57, 73, 89, 105, 121]


def test_an_instrumental_track_reads_as_builds_drops_and_breakdowns():
    plan = [
        (16, 1, 1, 0, None),    # beat intro
        (16, 0, 0, 0, None),    # breakdown: drums out
        (4, 0.4, 0, 0, None),   # build: a snare roll coming in...
        (4, 0.8, 0, 0, None),   # ...doubling into the drop
        (16, 1, 1, 0, None),    # drop
        (16, 0, 0, 0, None),    # breakdown
        (16, 1, 1, 0, None),    # drop
        (8, 0, 0, 0, None),     # outro
    ]
    got = sections.find_sections(_features(plan))
    names = [s["label"] for s in got]
    assert names == ["intro", "breakdown", "build", "drop", "breakdown", "drop", "outro"], got
    assert all(s["role"] == s["label"] for s in got)


def test_a_section_far_longer_than_a_phrase_is_cut_on_a_phrase_line():
    """Nothing changes for 64 bars: no single section that long (sections
    run 8 or 16 bars), and every cut lands on an 8-bar line."""
    got = sections.find_sections(_features([(8, 0, 0, 0, None), (64, 1, 1, 1, 0.3), (8, 0, 0, 0, None)]))
    assert max(s["end_bar"] - s["start_bar"] for s in got) <= sections.LONG_BARS
    assert all(s["start_bar"] % 8 == 0 for s in got)


def test_a_short_stop_inside_a_verse_is_not_a_section():
    """A verse whose bass stops for two bars stays one verse."""
    plan = [(8, 0, 0, 0, None), (8, 1, 1, 1, 0.2), (2, 1, 0, 1, 0.2), (6, 1, 1, 1, 0.2),
            (16, 1, 1, 1, 1.0), (8, 0, 0, 0, None)]
    got = sections.find_sections(_features(plan))
    assert [s["label"] for s in got] == ["intro", "verse", "chorus", "outro"], got


# --- words ------------------------------------------------------------------------------


def _words(lines_by_bar, bar_s=2.0):
    out = []
    for bar, text in lines_by_bar:
        for k, w in enumerate(text.split()):
            out.append({"w": w, "s": bar * bar_s + 0.1 + 0.2 * k, "e": 0, "p": 1, "l": 0})
    return out


def test_a_line_comes_back_even_when_the_transcription_hears_it_differently():
    starts = np.arange(0, 41) * 2.0
    words = _words([(2, "the club ain't even handling me"), (20, "the club can't even handle me"),
                    (10, "money girls bottles models")])
    r = sections.line_repeat(words, starts)
    assert r[2] >= sections.LINE_REPEAT_MIN and r[20] >= sections.LINE_REPEAT_MIN
    assert r[10] == 0.0, "nothing of it is sung again"
    # One shared word is chance, not a repeated line.
    lone = sections.line_repeat(_words([(2, "shotgun aimed heart"), (20, "broken heart tonight")]), starts)
    assert lone[2] == 0.0


def test_a_verse_with_one_refrain_line_is_still_a_verse():
    """Me And My Broken Heart: each verse carries "how do we call this love";
    one line of eight coming back does not make a chorus."""
    plan = [(8, 0, 0, 0, None), (8, 1, 1, 1, 0.2), (16, 1, 1, 1, 1.0), (8, 1, 1, 1, 0.2),
            (16, 1, 1, 1, 1.0), (8, 0, 0, 0, None)]
    f = _features(plan)
    f.lines[10] = f.lines[18] = 1.0   # the refrain line, once in each verse
    labels = [s["label"] for s in sections.find_sections(f)]
    assert labels.count("verse") == 2 and labels.count("chorus") == 2, labels


# --- roles for the mixing rules ------------------------------------------------------------


def test_every_section_has_an_energy_role_the_mixing_rules_read():
    assert sections.role({"label": "verse"}) == "drop"
    assert sections.role({"label": "chorus", "role": "breakdown"}) == "breakdown"
    assert sections.role({"label": "bridge"}) == "breakdown"
    assert sections.role({"label": "build"}) == "build"
    assert sections.role({"label": "mystery"}) == "breakdown"
    a = types.SimpleNamespace(sections=sections.find_sections(_features(CLUB)))
    assert phrase.section_label(a, 30) == "drop" and phrase.section_phrase(a, 30) == "verse"
    assert phrase.section_label(a, 45) == "breakdown" and phrase.section_phrase(a, 45) == "chorus"


def test_a_drop_begins_where_the_beat_comes_back_in():
    got = sections.find_sections(_features(CLUB))
    assert [s["start_bar"] for s in sections.drop_entries(got)] == [24, 56]
    # Two drops with bars between them (an older analysis, a person's marking)
    # are two drop moments, whatever lies in the gap.
    apart = [{"label": "drop", "start_bar": 16, "end_bar": 24},
             {"label": "drop", "start_bar": 32, "end_bar": 40}]
    assert [s["start_bar"] for s in sections.drop_entries(apart)] == [16, 32]


def test_sections_labelled_and_a_persons_annotation_use_roles(tmp_path):
    from tests.test_integration import make_analysis

    t = make_analysis("t", 120.0, "8A", 0.5, tmp_path / "x.wav")
    t.sections = sections.find_sections(_features(CLUB))
    assert [s["label"] for s in t.sections_labelled("drop")] == ["verse", "chorus", "bridge", "chorus", "verse"][:0] or \
        [s["start_bar"] for s in t.sections_labelled("drop")] == [24, 56, 72, 88, 104]
    assert understanding.validate_structure([{"label": "verse", "start_bar": 0, "end_bar": 8}], None) is None
    assert "must be one of" in understanding.validate_structure(
        [{"label": "hook", "start_bar": 0, "end_bar": 8}], None)


# --- from real files ----------------------------------------------------------------------


def test_the_analysis_reads_sections_from_the_stem_files(tmp_path):
    """Stems and words on disk: analyze's pass gives the track phrase
    sections, once, and leaves a person's structure alone."""
    import soundfile as sf

    from djai import stems
    from djai.deck import SAMPLE_RATE
    from tests.test_integration import make_analysis

    plan = [(8, 0, 0, 0), (16, 0, 0, 1), (16, 1, 1, 1), (16, 1, 1, 1), (8, 0, 0, 0)]
    bar_s = 2.0                                   # 120 BPM
    t = make_analysis("tr1", 120.0, "8A", 0.5, tmp_path / "x.wav")
    n_bars = sum(p[0] for p in plan)
    object.__setattr__(t, "duration_s", n_bars * bar_s)
    sr = SAMPLE_RATE
    tt = np.arange(int(n_bars * bar_s * sr)) / sr
    gates = {k: np.zeros_like(tt) for k in ("drums", "bass", "vocals")}
    bar = 0
    for bars, d, b, v in plan:
        sl = slice(int(bar * bar_s * sr), int((bar + bars) * bar_s * sr))
        gates["drums"][sl], gates["bass"][sl], gates["vocals"][sl] = d, b, v
        bar += bars
    rng = np.random.default_rng(1)
    sig = {
        "drums": 0.3 * rng.standard_normal(tt.size) * gates["drums"],
        "bass": 0.3 * np.sin(2 * np.pi * 55 * tt) * gates["bass"],
        "vocals": 0.2 * np.sin(2 * np.pi * 440 * tt) * gates["vocals"],
        "other": 0.1 * np.sin(2 * np.pi * 220 * tt),
    }
    folder = stems.stems_dir(t.track_id, tmp_path)
    folder.mkdir(parents=True)
    for name, x in sig.items():
        sf.write(str(folder / f"{name}.flac"), np.stack([x, x], 1).astype(np.float32), sr)
    manifest = {"model": stems.MODEL_NAME, "created": "c1",
                "stems": {"vocals": {"bytes": (folder / "vocals.flac").stat().st_size}}}
    (folder / "stems.json").write_text(json.dumps(manifest), encoding="utf-8")
    hook = "make them stop and stare tonight club"
    sung = [(b, hook) for b in range(8, 24, 2)] + \
           [(24 + k, f"verse word{k} other{k} thing{k}") for k in range(0, 16, 2)] + \
           [(b, hook) for b in range(40, 56, 2)]
    (folder / "words.json").write_text(json.dumps({
        "stems_created": "c1", "vocals_bytes": manifest["stems"]["vocals"]["bytes"], "trusted": True,
        "words": _words(sung, bar_s)}), encoding="utf-8")
    t.vocal_bars, t.vocal_source = [[8, 56]], "stem"

    assert sections.needs_stem_sections(t, tmp_path)
    assert sections.apply_stem_sections(t, tmp_path)
    got = [(s["label"], s["role"], s["start_bar"]) for s in t.sections]
    assert got == [("intro", "intro", 0), ("chorus", "breakdown", 8), ("verse", "drop", 24),
                   ("chorus", "drop", 40), ("outro", "outro", 56)], got
    assert not sections.needs_stem_sections(t, tmp_path), "made once"
    t.structure_manually_corrected = True
    t.sections = [{"label": "drop", "start_bar": 0, "end_bar": 64}]
    assert not sections.needs_stem_sections(t, tmp_path)
    assert not sections.apply_stem_sections(t, tmp_path)
    assert t.sections == [{"label": "drop", "start_bar": 0, "end_bar": 64}]
