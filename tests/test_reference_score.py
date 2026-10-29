"""Scoring djai's analysis against a reference library (to-do 3.2)."""

from __future__ import annotations

import pytest

from djai import analysis as an
from djai import cli
from djai import library_import as li
from tests import synth
from tests.test_phase5_import import _file_url


@pytest.mark.parametrize("bpm, ref, kind", [
    (128.05, 128.0, "ok"), (128.2, 128.0, "miss"),
    (256.0, 128.0, "double"), (64.0, 128.0, "half"),
    (96.0, 128.0, "3:4"), (85.33, 128.0, "2:3"), (192.0, 128.0, "3:2"),
])
def test_bpm_errors_are_classified(bpm, ref, kind):
    assert li.bpm_error_kind(bpm, ref) == kind


@pytest.fixture(scope="module")
def crate(tmp_path_factory):
    root = tmp_path_factory.mktemp("score")
    cache = root / "cache"
    audio = synth.render_track(root / "a.wav", bpm=124.0, bars=16, seed=3)
    ta = an.analyze_file(audio)
    an.write_sidecar(ta, cache)
    return root, cache, audio, ta


def _xml(root, audio, bpm, first, tonality):
    xml = root / f"rb_{bpm}_{first}_{tonality}.xml"
    xml.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0"><COLLECTION Entries="2">
  <TRACK TrackID="1" Name="A" Tonality="{tonality}" Location="{_file_url(audio)}">
    <TEMPO Inizio="{first:.4f}" Bpm="{bpm:.2f}" Metro="4/4" Battito="1"/>
  </TRACK>
  <TRACK TrackID="2" Name="Gone" Location="{_file_url(root / 'gone.wav')}"/>
</COLLECTION></DJ_PLAYLISTS>
""", encoding="utf-8")
    return xml


def test_a_reference_that_agrees_scores_right_and_reads_nothing_into_the_cache(crate):
    root, cache, audio, ta = crate
    before = sorted(p.name for p in cache.iterdir())
    xml = _xml(root, audio, ta.bpm, ta.first_downbeat + 0.010, ta.camelot)
    rows = li.score_reference(li.parse_rekordbox_xml(xml), cache)
    a, gone = rows
    assert gone["status"] == "missing"
    assert a["status"] == "scored"
    assert a["key_exact"] and a["key_compatible"]
    assert a["bpm_kind"] == "ok"
    assert a["downbeat_ok"] and a["downbeat_ms"] == pytest.approx(10.0, abs=0.5)
    t = li.score_totals(rows)
    assert t["key_exact"] == (1, 1) and t["bpm"] == (1, 1) and t["downbeat"] == (1, 1)
    assert sorted(p.name for p in cache.iterdir()) == before, "scoring writes nothing"


def test_a_reference_that_disagrees_scores_each_error_apart(crate):
    root, cache, audio, ta = crate
    n = int(ta.camelot[:-1])
    neighbour = f"{n % 12 + 1}{ta.camelot[-1]}"          # one step round: compatible
    xml = _xml(root, audio, ta.bpm / 2.0, ta.first_downbeat + 0.050, neighbour)
    (a, _gone) = li.score_reference(li.parse_rekordbox_xml(xml), cache)
    assert not a["key_exact"] and a["key_compatible"]
    assert a["bpm_kind"] == "double", "djai read twice the reference tempo"
    assert not a["downbeat_ok"]
    t = li.score_totals([a])
    assert t["bpm"] == (0, 1) and t["bpm_octave"] == (1, 1)


def test_imported_values_are_not_scored_against_themselves(crate, tmp_path):
    root, _cache, audio, ta = crate
    cache = tmp_path / "imported"
    xml = _xml(root, audio, ta.bpm, ta.first_downbeat, "5A")
    li.apply_import(li.parse_rekordbox_xml(xml), cache)
    (a, _gone) = li.score_reference(li.parse_rekordbox_xml(xml), cache)
    assert "key_exact" not in a and "bpm_kind" not in a
    assert a["skipped"] == ["key already imported", "grid already imported or corrected"]


def test_the_score_command_prints_overall_accuracy(crate, capsys):
    root, cache, audio, ta = crate
    xml = _xml(root, audio, ta.bpm, ta.first_downbeat, ta.camelot)
    assert cli.main(["score", "rekordbox", str(xml), "--cache", str(cache)]) == 0
    out = capsys.readouterr().out
    assert "key exact          1/1 (100%)" in out
    assert "downbeat <= 20 ms  1/1 (100%)" in out
