"""rekordbox's MP3 times are moved by the decoder-delay offset; scoring reports one (round 2, R0)."""

from __future__ import annotations

import pytest

from djai import config
from djai import library_import as li


def _xml(tmp_path, name):
    xml = tmp_path / f"{name}.xml"
    xml.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0"><COLLECTION Entries="1">
  <TRACK TrackID="1" Name="T" Location="file://localhost/C:/Music/{name}">
    <TEMPO Inizio="1.000" Bpm="120.00" Metro="4/4" Battito="1"/>
    <POSITION_MARK Name="Drop" Type="0" Start="10.000" Num="0"/>
  </TRACK>
</COLLECTION></DJ_PLAYLISTS>
""", encoding="utf-8")
    return xml


def test_an_mp3s_grid_and_cues_move_by_the_offset(tmp_path):
    assert config.REKORDBOX_MP3_OFFSET_MS == pytest.approx(-31.0)
    (t,) = li.parse_rekordbox_xml(_xml(tmp_path, "song.mp3"))
    assert t.first_downbeat_s == pytest.approx(1.0 - 0.031)
    assert t.hot_cues[0][1] == pytest.approx(10.0 - 0.031)


def test_other_formats_and_a_zero_knob_are_left_alone(tmp_path, monkeypatch):
    (t,) = li.parse_rekordbox_xml(_xml(tmp_path, "song.wav"))
    assert t.first_downbeat_s == pytest.approx(1.0)
    monkeypatch.setattr(config, "REKORDBOX_MP3_OFFSET_MS", 0.0)
    (t,) = li.parse_rekordbox_xml(_xml(tmp_path, "other.mp3"))
    assert t.first_downbeat_s == pytest.approx(1.0)


def test_score_totals_separate_a_constant_offset_from_error():
    rows = [{"downbeat_signed_ms": v, "downbeat_ok": abs(v) <= 20} for v in (-30, -31, -32, -29, 250)]
    t = li.score_totals(rows)
    assert t["downbeat"] == (0, 5)
    assert t["downbeat_offset_ms"] == pytest.approx(-30.0)
    assert t["downbeat_after_offset"] == (4, 5), "the 250 ms one is a real error"
