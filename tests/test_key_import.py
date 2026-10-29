"""Keys imported from rekordbox (XML ``Tonality``) and Serato (ID3 ``TKEY``).

To-do 3.1. The key another program measured becomes the track's key, as an
imported grid becomes its grid, and re-analysis keeps it.
"""

from __future__ import annotations

import pytest
import soundfile as sf

from djai import analysis as an
from djai import library_import as li
from tests import synth
from tests.test_phase5_import import BPM, _file_url, _syncsafe, _tlv


@pytest.mark.parametrize("text, camelot", [
    ("8A", "8A"), ("08A", "8A"), ("12b", "12B"),       # Camelot, as rekordbox can export
    ("1d", "8B"), ("1m", "8A"), ("6d", "1B"),           # Open Key
    ("Am", "8A"), ("F#m", "11A"), ("Ebmin", "2A"), ("Bbm", "3A"), ("Abm", "1A"),
    ("C", "8B"), ("B major", "1B"), ("A minor", "8A"), ("G♯m", "1A"),
    ("Am+12", "8A"),                                    # a cents offset is dropped
])
def test_key_text_becomes_camelot(text, camelot):
    assert li.to_camelot(text) == camelot


@pytest.mark.parametrize("text", [None, "", "13A", "0B", "H", "xyz", "Am7"])
def test_key_text_that_is_not_a_key_is_none(text):
    assert li.to_camelot(text) is None


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    root = tmp_path_factory.mktemp("keys") / "Music"
    root.mkdir()
    audio = synth.render_track(root / "keyed.wav", bpm=BPM, bars=16, seed=31)
    xml = root / "rekordbox.xml"
    xml.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <COLLECTION Entries="1">
    <TRACK TrackID="1" Name="Keyed" Artist="Tester" Tonality="F#m" Location="{_file_url(audio)}"/>
  </COLLECTION>
</DJ_PLAYLISTS>
""", encoding="utf-8")
    return root, audio, xml


def test_rekordbox_tonality_is_imported_as_the_key_and_survives_re_analysis(library, tmp_path):
    root, audio, xml = library
    tracks = li.parse_rekordbox_xml(xml)
    assert tracks[0].key == "11A"
    summaries = li.apply_import(tracks, tmp_path)
    assert summaries[0].key == "11A" and "key 11A" in summaries[0].line()
    ta = an.load_cached(an.track_hash(audio), tmp_path)
    assert (ta.camelot, ta.key_name, ta.key_imported) == ("11A", "F# minor", True)
    an.analyze_folder(root, tmp_path, force=True)
    ta = an.load_cached(an.track_hash(audio), tmp_path)
    assert (ta.camelot, ta.key_name, ta.key_imported) == ("11A", "F# minor", True)


def test_a_track_without_a_tonality_keeps_its_analysed_key(library, tmp_path):
    root, audio, xml = library
    tracks = li.parse_rekordbox_xml(xml)
    tracks[0].key = None
    li.apply_import(tracks, tmp_path)
    ta = an.load_cached(an.track_hash(audio), tmp_path)
    assert not ta.key_imported
    assert ta.camelot == an.analyze_file(audio).camelot


def _tkey(text: str, encoding: int = 0) -> bytes:
    codec = {0: "latin-1", 1: "utf-16", 3: "utf-8"}[encoding]
    payload = bytes([encoding]) + text.encode(codec) + (b"\x00\x00" if encoding == 1 else b"\x00")
    return b"TKEY" + _syncsafe(len(payload)) + b"\x00\x00" + payload


@pytest.mark.parametrize("encoding", [0, 1, 3])
def test_serato_key_is_read_from_the_tkey_frame(tmp_path, encoding):
    mp3 = tmp_path / "t.mp3"
    frames = _tkey("Ebm", encoding)
    mp3.write_bytes(b"ID3\x04\x00\x00" + _syncsafe(len(frames)) + frames + b"\xff\xfb" * 8)
    assert li.read_id3_text(mp3, b"TKEY") == "Ebm"
    assert li.read_id3_geob(mp3) == {}, "the GEOB reader still only returns GEOB frames"


def test_a_serato_import_brings_the_key(tmp_path):
    root = tmp_path / "root"
    music = root / "Music"
    music.mkdir(parents=True)
    wav = synth.render_track(root / "src.wav", bpm=BPM, bars=16, seed=7)
    audio, sr = sf.read(str(wav), dtype="float32")
    mp3 = music / "keyed.mp3"
    sf.write(str(mp3), audio, sr, format="MP3", subtype="MPEG_LAYER_III")
    frames = _tkey("4A")
    mp3.write_bytes(b"ID3\x04\x00\x00" + _syncsafe(len(frames)) + frames + mp3.read_bytes())
    crates = root / "_Serato_" / "Subcrates"
    crates.mkdir(parents=True)
    (crates / "Keys.crate").write_bytes(
        _tlv("otrk", _tlv("ptrk", "Music/keyed.mp3".encode("utf-16-be"))))
    tracks = li.parse_serato(root / "_Serato_", root=root)
    assert tracks[0].key == "4A"
    li.apply_import(tracks, tmp_path / "cache")
    ta = an.load_cached(an.track_hash(mp3), tmp_path / "cache")
    assert (ta.camelot, ta.key_name, ta.key_imported) == ("4A", "F minor", True)
