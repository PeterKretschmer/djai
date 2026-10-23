"""Phase 6a: vocal bars measured from the vocals stem (analysis.apply_stem_vocals).

Ground truth is synthetic (tests/synth.py:STRUCTURED_LAYOUTS): the sung line is
known bar by bar, and its "vocals stem" carries the instrumental as bleed at
-20 dB, harsher than a clean separation. Real-crate agreement cannot be
checked without annotations; the crate measurement is in scratch/phase6a.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from djai import analysis as an
from djai import stems
from djai import understanding as u
from tests import synth


def _analysis(track_id: str, path, bpm: float, n_bars: int) -> an.TrackAnalysis:
    """A grid-only analysis of a synth track: bar 0 at t=0, four beats a bar."""
    spb = 60.0 / bpm
    beats = [i * spb for i in range(n_bars * 4)]
    return an.TrackAnalysis(
        track_id=track_id, path=str(path), title=track_id,
        duration_s=n_bars * 4 * spb + 1.0, bpm=bpm, beats=beats,
        downbeats=beats[::4], key_name="A minor", camelot="8A",
        beat_rms=[0.1] * len(beats), energy=0.5, grid_confidence=1.0,
    )


def _flags(ta: an.TrackAnalysis, n: int) -> list[bool]:
    out = [False] * n
    for a, b in ta.vocal_bars:
        for bar in range(max(0, a), min(n, b)):
            out[bar] = True
    return out


@pytest.fixture(scope="module")
def stemmed(tmp_path_factory):
    """Ten structured tracks with stems in a cache, and their per-bar truth."""
    root = tmp_path_factory.mktemp("stemvocals")
    cache = root / "cache"
    out = []
    for i, ((layout, vocal), bpm) in enumerate(
        zip(synth.STRUCTURED_LAYOUTS, synth.STRUCTURED_BPMS)
    ):
        tid = f"synth{i:02d}"
        _labels, truth = synth.structured_track(
            root / f"{tid}.wav", bpm, layout, vocal, seed=i, root_midi=45 + i % 5,
            stem_dir=stems.stems_dir(tid, cache), bleed_db=-20.0,
        )
        out.append((_analysis(tid, root / f"{tid}.wav", bpm, len(truth)), truth))
    return cache, out


def test_stem_vocals_match_the_known_sung_bars(stemmed, capsys):
    cache, tracks = stemmed
    tp = fp = fn = 0
    for ta, truth in tracks:
        ta = dataclasses.replace(ta)
        assert an.apply_stem_vocals(ta, cache)
        assert ta.vocal_source == "stem"
        flagged = _flags(ta, len(truth))
        tp += sum(t and f for t, f in zip(truth, flagged))
        fp += sum(f and not t for t, f in zip(truth, flagged))
        fn += sum(t and not f for t, f in zip(truth, flagged))
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    with capsys.disabled():
        print(f"\n    stem vocals: precision {precision:.1%}, recall {recall:.1%} "
              f"({tp} tp, {fp} fp, {fn} fn)")
    assert precision >= 0.9 and recall >= 0.9


def test_an_instrumental_track_gets_no_vocal_bars(stemmed):
    cache, tracks = stemmed
    for ta, truth in tracks:
        if not any(truth):
            ta = dataclasses.replace(ta)
            assert an.apply_stem_vocals(ta, cache)
            assert ta.vocal_bars == [] and ta.vocal_fraction == 0.0
            return
    pytest.fail("the synthetic set has an instrumental layout")


def test_stem_vocals_record_uncertainty_and_rederive_mix_regions(stemmed):
    cache, tracks = stemmed
    ta = dataclasses.replace(tracks[0][0])
    an.apply_stem_vocals(ta, cache)
    assert 0.0 <= ta.uncertainty["vocals"] <= 1.0
    assert ta.mix_in_regions and ta.mix_out_regions, "derive ran on the new vocals"


def test_a_track_without_stems_keeps_its_spectral_vocals(tmp_path):
    ta = _analysis("nostems", tmp_path / "x.wav", 128.0, 32)
    ta.vocal_bars, ta.vocal_fraction, ta.vocal_source = [[4, 12]], 0.25, "spectral"
    assert not an.apply_stem_vocals(ta, tmp_path / "cache")
    assert ta.vocal_bars == [[4, 12]] and ta.vocal_source == "spectral"


def test_a_persons_vocal_bars_are_never_measured_over(stemmed):
    cache, tracks = stemmed
    ta = dataclasses.replace(tracks[0][0])
    u.correct_structure(ta, None, [[0, 4]])
    assert ta.vocal_source == "manual"
    assert not an.apply_stem_vocals(ta, cache)
    assert ta.vocal_bars == [[0, 4]] and ta.vocal_source == "manual"


@pytest.mark.parametrize("manual, measured, expected", [
    (False, True, "spectral"), (True, True, "manual"), (False, False, ""),
])
def test_a_v9_sidecar_upgrades_with_its_vocal_source_labelled(
    tmp_path, monkeypatch, manual, measured, expected
):
    ta = _analysis("v9track", tmp_path / "x.wav", 128.0, 32)
    ta.analysis_version = 9
    ta.structure_manually_corrected = manual
    ta.vocal_fraction = 0.25 if measured else None
    path = an.write_sidecar(ta, tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.pop("vocal_source")  # a genuine v9 file never had it
    path.write_text(json.dumps(raw), encoding="utf-8")

    def no_audio(*_a, **_k):
        raise AssertionError("an upgrade must not decode audio")

    monkeypatch.setattr(an.librosa, "load", no_audio)
    monkeypatch.setattr(stems.sf, "read", no_audio)
    data, status = an.read_sidecar(path)
    # It used to upgrade with its vocal source labelled; since v11 (Phase 7a
    # D20: per-beat features a beat late) it is stale and re-measured.
    assert status == "stale" and data is None


def test_analyze_measures_vocals_from_stems_and_keeps_annotations(tmp_path):
    """End to end: `analyze` upgrades a track to stem vocals; an annotated one stays."""
    folder, cache = tmp_path / "tracks", tmp_path / "cache"
    layout, vocal = synth.STRUCTURED_LAYOUTS[0]
    wav = folder / "song.wav"
    synth.structured_track(wav, synth.STRUCTURED_BPMS[0], layout, vocal, seed=0)
    tid = an.track_hash(wav)
    synth.structured_track(wav, synth.STRUCTURED_BPMS[0], layout, vocal, seed=0,
                           stem_dir=stems.stems_dir(tid, cache), bleed_db=-20.0)
    assert an.track_hash(wav) == tid, "stems written for the same audio"

    ta = an.analyze_folder(folder, cache)[0][0]
    assert ta.vocal_source == "stem"
    assert an.load_cached(tid, cache).vocal_source == "stem", "written to the sidecar"

    u.correct_structure(ta, None, [[2, 6]])
    an.write_sidecar(ta, cache)
    again = an.analyze_folder(folder, cache)[0][0]
    assert again.vocal_bars == [[2, 6]] and again.vocal_source == "manual"


def test_silent_bars_are_never_called_sung(tmp_path):
    cache = tmp_path / "cache"
    folder = stems.stems_dir("quiet", cache)
    folder.mkdir(parents=True)
    import soundfile as sf

    sr = 44100
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(8 * sr) / sr).astype(np.float32)
    tone[4 * sr:] = 0.0  # the second half is silence in every stem
    for name in stems.STEM_NAMES:
        sf.write(str(folder / f"{name}.flac"), np.stack([tone, tone], axis=1), sr)
    (folder / "stems.json").write_text(json.dumps({"model": stems.MODEL_NAME}), encoding="utf-8")
    ratio = stems.vocal_ratio_per_bar("quiet", cache, np.arange(0, 8.5, 1.0))
    assert np.all(np.isfinite(ratio[:4])) and np.all(np.isneginf(ratio[4:]))
