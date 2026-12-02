"""Energy analysis and scoring (djai.energy). Synthetic audio only, in tmp_path."""

from __future__ import annotations

import numpy as np
import soundfile as sf

from djai import energy

SR = 22050
BEAT = 0.5  # 120 BPM


def _click_track(seconds: float = 30.0) -> np.ndarray:
    """A sparse, bright click on every other beat: no kick, no bass."""
    y = np.zeros(int(seconds * SR), dtype=np.float32)
    click = (np.random.default_rng(0).standard_normal(64) * np.hanning(64)).astype(np.float32)
    for t in np.arange(0.0, seconds - 0.01, 2 * BEAT):
        i = int(t * SR)
        y[i:i + 64] += 0.3 * click
    return y


def _kick_bass_loop(seconds: float = 30.0) -> np.ndarray:
    """Four-on-the-floor kick, a running 55 Hz bass and 16th-note hats."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = 0.35 * np.sign(np.sin(2 * np.pi * 55.0 * t)) * 0.5  # square-ish bass
    kt = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-kt * 30)) * kt) * np.exp(-kt * 12)
    hat = np.random.default_rng(1).standard_normal(int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / 200)
    for b in np.arange(0.0, seconds - 0.3, BEAT):
        i = int(b * SR)
        y[i:i + kick.size] += 0.9 * kick
    for b in np.arange(0.0, seconds - 0.05, BEAT / 4):
        i = int(b * SR)
        y[i:i + hat.size] += 0.08 * hat
    return (y / np.max(np.abs(y)) * 0.9).astype(np.float32)


def _write(tmp_path, name, y):
    path = tmp_path / name
    sf.write(path, y, SR)
    return path


def test_a_sparse_click_scores_lower_than_a_dense_kick_and_bass_loop(tmp_path):
    click = _write(tmp_path, "click.wav", _click_track())
    loop = _write(tmp_path, "loop.wav", _kick_bass_loop())
    analysed, skipped, failures = energy.analyze_library(
        [(click, None), (loop, None)], tmp_path / "cache")
    assert (analysed, skipped, failures) == (2, 0, [])
    scores = energy.load(tmp_path / "cache")
    by_name = {v["path"].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]: v for v in scores.values()}
    assert by_name["click.wav"]["energy"] < by_name["loop.wav"]["energy"]
    assert 1.0 <= by_name["click.wav"]["energy"] <= 10.0
    assert 1.0 <= by_name["loop.wav"]["energy"] <= 10.0
    # One value per ~30 s phrase without a grid, on the same 1-10 scale.
    assert by_name["loop.wav"]["curve"] and all(
        1.0 <= v <= 10.0 for _, v in by_name["loop.wav"]["curve"])


def test_a_cached_file_is_not_re_analysed(tmp_path, monkeypatch):
    loop = _write(tmp_path, "loop.wav", _kick_bass_loop(8.0))
    calls = []
    real = energy.analyze_path

    def counting(path, ta=None):
        calls.append(path)
        return real(path, ta)

    monkeypatch.setattr(energy, "analyze_path", counting)
    cache = tmp_path / "cache"
    assert energy.analyze_library([(loop, None)], cache)[:2] == (1, 0)
    assert energy.analyze_library([(loop, None)], cache)[:2] == (0, 1)
    assert len(calls) == 1
    # Changed content is a new hash, and is measured.
    sf.write(loop, _click_track(8.0), SR)
    assert energy.analyze_library([(loop, None)], cache)[:2] == (1, 0)
    assert len(calls) == 2


def test_an_override_always_wins(tmp_path):
    loop = _write(tmp_path, "loop.wav", _kick_bass_loop(8.0))
    cache = tmp_path / "cache"
    energy.analyze_library([(loop, None)], cache)
    tid = next(iter(energy.load(cache)))
    energy.set_override(cache, tid, 2.3)
    assert energy.load(cache)[tid]["energy"] == 2.3
    assert energy.load(cache)[tid]["override"] is True
    energy.set_override(cache, tid, None)
    assert energy.load(cache)[tid]["override"] is False


def test_the_main_body_uses_mix_points_or_trims_15_percent():
    assert energy.body_span(100.0) == (15.0, 85.0)
    assert energy.body_span(100.0, {"mix_in": 10.0, "mix_out": 90.0}) == (10.0, 90.0)
    # Mix points too close together are not a body.
    assert energy.body_span(100.0, {"mix_in": 40.0, "mix_out": 50.0}) == (15.0, 85.0)
    downbeats = [i * 2.0 for i in range(64)]  # 64 bars at 120 BPM
    assert energy.phrase_starts(128.0, {"downbeats": downbeats}) == [0.0, 32.0, 64.0, 96.0]


def test_scores_follow_library_ranks_and_weights():
    feats = {"a": {"kick": 1.0, "centroid": 9.0}, "b": {"kick": 5.0, "centroid": 1.0}}
    s = energy.score_library(feats, {"kick": 1.0})
    assert s["a"] < s["b"]
    # A negative weight counts the feature upside down.
    assert energy.score_library(feats, {"centroid": -1.0})["a"] < energy.score_library(
        feats, {"centroid": -1.0})["b"]


def test_bringing_songs_in_measures_their_energy(tmp_path, monkeypatch):
    from djai import cli
    from djai import library_import as li

    calls = []
    monkeypatch.setattr(cli.energy_mod, "cmd_analyze",
                        lambda a: calls.append((a.folder, a.cache, a.force)) or 0)
    monkeypatch.setattr(cli, "analyze_folder", lambda *a, **k: ([], 0, 0))
    monkeypatch.setattr(cli, "_free_the_gpu", lambda: None)
    monkeypatch.setattr(li, "parse_rekordbox_xml", lambda p: [])
    monkeypatch.setattr(li, "apply_import", lambda *a, **k: [])
    cache = str(tmp_path / "c")

    assert cli.main(["analyze", str(tmp_path), "--cache", cache, "--force"]) == 0
    assert calls == [(None, cache, True)]  # the whole crate; measured tracks skip
    assert cli.main(["import", "rekordbox", str(tmp_path), "--cache", cache]) == 0
    assert calls[-1] == (None, cache, False)
    # --no-analyze is a quick metadata pass: no audio is decoded for energy either.
    assert cli.main(["import", "rekordbox", str(tmp_path), "--cache", cache,
                     "--no-analyze"]) == 0
    assert len(calls) == 2


def test_calibration_moves_weights_toward_the_reference_arc():
    rng = np.random.default_rng(3)
    ids = [f"t{i}" for i in range(12)]
    # "kick" rises through the set; "centroid" is noise.
    feats = {t: {"kick": float(i), "centroid": float(rng.random())} for i, t in enumerate(ids)}
    weights, report = energy.fit_weights(feats, [ids], {"kick": 0.2, "centroid": 2.0})
    assert report["loss_after"] < report["loss_before"]
    assert weights["kick"] > 0.2 and weights["centroid"] < 2.0
    assert report["openers"][0] < report["peaks"][0]
