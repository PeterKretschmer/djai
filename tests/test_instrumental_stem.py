"""D40: a deck without vocals plays the model's own instrumental where there is one."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from djai import config
from djai import stems as stems_mod
from djai.deck import SAMPLE_RATE
from tests.test_phase3_stems import energy_at, from_stems, track, write_stems  # noqa: F401


def test_the_own_instrumental_replaces_original_minus_vocals(track, tmp_path, monkeypatch):  # noqa: F811
    write_stems(track, tmp_path, seconds=30.0, gain=0.5)
    full = from_stems(track, tmp_path, residual=0.01)
    folder = stems_mod.stems_dir(track.track_id, tmp_path)
    n = int(30.0 * SAMPLE_RATE)
    tone = (0.8 * np.sin(2 * np.pi * 550.0 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)
    own_gain = 0.25  # its own headroom, not the stems' 0.5
    sf.write(str(folder / stems_mod.INSTRUMENTAL_FILE), np.stack([tone, tone], 1) * own_gain,
             SAMPLE_RATE, subtype="PCM_24")
    mpath = stems_mod.manifest_path(track.track_id, tmp_path)
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["stems"]["instrumental"] = {"source_model": "x", "gain": own_gain}
    mpath.write_text(json.dumps(m), encoding="utf-8")

    inst = stems_mod.load_mix(full, tmp_path, "instrumental").audio
    level = 10 ** (float(getattr(track, "track_gain_db", 0.0) or 0.0) / 20)
    seg = inst[SAMPLE_RATE:2 * SAMPLE_RATE, 0]
    assert abs(float(np.max(np.abs(seg))) - 0.8 * level) < 0.01, "back at the file's level"
    assert energy_at(inst, 550.0) > 100 * energy_at(inst, 440.0), "no vocals tone: not original - vocals"

    monkeypatch.setattr(config, "STEMS_OWN_INSTRUMENTAL", False)
    old = stems_mod.load_mix(full, tmp_path, "instrumental").audio
    assert energy_at(old, 550.0) < energy_at(inst, 550.0) / 100, "flag off: original - vocals again"
