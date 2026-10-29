"""Stem separation experiments: more overlap, averaged shifted passes (to-do 6.1)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from djai import config, stems  # noqa: E402

SOURCES = ("drums", "bass", "other", "vocals")


class Fake:
    """Splits its input into four quarters of itself, and counts its calls."""

    calls = 0

    def __call__(self, x):
        Fake.calls += 1
        return torch.stack([x[0] * 0.25] * len(SOURCES))[None]


@pytest.fixture
def fake(monkeypatch):
    Fake.calls = 0
    monkeypatch.setattr(stems, "_load_model", lambda: (Fake(), "cpu", SOURCES))
    monkeypatch.setattr(stems, "SEGMENT_S", 0.5)
    rng = np.random.default_rng(1)
    return rng.standard_normal((44100 * 3, 2)).astype(np.float32)


def test_the_defaults_are_the_cache_as_built(fake):
    # Round 2: the crate was re-separated with a quarter overlap and two
    # shifted passes, and those became the defaults.
    assert config.STEMS_OVERLAP == 0.25 and config.STEMS_SHIFTS == 2
    assert config.STEMS_STRIP_DOWN is False
    out = stems.separate(fake, 44100)
    assert all(out[n].shape == fake.shape for n in SOURCES)


def test_overlap_and_shifts_agree_with_one_pass_and_cost_more(fake, monkeypatch):
    monkeypatch.setattr(config, "STEMS_OVERLAP", 0.0)
    monkeypatch.setattr(config, "STEMS_SHIFTS", 0)
    plain = stems.separate(fake, 44100)
    plain_calls = Fake.calls
    monkeypatch.setattr(config, "STEMS_OVERLAP", 0.25)
    monkeypatch.setattr(config, "STEMS_SHIFTS", 2)
    Fake.calls = 0
    out = stems.separate(fake, 44100)
    # The stand-in is linear, so every way of cutting and shifting it must
    # give the same stems: the seams and offsets are undone exactly.
    for n in SOURCES:
        assert out[n].shape == fake.shape
        assert np.allclose(out[n], plain[n], atol=1e-4), n
    # Two shifted passes are at least twice the model calls of one.
    assert Fake.calls >= 2 * plain_calls
