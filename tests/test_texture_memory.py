"""The selector's similarity can remember the last few tracks (to-do 6.3)."""

from __future__ import annotations

import pytest

from djai import config, selector
from tests.test_integration import make_analysis


@pytest.fixture
def fake_similarity(monkeypatch):
    # Similarity is 1.0 between tracks with the same first letter, else 0.
    def sim(a, b, cache_dir=None):
        v = 1.0 if a.track_id[0] == b.track_id[0] else 0.0
        return {"timbre": v, "groove": v, "neighbourhood": v}

    monkeypatch.setattr(selector, "similarity", sim)


def _t(tid, tmp_path):
    return make_analysis(tid, 124.0, "8A", 0.5, tmp_path / f"{tid}.wav")


def test_off_by_default_only_the_current_track_counts(fake_similarity, tmp_path):
    assert config.SELECTOR_TEXTURE_MEMORY is False
    current, cand = _t("x1", tmp_path), _t("x2", tmp_path)
    history = [_t("y1", tmp_path), _t("y2", tmp_path), _t("y3", tmp_path), current]
    assert selector.texture_similarity(current, cand, history)["timbre"] == 1.0


def test_on_it_averages_the_current_track_and_the_three_before(fake_similarity, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SELECTOR_TEXTURE_MEMORY", True)
    current, cand = _t("x1", tmp_path), _t("x2", tmp_path)
    history = [_t("x0", tmp_path), _t("y1", tmp_path), _t("y2", tmp_path), _t("y3", tmp_path), current]
    # Current matches; the three before it (y3, y2, y1) do not; x0 is too far back.
    assert selector.texture_similarity(current, cand, history)["timbre"] == pytest.approx(0.25)
    # With no history it is the current track alone.
    assert selector.texture_similarity(current, cand, [])["timbre"] == 1.0


def test_the_ranking_follows_the_texture_when_on(fake_similarity, tmp_path, monkeypatch):
    current = _t("x1", tmp_path)
    history = [_t("y1", tmp_path), _t("y2", tmp_path), _t("y3", tmp_path), current]
    crate = [current, _t("x9", tmp_path), _t("y9", tmp_path)] + history[:3]
    played = {t.track_id for t in history}

    def top():
        ranked = selector.rank_candidates(crate, current, played, history=history)
        return ranked[0].track.track_id

    assert top() == "x9", "like the track playing"
    monkeypatch.setattr(config, "SELECTOR_TEXTURE_MEMORY", True)
    assert top() == "y9", "like the set's last few tracks"
