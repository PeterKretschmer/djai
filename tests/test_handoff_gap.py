"""D40: deck B's voice comes in where deck A's ends, not bars later."""

from __future__ import annotations

import types

import numpy as np
import pytest

from djai import cli, config
from djai.deck import SAMPLE_RATE

HOP = 0.02
SR = SAMPLE_RATE


def _act(silences, length_s=60.0):
    a = np.ones(int(length_s / HOP), dtype=bool)
    for s0, s1 in silences:
        a[int(round(s0 / HOP)):int(round(s1 / HOP))] = False
    return a, HOP


# Body Talk's shape: both singers never stop for long. Deck A pauses at
# 21.0-21.3 s; deck B starts lines at 15.2 (too early), 21.2, 23.0 and 29.2.
ACT = {"a": _act([(21.0, 21.3)]),
       "b": _act([(15.0, 15.2), (21.0, 21.2), (22.8, 23.0), (29.0, 29.2)])}


def _setup(monkeypatch):
    monkeypatch.setattr(cli.stems_mod, "vocal_activity", lambda tid, cache: ACT[tid])
    fake = types.SimpleNamespace(cache_dir=None, VOICE_QUIET_S=cli.Session.VOICE_QUIET_S)
    grid = dict(beats_np=np.array([0.0]), beat_period=0.5, downbeats=[])  # a bar is 2 s
    return fake, types.SimpleNamespace(track_id="a", **grid), types.SimpleNamespace(track_id="b", **grid)


def test_deck_b_comes_in_at_its_line_start_where_deck_a_ends(monkeypatch):
    fake, a, b = _setup(monkeypatch)
    move = {"deck_frame": 20.0 * SR, "fade": [20.0 * SR, 2.0 * SR]}  # deck A gone at 22.0 s
    back = cli.Session._close_handoff_gap(fake, a, b, 0.0, move, 29.1 * SR, 0.0, 2.0 * SR)
    assert back / SR == pytest.approx(21.19, abs=0.02), "the line start at 21.2 s, not 29.2"
    end = (move["fade"][0] + move["fade"][1]) / SR
    assert 21.0 <= end <= back / SR, "deck A's voice ends in its pause, before deck B sings"
    assert move["deck_frame"] == move["fade"][0]


def test_a_short_gap_and_the_flag_change_nothing(monkeypatch):
    fake, a, b = _setup(monkeypatch)
    move = {"deck_frame": 20.0 * SR, "fade": [20.0 * SR, 2.0 * SR]}
    assert cli.Session._close_handoff_gap(fake, a, b, 0.0, dict(move), 22.5 * SR, 0.0, 2.0 * SR) is None
    monkeypatch.setattr(config, "HANDOFF_CLOSE_GAP", False)
    assert cli.Session._close_handoff_gap(fake, a, b, 0.0, dict(move), 29.1 * SR, 0.0, 2.0 * SR) is None


def test_deck_a_keeps_its_voice_while_deck_b_barely_sings(monkeypatch):
    """More Than Friends -> The Groovy Cat: a few chops of deck B's must not
    take deck A's singer away for the rest of the blend."""
    fake, a, b = _setup(monkeypatch)
    sparse = _act([(0.0, 60.0)])[0]
    sparse[int(30.0 / HOP):int(31.0 / HOP)] = True  # one chop in 20 s
    monkeypatch.setitem(ACT, "b", (sparse, HOP))
    monkeypatch.setitem(ACT, "a", _act([(36.5, 36.8)]))
    fake.VOICE_BACK_UNDER = cli.Session.VOICE_BACK_UNDER
    fake._fader_under = cli.Session._fader_under
    fake._sung_share = lambda t, f0, f1: cli.Session._sung_share(fake, t, f0, f1)
    from djai import transition
    env = np.zeros((24, max(transition.FROM_GAIN, transition.TO_GAIN) + 1))
    env[:, transition.FROM_GAIN] = np.linspace(1.0, 0.0, 24)  # under 0.25 from bar 18 of 24
    move = {"deck_frame": 20.0 * SR, "fade": [20.0 * SR, 2.0 * SR]}  # handed over at bar 11
    k = cli.Session._sparse_handoff(fake, a, b, 0.0, move, 11.0, 24.0, env, 0.0, 2.0 * SR)
    assert k is not None and 18.0 <= k <= 18.5, "moved to where deck A's fader is low (bar 18 + its pause)"
    assert (move["fade"][0] + move["fade"][1]) / SR == pytest.approx(36.53, abs=0.05)
    monkeypatch.setitem(ACT, "b", _act([(21.0, 21.2)]))  # a singer who never stops: unchanged
    assert cli.Session._sparse_handoff(fake, a, b, 0.0, dict(move), 11.0, 24.0, env, 0.0, 2.0 * SR) is None
