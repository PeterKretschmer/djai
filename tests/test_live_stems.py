"""Live stems on a deck: the pro-deck stem pads (djai.stems.PARTS).

THREADING CONTEXT: main thread (pytest). Synthetic parts, no stem cache.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from djai.deck import CHANNELS, SAMPLE_RATE, Deck
from tests.test_deck import make_track

#: One tone per part, far apart, so each part's presence is one FFT bin.
TONES = (440.0, 1300.0, 70.0, 5000.0)  # vocals, melody, bass, drums


def stems_track(n_frames: int = SAMPLE_RATE * 4):
    """A track whose four parts are four tones, summing to its audio."""
    track = make_track(n_frames)
    t = np.arange(n_frames) / SAMPLE_RATE
    parts = np.zeros((n_frames + 2, 4 * CHANNELS), dtype=np.float16)
    for k, f in enumerate(TONES):
        parts[:n_frames, 2 * k] = parts[:n_frames, 2 * k + 1] = 0.2 * np.sin(2 * np.pi * f * t)
    audio = parts.astype(np.float32).reshape(-1, 4, CHANNELS).sum(axis=1)
    return dataclasses.replace(track, audio=audio, parts=parts)


def play(track, script=(), blocks=200, n=512, loop=None):
    deck = Deck("a")
    deck.attach(track, 0)
    deck.playing = True
    deck.set_gain(1.0, immediate=True)
    if loop:
        deck.set_loop(*loop)
    out = []
    for i in range(blocks):
        for when, levels in script:
            if when == i:
                deck.set_stems(levels)
        out.append(deck.read(n).copy())
    return np.concatenate(out)


def level(x, f):
    spec = np.abs(np.fft.rfft(x[:, 0] * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    return float(spec[np.argmin(np.abs(freqs - f))])


def test_live_stems():
    track = stems_track()
    plain = dataclasses.replace(track, parts=None)

    # Every part on is the track itself, bit for bit: nothing changes for a
    # deck nobody touches.
    assert np.array_equal(play(track), play(plain))

    # Vocals off: its tone goes, the others stay, and coming back on returns
    # to the track exactly once the blend has run out.
    out = play(track, [(20, (0, None, None, None)), (120, (1, None, None, None))])
    held = out[40 * 512:110 * 512]
    on = play(plain)[40 * 512:110 * 512]
    assert level(held, TONES[0]) < 0.01 * level(on, TONES[0])
    for f in TONES[1:]:
        assert abs(level(held, f) / level(on, f) - 1) < 0.02
    assert np.array_equal(out[130 * 512:], play(plain)[130 * 512:])

    # No click: the toggles move no sample further than the music itself does.
    step = lambda x: float(np.abs(np.diff(x, 2, axis=0)).max())
    assert step(out[8192:]) <= 1.05 * step(play(plain)[8192:])

    # Looping with a part off is the loop of a track that never had it: the
    # seam is crossfaded on the parts too, so the part never flashes back at
    # the wrap (a leak there would be the tone's full 0.2).
    loop = (SAMPLE_RATE * 0.5, SAMPLE_RATE * 0.37)
    p = track.parts.astype(np.float32).reshape(-1, 4, CHANNELS)
    no_bass = dataclasses.replace(plain, audio=p[:, [0, 1, 3]].sum(axis=1))
    looped = play(track, [(0, (None, None, 0, None))], loop=loop)[8192:]
    assert np.abs(looped - play(no_bass, loop=loop)[8192:]).max() < 1e-3
