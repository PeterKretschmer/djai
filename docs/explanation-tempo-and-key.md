# Tempo and key

Two tracks only blend if they play at one tempo, and only sound right together
if their keys agree. This page explains how djai matches tempo without moving
pitch, how the set's tempo travels, and how key decides what plays next. The
settings named here are in the
[configuration reference](reference-configuration.md).

## Key lock: tempo without pitch

Speeding a record up by resampling raises its pitch: 6% faster is a full
semitone sharp (measured: +100 cents). In a club that is the difference
between a blend and a clash. So each deck has **key lock**, on by default
(`KEY_LOCK_DEFAULT`): the deck plays a copy time-stretched to the new tempo at
the original pitch.

The copy is made by the **Rubber Band** command-line tool (R3 engine, vendored
for Windows under `djai/bin/rubberband/`, GPL), on a worker thread, never in
the callback. Measured at +6%: 0.00 cents of pitch shift, transients 14 times
cleaner than the phase vocoder it replaced, 69.5 MB peak memory per stretch.

A whole-track stretch takes 14-20 s, and a blend can be armed sooner than
that. Three things cover the gap:

1. **A window render.** At load, just the blend's own bars are stretched first,
   which takes a few seconds.
2. **A late copy swaps in by itself** when it finishes, if key lock is still
   on, the source still matches and the rate still fits. It only swaps in onto
   the plain source or a one-segment window, never over a deck that is
   mid-glide (see below), because that would replace the glide with a
   constant rate.
3. **Until either is ready, the deck resamples**, and the log says so.

Turning key lock off swaps the original back under the playhead, crossfaded
over 64 frames.

## The set's tempo travels

A set opened at 100 BPM should not still be stretched back to 100 an hour
later. The beat clock follows the mix:

- **During a blend** the incoming track is matched to the master tempo.
- **At every hand-over** the master clock passes to the deck that is now the
  mix (`Engine.hand_master_to`).
- **After the hand-over** the clock **glides** to the incoming track's own
  BPM over `MASTER_GLIDE_BARS` (16) bars, one small step per bar line, so the
  track ends up playing at its native tempo with no audible jump.
  `MASTER_TEMPO_LOCKED=1`, or `tempo hold`, turns this off for a fixed-tempo set.

On a key-locked deck a glide is not a series of resampled steps: the optional
`keylock` extra installs **pylibrb** (Rubber Band's real-time engine), which
renders a ramp, a copy whose stretch follows the glide, so pitch holds through
it (99.8% of windows within 5 cents in tests). When the glide lands, a final
copy at the new rate takes over. A glide that would run into the next blend is
squeezed to finish before it, and a new ramp is rendered for the squeezed
plan.

## Tempo modes (Phase 7c)

The `tempo` command picks how the set's tempo moves. None of the modes changes
how a move sounds: each still runs through the glides and rides above. The
booth's status bar shows the mode.

- **ride** (default): after each hand-over the clock glides to the new track's
  own tempo.
- **hold**: no glide. The set stays at its tempo, and each track is matched to
  it. A track more than `MAX_STRETCH_RATIO` (8%) away cannot be matched, so it
  plays at its own tempo, takes the clock, and becomes the new held tempo.
- **home**: a target (`tempo home 126`, or the older `tempo 126`) that the
  journey steers toward, a track at a time.
- **curve**: a target that moves (`tempo curve 124 128 60`: from 124 to 128 over
  an hour). The journey re-plans as it moves, and at the end the curve becomes a
  home target at its last tempo.

## How two tempos meet

`selector.tempo_path` decides how the playing tempo and a candidate's tempo can
meet, preferring the smallest gesture that works:

| Path | When | What happens |
|---|---|---|
| `direct` | within the stretch cap | deck B is stretched to the master tempo |
| `ride` | a bit further | the playing deck is walked toward deck B before the blend: at most 6%, about 3 bars per percent, 8-32 bars, finished at least 36 bars before the blend so nothing moves while both decks are audible |
| `half` / `double` | an 87 BPM track under a 174 BPM one | count the incoming track at half or double; every other beat lines up and nothing changes speed |
| `none` | no path | the selector avoids it; if it must play, it is a cut |

The **stretch cap** is `MAX_STRETCH_RATIO` (8%). It is never exceeded
silently: the selector does not offer a track past it, the supervisor refuses
a load past it, and a ride that would end at the cap and still not close the
gap becomes a cut instead of a stretch past it.

**`tempo <bpm>`** gives the set a target. With a target, paths **travel**: the
playing deck is ridden toward the incoming track, and the incoming track keeps
as much of its own tempo as the ride buys, so the set climbs (or falls) a mix
at a time. Without a target, the incoming track is held to the playing tempo.
Measured: a simulated set rode from 101 to 128 BPM in 7 tracks, every one a
blend.

A cued song whose tempo is past the cap is not dropped. It waits in the queue
marked as needing a bridge, and you choose: `bridge tempo` (deck A echoes out and the song
comes in at its own tempo) or `bridge track` (a bridging track inside the
cap plays first).

## Key

Key is detected offline with Krumhansl-Schmuckler profiles over a chroma taken
from the harmonic part of the signal above C3, because kick drums have pitched
tails in the bottom octaves that otherwise dominate. It finds the tonic
reliably but, like every profile method, can confuse a minor key with its
relative major. That is harmless here: relative keys share a Camelot number and
count as compatible. Key accuracy on this crate is unmeasured: none of its
files carries a key tag to compare with.

Keys are compared on the **Camelot wheel**. Compatible means the same key, or
one step away: the same number with the other letter (relative major or
minor), or the same letter one number either side. Diagonals do not count.

### Tiers

The selector ranks candidates **by tier first**, then by score within a tier.
Any tier-1 track outranks any tier-2 track, whatever their scores:

1. **Tier 1:** a compatible key, within 5% of the playing tempo (counting
   half and double time).
2. **Tier 2:** a key clash that a ±1 semitone **key-shift** on the incoming
   deck turns compatible.
3. **Tier 3:** anything else the tempo paths can blend.

A pair that needs a ride is never tier 1 or 2. Nothing is filtered: a set
never strands because the strict tiers are empty. Measured on the 105-track
crate, compatible top picks went from 82.7% to 89.4%, at a cost of about 7% in
how closely the energy follows its target. The set planner does not use tier 2
yet (see [BLOCKERS.md](../BLOCKERS.md)).

### Harmonic modes

`harmonic` (or "keep it in key" in plain words) changes how hard key steers:

| Mode | What the ranking does |
|---|---|
| `auto` | the tiers above: compatible first, never a filter |
| `strict` | only same, relative, adjacent or a key-shift rescue; if nothing qualifies, `auto` instead |
| `boost` | for one pick: an energy-boost move (+2 or +7 on the same letter, within 5% tempo, no ride) first, then back to the previous mode |
| `free` | key tiers ignored; score alone ranks |

The energy boost is Mixed In Key's: "+2 on the same letter ... use it in
moderation"; one semitone (+7) is the same idea, smaller. A boost is never
made by the autopilot on its own: sources warn that one every transition
loses its impact ([research](dj_research.md), section 3).

### Key-shift

A key-locked deck can also be **pitched** by ±1 semitone without changing its
tempo. That turns a clash into a compatible pair for about 35% of the crate's
clashing pairs. The shift is only applied to a key-locked deck, it is kept
through glides, final copies and stem mixes (each is rendered at the deck's
pitch), and the selector ranks the track by its shifted key.

## Phase and drift

Matching tempo is not enough; the beats must line up. The supervisor's drift
monitor compares each deck with the master clock every 100 ms and nudges or
resyncs it (see [explanation-architecture.md](explanation-architecture.md)).
Ride and glide steps change when the master reaches a given frame, so each
blend's entry is anchored to the master deck's actual position, not to a frame
computed when it was armed. Glide steps are timed by integrating the step
rates, so they land on their bar lines.

Drift is measured against the analysed grid, not the music. A track whose own
tempo wanders away from its grid cannot be followed without live beat tracking
in the audio path, which is out of scope. That is why grid quality matters:
see [how-to.md](how-to.md) for fixing a grid.
