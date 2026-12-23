# How djai is built

This page explains why the program is shaped the way it is. For what to type,
see the [commands reference](reference-commands.md); for the settings named
here, the [configuration reference](reference-configuration.md). What each
part must do, and how that is checked, is in [SPEC.md](../SPEC.md).

## The one idea

A language model takes seconds to answer. An audio callback has milliseconds.
Making the model faster cannot reconcile those two facts, so djai never tries.
It keeps them apart:

```
     REPL thread            scheduler thread          audio thread
  +----------------+      +------------------+    +------------------+
  | your text      |      | commands sorted  |    | callback():      |
  |      |         |      | by musical time  |    |  drain queue     |
  | intent.py -----+----->|                  |    |  read both decks |
  | (Ollama, ~0.5s)| cmd  |  fires on a      |--->|  mix + EQ + gain |
  |      |         |      |  bar or phrase   |  Q |  write output    |
  | supervisor     |      |  line            |    |                  |
  |  .validate()   |      +------------------+    | no LLM, no I/O,  |
  +----------------+                              | no locks, no log |
                                                  +------------------+
```

Latency is hidden by **quantization, not speed**. A sentence is parsed into a
structured command and queued to fire on a musical boundary, often a phrase
line up to a minute of music away. A model that takes three seconds is still
early.

## Three layers

| Layer | Modules | Thread | May touch audio? |
|---|---|---|---|
| Chat and intent | `intent.py`, `actions.py` | REPL, UI workers | never: returns a description, not a command |
| Command queue | `commands.py`, `scheduler.py` | scheduler | only by enqueueing |
| Audio engine | `deck.py`, `engine.py`, `transition.py` | audio | is the audio |
| Oversight | `supervisor.py` | monitor | only through the scheduler |

Everything that decides (the selector, planner, transition designer, preview,
closed loop) runs on control threads and hands the engine finished commands.
Every module's docstring names the thread it runs on.

The model never picks a track and never sets a gain. It returns one of nine
intent actions (`next_track`, `cue_track`, `skip_queued`, `set_energy`,
`set_phase`, `set_transition_style`, `hold_blend`, `describe_state`, `none`),
or an action-language plan. A track is chosen by `selector.py`, a pure function
over the cache, and a song request is resolved by deterministic fuzzy matching
in `songs.py`. A hallucinated title has nowhere to go.

## The real-time rules

`Engine.callback` is the only real-time code in the program. It obeys:

- no LLM, no network, no file I/O, no logging, no printing;
- no locks and no blocking calls;
- no large or unbounded allocation;
- no exception may escape (one would kill the stream, so exceptions become
  silence: a dropout is survivable, a dead stream is not).

The one channel in is `Engine.queue`, drained at the top of every callback.
Commands carry finished data: `LoadTrack` carries decoded audio, never a path.
Everything slow happens elsewhere and arrives as a buffer to swap in: decoding,
the Rubber Band stretch, stem mixes, the noise riser, filter coefficients
(built once into a table the callback only indexes).

One known exception is recorded in [BLOCKERS.md](../BLOCKERS.md):
`scipy.signal.sosfilt` returns fresh arrays on each call, so the callback is
free of persistent allocation but not of temporaries.

## Two clocks

- **Deck time** is a frame index into one deck's buffer. It advances at the
  deck's rate.
- **Engine time** is frames since the stream started, shared by both decks.
  Every command's `execute_at` is in engine time.

`phrase.py` converts between them, and between frames, beats, bars and 32-bar
phrases. A conversion is only valid while the deck's rate is constant, which is
why rate changes (rides, glides) are themselves scheduled commands on bar
lines.

The engine publishes `engine.clock`, one tuple of frames played, master beat
and both deck positions, rebound once per callback. Reading those values
separately from another thread is a race: the callback moves deck positions
before the beat counter, and a reader in between sees a block of phantom skew.

## The scheduler and its bands

`scheduler.py` holds pending commands sorted by `execute_at` and releases each
one when the engine reaches it. It polls every 2 ms, so a command lands within
about one tick plus one audio block of its musical position. The cue point is
corrected for that lateness: a deck started late starts where it would have
been.

Every command belongs to a band, by how far ahead it is:

| Band | Horizon | Used for |
|---|---|---|
| Immediate | up to 2 bars | panic, overrides, the operator's hand |
| Short | up to 8 bars | corrections: the closed loop, "harder now", play-now |
| Medium | further out | transitions, master tempo glides, planned moves |

Commands can carry a `CancelToken`. Cancelling a token withdraws every command
that carries it, which is how a transition, a ride or a glue gesture is backed
out as a unit.

Panic is not scheduled at all. `cut`, `killbass` and `stop` (and the UI's
`/panic/{action}` POSTs) go straight onto the engine queue with `IMMEDIATE`.
A panic cut is silent within two audio blocks.

## The feature bus

`telemetry.py` is how the rest of the program sees what the callback did. The
audio thread is the one writer. Each block it writes a row into a preallocated
ring: master beat, transition state, master peak and limiter gain, and per deck
its position, rate, stretch ratio, native BPM, beat period and EQ, filter and
loop state. Any number of readers on any thread read it.

The writer never reads consumer state: there is no "is the reader ready" flag
and no backpressure, because either would let a stalled reader reach into the
audio thread. A reader that falls behind loses old rows and nothing else, and
the drop is counted.

## The supervisor

`supervisor.py` runs on its own monitor thread. Its job is not to prevent every
bad mix; it is to keep model output off the decks and to make what happened
inspectable afterwards.

- **Validator.** Nothing reaches the scheduler without passing `validate()`:
  the track is in the cache and its file exists, the stretch is inside the cap,
  the target deck is not mid-transition, values are in range. Generated
  transition envelopes are checked too: the vocal-clash rule, the energy floor
  (`repair_floor`), and the placement floor (a blend may not start before 40%
  of the outgoing track, or 25% for a drop-aligned one).
- **Drift monitor**, every 100 ms. Each deck's beat position is compared with
  the master clock. Under 5 ms is ignored; 5-20 ms gets a small rate nudge;
  over 20 ms is a hard resync at the next downbeat, crossfaded like a beat
  jump. Corrections are relative to the deck's nominal rate and removed once
  drift clears, so the controller cannot limit-cycle.
- **Stall check.** PortAudio can stop calling the callback without reporting
  an error. The supervisor notices that the music has stopped and logs it.

Every decision and intervention lands in `logs/session_<timestamp>.jsonl`, one
JSON object per line, with the track pair, the position in bars, the trigger
and the action. `evaluation.py` replays a session log offline into the same
decision sequence, and `explain` at the prompt reads it back.

## When things fail

Dead air is the failure that matters in front of a room, so several layers
guard against it:

- **Fallback player** (`fallback.py`). It holds one decoded track and loops
  it, and does nothing clever. A watchdog takes over the output if the
  callback stops completing blocks for 400 ms or underruns in a burst.
  A dead stream is reopened, and the mix gets the output back once it has
  been healthy for 5 s.
  `--no-fallback` disables it.
- **A deck that runs out** of audio fades instead of stopping dead, and a
  track whose file is shorter than its analysis is caught early and mixed out.
- **Unusable analysis** (a NaN tempo, an empty grid) sets the track aside
  instead of crashing selection.
- **The model being down** changes nothing structural: keyword matching
  answers, and every command at the prompt works without it.
- **Quarantine.** A track whose grid confidence is below the preflight bar,
  and which no person has corrected, is left out of autonomous selection. It
  can still be cued by hand.

`tests/test_live_robustness.py` holds the failure-mode catalogue: one
adversarial test per failure, each checking that the audio stays continuous.

## The local model

`intent.py` makes one `POST /api/chat` to Ollama per typed line: single-turn,
stateless, not streamed. Three things make an 8B model safe here:

- **Decoding is schema-constrained.** The request carries a JSON schema in
  `format` with the valid actions as an `enum`. An action outside them cannot
  be represented.
- **The prompt is flat and short:** a role line, the actions, worked examples.
- **Failure is not an error path.** On a timeout, a connection error or a
  malformed answer, keyword matching takes over, and failing that an inert
  `none` is logged with the reason.

`num_thread` is 6 of 16 hardware threads, to leave CPU for the callback. The
model stays loaded in VRAM for the whole set (`OLLAMA_KEEP_ALIVE=-1`), because
a cold load costs about 49 s; `play` unloads it when the set ends, and `stems`
and `analyze` unload it before they use the GPU.

## Track analysis

Everything the program knows about a track is measured offline by `analyze`,
never during a set, and cached.

- **Beat grid.** Beats and downbeats come from **Beat This!** (the `beats`
  extra, about 0.7 s a track on a GPU), with the older librosa detector as a
  fallback. The grid stored is uniform: a constant tempo and a first
  downbeat, because that is what a deck can hold phase against. Against the
  audio's own onsets, librosa grids drifted a median 48 ms start to end;
  Beat This! grids drift a median 4 ms.
- **Grid confidence** is the weakest of three independent checks: beat
  agreement with Beat This!, bar agreement, and drift against the onsets from
  start to end. A grid at twice or half the tempo matches half the beats for
  free, so shares are rescaled to give that no credit. A track is flagged for
  review when twice its tempo scores nearly as well as the detected tempo.
- **Loudness.** Integrated loudness (BS.1770) and true peak, both of the file
  and of the track as played through the deck's EQ (which lifts the peaks of
  heavily limited masters by 2-3 dB). Each track is normalised at load toward
  `LOUDNESS_TARGET_LUFS`, cut further where needed to keep its peaks under
  `LOUDNESS_MAX_TRUE_PEAK_DBTP`, so the master limiter only catches true
  overs.
- **Key**, by Krumhansl-Schmuckler profiles (see
  [explanation-tempo-and-key.md](explanation-tempo-and-key.md)).
- **Sections** (intro, build, drop, breakdown, outro) as bar ranges.
  Boundaries come from novelty in the bar-by-bar similarity of timbre and
  harmony, weighted toward 4- and 8-bar lines. The first and last of three or
  more segments are the intro and outro; a segment within 3 dB of the loudest
  is a drop; one rising into a drop is a build; the rest are breakdowns.
- **Vocal bars**, from the vocal stem once `stems` has run (a bar is vocal
  when the stem is within 12 dB of the mix), otherwise from a spectral
  detector.
- **Vocal cues and bass per bar**, once stems exist. `vocal_cues` holds where
  the singing starts and stops, and the hook: the vocal phrase that comes
  back most, found by self-similarity of the vocal stem's harmony, with its
  first word when the track has trusted transcribed words. `bass_bars` holds
  the bass stem's level per bar, which places the bass swap. They become the
  `vocal in`, `vocal out` and `hook` (or `lyric`) auto hot cues, after the two
  mix cues and before the drop and break cues. Only a cue set still made
  entirely by `analyze` is rebuilt; a person's or an imported set is left
  alone. Both fields are filled by running `analyze` again after `stems`.
- **Intensity**, one 0-1 score on loudness-normalised audio: percussive share,
  onset flux and onset density.
- **Mix points, uncertainty and embeddings** (`understanding.py`): ranked
  mix-in and mix-out regions with an inspectable quality score, a confidence
  on each section label, and the timbre and groove vectors the selector
  compares. Each is a heuristic, and named as one.

**Human corrections win.** A grid fixed with `grid` or in the UI, or imported
from Rekordbox or Serato, is marked `grid_manually_corrected`, and analysis
lays everything else over it without replacing it. Structure corrections from
`annotate --apply` are kept the same way.

**Schema versions.** Every sidecar carries its schema version, checked before
anything in it is used. The current schema is v11, which re-measured the
per-beat loudness and chroma that older versions held one beat late. An older
entry is stale and is re-analysed by `analyze`, carrying over its corrected
grid, hot cues and corrected structure.

## Where data lives

| Path | What | Written by |
|---|---|---|
| `cache/<hash>.json` + `.npz` | analysis sidecars, schema v11 | `analyze`, `import`, grid fixes |
| `cache/stems/<track_id>/` | four FLAC stems and a manifest | `stems` |
| `cache/stems/<track_id>/words.json` | sung words with times, and a `trusted` flag | `scratch/phase7b/transcribe.py` (manual batch) |
| `cache/waveforms/` | three-band waveforms | the UI, on first request |
| `cache/library/playlists.json` | imported playlists | `import` |
| `logs/session_*.jsonl` | the decision log, rotated at 10 MB | `play` |
| `logs/set_state.json` | cue queue, history, plan; crash-safe | `play` |
| `logs/models/` | learned preference model versions | `model learn` |
| `recordings/` | FLAC recordings, newest 5 kept | `play --record` |

The hash in a sidecar's name is over the file's content (size, head and tail),
so renaming or moving a track still hits its cache entry. Writes to the set
state are atomic (`os.replace`), so a killed process leaves the old file or the
new one, never half of either.
