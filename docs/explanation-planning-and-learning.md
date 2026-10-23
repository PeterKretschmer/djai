# Choosing tracks, planning the set, and learning

This page explains how djai decides what plays next, how it plans a whole set,
how it reacts when the room's energy drops, and what it learns from you. None
of these decisions is made by the language model. The model can at most say
which way you want the energy to go; everything below is deterministic code,
so every choice can be explained from the log (`explain`).

## Choosing the next track

`selector.py` is a pure function over the analysis cache. For each candidate
it works out:

- **how the tempos meet** (direct, ride, half or double time, or not at all;
  see [explanation-tempo-and-key.md](explanation-tempo-and-key.md));
- **the key relation** on the Camelot wheel, and whether a key-shift would
  rescue a clash;
- **energy**: how the track's measured intensity fits the direction you asked
  for and the set phase;
- **similarity**: how alike the two tracks sound, by timbre (stem balance and
  how percussive it is) and groove (where the loudness sits across a bar).
  This is a measured likeness, not a genre label;
- **grid confidence** and **mix-point quality**.

Candidates are ranked **by tier first** (a compatible key within 5% of the
tempo, then a clash a key-shift fixes, then the rest), then by score within a
tier. Penalties keep a set varied: the same artist within 5 tracks, the same
key within 3, two vocal-led tracks back to back. Nothing already played is
offered, and a quarantined track (an uncorrected weak grid) is never picked
automatically.

The **set phase** steers intensity: `warmup` aims at 0.45 or below, `peak` at
0.6 or above, and `build` and `cooldown` step 0.08 up or down from the playing
track. Intensity is one 0-1 score measured on loudness-normalised audio, so a
quiet track with a lot of drive outranks a loud ambient one.

The next track is not chosen alone. `plan_journey` looks three tracks ahead
(a beam search) and plays only the first step of the best plan, so a pick that
strands the set one mix later loses to one that keeps options open.

`suggest` shows the same ranking with every reason it used. `cue <song>` takes
a song by name instead; the model may pull the song name out of a sentence,
but the lookup itself is fuzzy matching in code, and it never guesses: several
close matches come back as candidates, none says so.

## Planning the set

`planner.py` plans every slot from now to the end of the set (90 minutes by
default; `plan <minutes>` changes it) with a beam search over the selector's
own ranking. There is one plan, seen at three horizons: the next two tracks,
the next 30 minutes, and the whole set.

The plan is **soft**. It is re-made after every cue, whenever you change the
queue, and whenever the set goes off it, and only its first slot is ever acted
on. Your cues are **hard constraints**: they sit in fixed slots (next, or after
N tracks), and the plan routes around them, choosing the track before each cue
so the cue is reachable inside the stretch cap.

A **persona** shapes the plan:

| Persona | Energy arc | Transitions | Risk |
|---|---|---|---|
| `default` | build, peak, a breather, a second higher peak, a short landing | auto | 1 per 30 min |
| `guetta` | quick climb, repeated peaks with short releases | showy | 1.5 per 30 min |
| `hype` | high throughout | showy | 2 per 30 min, more callbacks |
| `warmup` | low and slow | invisible | none |

Beyond following the arc, a plan earns credit for **contrast** (tension and
release), **callbacks** (returning to a sound from at least 20 minutes
earlier) and a controlled amount of **risk** (a pick unlike what is playing).
These are hand-set heuristics, labelled as such: no model has been trained on
sets. `planner.critique` scores a plan out of 10 without a model; an LLM note,
when one is available, is advisory only. How well a track fits the plan is
also a term in `suggest`'s ranking.

**The set state is crash-safe.** The cue queue, what has played and the plan
are written to `logs/set_state.json` with an atomic file replace. If the
process is killed, the next `play` resumes the set; a set that ended cleanly
starts fresh.

## Reacting to the room: the closed loop

`room.py` measures what the room is hearing, off the limited master output:
loudness per bar (K-weighted), spectral flux and loudness dynamics. These are
**proxies**: they say what the system played, not what the crowd felt, and
every reading is labelled `proxy`.

The **energy loop** compares each bar's measured energy with the same measure
taken on the playing track's own audio at that bar. A breakdown the producer
wrote is not a drop; what is left over is what the mix did. Off by 2.5 dB for
two bars counts as a drop or a spike, and the loop answers through the Short
band: first by putting back energy controls something else moved (which
cannot overshoot), then by a bounded correction step. It is deliberately slow
and bounded, so it cannot oscillate. Measured: 2,524 bars of real tracks with
no fault, no correction; 15 of 15 injected faults recovered within 9 bars.

**You always win.** A hand on a deck's EQ or filter makes those controls yours
until the next hand-over, and the loop only watches. `mc on` pauses it, so a
deliberate dip for the microphone is not read as a fault. `CLOSED_LOOP_ENABLED=0`
turns it off.

An optional room microphone is planned but not wired: no input device is
opened yet, and the loop would never act on the mic anyway. Its role is a
second, noisier reading for comparison.

## What it learns from you

`feedback.py` reads the session logs for three kinds of evidence:

- **Verdicts and labels:** "that worked", "that didn't work", "too early",
  "too late", "more like this", "less like this", typed at the prompt or
  pressed in the UI. These are matched from plain words in code, before the
  model, on the whole line, so a song request is never mistaken for feedback.
- **Choices:** which suggested track you cued, against the ones you passed
  over, and what you overrode or skipped.
- **Previews:** which measure the critic found furthest outside the
  reference range at the time.

From these it learns small things: weights for the critic's measures, and
multipliers for the selector's ranking terms. Nothing learned changes what a
transition does or can arm something unsafe; the worst a bad night of feedback
can do is re-rank candidates. Weights move only with enough evidence behind
them and are clamped to a range.

There are two layers:

- **The stable model** is learned from the logs with `model learn` and stored
  as numbered versions under `logs/models/`, with a pointer to the current
  one. `model rollback [v]` restores a version exactly; `model versions` lists
  them.
- **The night layer** is learned from tonight's log alone, in a tighter range,
  and never written into the stable model.

Each is learned per persona beside a global one. At use, the stable and night
weights are multiplied.

The fixes made from ear checks during development are general rules in the
code, not learned weights: the learner only knows what reaches the logs
through the words and buttons above.
