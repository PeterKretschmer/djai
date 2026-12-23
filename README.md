# djai: an AI DJ that holds a room

A two-deck DJ that mixes a set on its own: it picks each next track, matches
tempo and key, designs the transition, checks it before it plays, and hands
voices and basslines from one track to the next on the phrase. You steer it by
typing plain English at a terminal prompt or from a web UI, and you can take
over at any moment.

Everything runs on your machine. The language model is llama3.1:8b through
Ollama: no API key, nothing leaves the computer. The model only ever turns
your words into a request; tracks, tempos and transitions are chosen by
deterministic code, so every decision can be explained from the log.

```text
$ python -m djai play --ui --autostart

Now playing: Animals  128.0 BPM  ...
djai> something with more energy
Cued: 09_stepper (128.0 BPM)
djai> play levels next
Queued Levels (plays next).
djai> cut
cut.
```

## What it does

- **Mixes like a DJ.** Blends end where the outgoing track's outro starts.
  When both tracks have a real drop, the drops are lined up and the outgoing
  track plays whole through its build. Transitions are generated per pair, in
  an invisible or a showy style, and never repeat a shape within four mixes.
- **Hands over voices, not just faders.** With stems separated offline, a
  singer leaves at a breath or the end of a sung line, never mid-word, before
  the next one comes in, and two vocals never talk over each other. The
  bassline changes hands where the incoming track actually has one.
- **Keeps pitch while matching tempo** (Rubber Band key lock), lets the set's
  tempo travel from track to track with pitch-locked glides, and can shift a
  track by a semitone to make two keys agree.
- **Checks a blend before you hear it.** Each transition is rendered offline
  and compared with measurements of real DJ sets, then revised if it sags,
  muddies or clips.
- **Plans the night** with a persona (`default`, `guetta`, `hype`, `warmup`),
  routes around your song requests, and reacts when the room's energy drops.
  Slower sets get shorter blends (8 bars under 100 BPM, 16 under 118), as
  hip-hop and reggaeton are mixed.
- **Plays the gig, not just the crate.** Tag what the audio can't say (hit,
  anthem, explicit, era, genre block); a gig file sets tonight's crate,
  must-plays, do-not-plays and a clean mode; and one tap on **Floor** (full,
  thinning, empty) tells it how the room is doing.
- **Learns your taste** from "that worked" and "too early", in small bounded
  steps you can roll back.
- **Never goes silent.** The audio callback cannot be blocked by anything else
  in the program, panic commands skip every layer, and a fallback player takes
  over if the engine dies.

## Quick start

```bash
ollama pull llama3.1:8b
pip install -e ".[beats,keylock]"

python -m djai analyze ./tracks/        # offline: grids, key, structure, loudness
python -m djai stems                    # offline, GPU: drums/bass/vocals/other
python -m djai analyze ./tracks/        # again: reads the stems into the analysis
python -m djai preflight                # check everything before you play
python -m djai play --ui --autostart    # play, with the web UI
python -m djai play --ui --gig friday.json   # or play tonight's gig (docs/how-to.md)
```

Python 3.11 or newer. For GPU analysis and stems, install PyTorch with
torchaudio from PyTorch's CUDA index first. Key lock uses the Rubber Band
command-line tool, vendored for Windows under `djai/bin/rubberband/` (GPL);
elsewhere, put `rubberband` on your `PATH`. The `beats` extra adds the Beat
This! beat tracker and the `keylock` extra adds pylibrb for pitch-locked
glides; without them, analysis falls back to librosa and glides resample.

If Ollama is not running, everything still works: typed English falls back to
keyword matching, and every command at the prompt works without the model.

New here? The [tutorial](docs/tutorial-first-set.md) goes from a folder of
tracks to a playing set, step by step.

## Documentation

| Read this | For |
|---|---|
| [Tutorial: your first set](docs/tutorial-first-set.md) | install, analyse, play, steer, take over |
| [How-to guides](docs/how-to.md) | import grids, fix a grid, take a song request, take over and hand back, record, re-analyse, free the GPU, render one transition, pre-gig checks |
| [Commands reference](docs/reference-commands.md) | every subcommand and flag, every prompt command, the action language |
| [Configuration reference](docs/reference-configuration.md) | every environment variable, with defaults (generated from `djai/config.py`) |
| [How djai is built](docs/explanation-architecture.md) | the three layers, the real-time rules, scheduler bands, the feature bus, the supervisor, track analysis, where data lives |
| [How a transition is made](docs/explanation-transitions.md) | placement, generation, the energy floor, stems and vocal handoff, preview and critic |
| [Tempo and key](docs/explanation-tempo-and-key.md) | key lock, the travelling master tempo, rides and glides, the stretch cap, key tiers and key-shift |
| [Choosing, planning and learning](docs/explanation-planning-and-learning.md) | the selector, the set planner and personas, the closed loop, feedback |
| [Tuning against reference sets](docs/tuning.md) | how transition defaults were measured from real DJ sets |
| [Phrases and sections](docs/phrase-research.md) | what intros, verses, choruses, bridges, builds, drops and breakdowns are, how DJs and rekordbox tell them apart, and how djai finds them from the stems |
| [SPEC.md](SPEC.md) | what the system must do, section by section, and how each is checked |
| [PROGRESS.md](PROGRESS.md) | the first brief's phase reports and measurements |
| [BLOCKERS.md](BLOCKERS.md) | known limits, deferrals and open items |

## Known limits

The full list, with evidence, is in [BLOCKERS.md](BLOCKERS.md). The ones you
are most likely to meet:

- **Sections are heuristics.** With stems, each section is named as a DJ would
  (verse, chorus, bridge, build, drop, breakdown) from where the drums play,
  who sings, and which lines come back
  ([phrase research](docs/phrase-research.md)); none was checked against a
  person's marking, and a song that repeats its hook everywhere reads as all
  chorus. Without stems, sections are named by loudness alone, and "real"
  drops are found from the full mix's level.
- **Sung words are a manual batch.** A new track gets no transcribed words
  until `scratch/phase7b/transcribe.py` runs on it, and its handovers use the
  vocal stem's level alone until then. On the test crate, 8 of 101 tracks have
  words too unreliable to use (misread languages, vocal chops). The timing
  between the two singers is still being tuned.
- **Key accuracy is unmeasured.** Key comes from Krumhansl-Schmuckler
  profiles, which find the tonic reliably and sometimes confuse minor with its
  relative major (harmless on the Camelot wheel). No track in the test crate
  carried a key tag to check against.
- **Key lock needs a stretch first.** A whole-track stretch takes 14-20 s. A
  blend armed sooner gets its own bars stretched first, and a deck with
  neither ready resamples, which moves pitch.
- **Drift is measured against the grid, not the music.** A track whose own
  tempo wanders from its grid cannot be followed. Fix weak grids by hand or by
  importing them.
- **The callback is not strictly allocation-free.** `scipy.sosfilt` returns
  temporaries; nothing persists.
- **No MIDI and no live input.** The room microphone is planned but not wired.
- **Pick your output device deliberately.** `play` falls back across host APIs
  until one opens; run `python -m djai devices` and pass `--device`.

## Testing

The full suite is too large for one process on a 16 GB machine, so run it one
file at a time:

```bash
for f in tests/test_*.py; do python -m pytest -q "$f" || echo "FAILED: $f"; done
```

59 files, 1,536 tests at Phase 7b's sign-off (2026-10-08). The audio callback
is driven directly in tests rather than by PortAudio, so timing assertions are
deterministic and no sound card is needed; `tests/synth.py` renders synthetic
tracks with known tempo, key and structure.

## Layout

```text
djai/
  analysis.py        offline analysis and the JSON + npz cache
  beat_tracker.py    Beat This! grids and grid confidence
  understanding.py   mix points, uncertainty, embeddings
  stems.py           stem separation and the mixes decks play
  deck.py            playhead, key lock, LR4 EQ, filter, loops
  engine.py          the audio callback, two decks, master clock
  transition.py      transition shapes, generation, the energy floor
  scheduler.py       commands released on musical time, in bands
  telemetry.py       the feature bus out of the callback
  supervisor.py      validator, drift monitor, session log
  selector.py        next-track choice, tempo paths, tiers
  planner.py         set plans, personas, the narrative critic
  preview.py         render and measure a transition before it plays
  critic.py          distance from the reference sets
  revise.py          rules and the critic (model pass off)
  room.py            output proxies and the closed energy loop
  feedback.py        verdicts, preferences, versioned models
  intent.py          the only LLM call, to local Ollama
  actions.py         the action language (`act`)
  glue.py            gestures that mask an interrupt
  songs.py           fuzzy song lookup and suggestions
  setstate.py        crash-safe cue queue and set state
  fallback.py        the player of last resort and its watchdog
  library_import.py  Rekordbox and Serato import
  waveform.py        three-band waveforms for the UI
  ui_server.py       the web UI and its panic path
  cli.py             the prompt, the session, the subcommands
static/              the web UI page
tests/               one file per area; run file by file
docs/                the documentation above
```
