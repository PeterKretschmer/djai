# Tutorial: your first set

This walks you from a folder of tracks to a set that mixes itself, and shows
you how to steer it. It takes about an hour, most of it waiting for analysis.
You need Windows, macOS or Linux with Python 3.11 or newer; a CUDA GPU makes
analysis and stem separation much faster but is not required.

## 1. Install

Install [Ollama](https://ollama.com/download), then pull the model and check
the server is up:

```bash
ollama pull llama3.1:8b
ollama list                              # llama3.1:8b should be listed
```

Install djai from the project folder, with the beat tracker and the
pitch-locked glides:

```bash
pip install -e ".[beats,keylock]"
```

For the GPU, install PyTorch (with torchaudio, which stem separation uses)
from PyTorch's CUDA index first, for example
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130`.

Key lock uses the Rubber Band command-line tool. It is included for Windows;
elsewhere, install `rubberband` so it is on your `PATH`.

## 2. Analyse your tracks

Put your music in a folder, say `./tracks/`. Then:

```bash
python -m djai analyze ./tracks/
```

For every track this measures the tempo and beat grid, the downbeats, the key,
loudness, the sections (intro, build, drop, breakdown, outro), where the
vocals are, and how intense it is. Results go to `./cache/`. It takes a few
minutes per ten tracks with a GPU, longer without, and can be stopped and
re-run: finished tracks are skipped.

If you already have grids you trust in Rekordbox or Serato, import them now so
they win over the analysis: see
[how-to.md](how-to.md#import-grids-and-cues-from-rekordbox-or-serato).

## 3. Separate the stems

```bash
python -m djai stems
python -m djai analyze ./tracks/
```

This splits every analysed track into drums, bass, vocals and other, so
transitions can hand one singer to the next instead of letting two voices
clash. It takes about 11 s a track on a GPU. The second `analyze` is quick:
it skips what is already measured and reads the new stems in (where each
track sings, its hook, and where its bassline is). You can skip this step and
come back later; transitions then work on EQ alone.

## 4. Check before you play

```bash
python -m djai preflight
python -m djai devices
```

Preflight opens the audio device, checks every track decodes, and lists any
track whose beat grid is too weak to trust. Those are left out of automatic
picks until you fix them ([how-to](how-to.md#fix-a-beat-grid)); you can still
play them by hand. `devices` lists your outputs; note the number of the one
you want.

## 5. Start the set

```bash
python -m djai play --device 3 --ui --autostart
```

Use your own device number. `--autostart` picks an opening track and starts
it. `--ui` also opens the web interface: the terminal prints its address
(`http://127.0.0.1:8765` by default), so open it in a browser.

You should hear music, and see something like:

```text
Now playing: Animals  128.0 BPM  ...
djai>
```

From here djai is a DJ on its own. As each track nears its end it picks the
next one, matches its tempo and key, designs a transition and blends it in.
Leave it for a few minutes and listen to one blend happen.

Without `--autostart` the decks start empty. Open the set on a song of your
choice by typing `play <song>` at the prompt, or in the web UI press Queue
on a track in the library.

## 6. Steer it

Type at the `djai>` prompt. Plain English goes to the local model:

```text
djai> something with more energy
djai> keep it chill for a while
```

A request does not change the music mid-phrase. It is queued to the next
phrase line, so it lands on the beat like a DJ's move would.

Ask for a song by name:

```text
djai> play levels next
```

See what fits next, with the reasons:

```text
djai> suggest
```

Set the shape of the night:

```text
djai> persona warmup
djai> phase peak
djai> tempo 126
```

`persona` sets the energy arc and how showy transitions are; `phase` sets
where in the arc you are; `tempo` walks the set toward a BPM over several
tracks.

Tell it how a transition went, so it learns your taste:

```text
djai> that worked
djai> too early
```

## 7. Take over, then hand back

```text
djai> freeze
```

The autopilot stops making moves; the music keeps playing. In the UI, Take
over A or B gives you that deck's play, cue and level. At the prompt you also
have `loop a 4`, `pitch b +1` and `filter a -0.5`. The mixer in the middle of
the UI shows each deck's EQ, filter, fader and level, whoever is moving them.
Then:

```text
djai> resume
```

If something goes wrong, `cut` silences the master at once, `killbass` drops
the low end on both decks, and `stop` ends the set. None of them waits for the
model.

## 8. End the set

```text
djai> stop
```

djai prints how long it played, any audio underruns and any supervisor
interventions, and unloads the model from the GPU. Every decision it made is in
`logs/session_<timestamp>.jsonl`.

## Next

- [how-to.md](how-to.md): fix a grid, take requests, record a set.
- [reference-commands.md](reference-commands.md): every command.
- [explanation-transitions.md](explanation-transitions.md): why a blend sounds
  the way it does.
