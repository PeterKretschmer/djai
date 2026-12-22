# How-to guides

Short recipes for specific jobs. Each assumes djai is installed and your tracks
are analysed; if not, start with the [tutorial](tutorial-first-set.md). Every
command is listed in full in the [commands reference](reference-commands.md).

- [Import grids and cues from Rekordbox or Serato](#import-grids-and-cues-from-rekordbox-or-serato)
- [Fix a beat grid](#fix-a-beat-grid)
- [Take a song request](#take-a-song-request)
- [Take over, and hand back](#take-over-and-hand-back)
- [Record a set](#record-a-set)
- [Re-analyse after an update](#re-analyse-after-an-update)
- [Free the GPU](#free-the-gpu)
- [Inspect one transition offline](#inspect-one-transition-offline)
- [Tag your tracks](#tag-your-tracks)
- [Prepare a gig](#prepare-a-gig)
- [Tell djai how the floor is](#tell-djai-how-the-floor-is)
- [Check everything before a gig](#check-everything-before-a-gig)

## Import grids and cues from Rekordbox or Serato

If your tracks already have grids you trust in another program, import them.
An imported grid is marked as made by a person, so analysis never replaces it.

**Rekordbox:** export the collection (File > Export Collection in xml format),
then:

```bash
python -m djai import rekordbox rekordbox.xml
```

**Serato:** point at the `_Serato_` folder, or one `.crate` file:

```bash
python -m djai import serato "E:/_Serato_"
```

Serato's track paths are relative to the drive the `_Serato_` folder is on. If
the music is elsewhere, add `--root D:/`. If the library has moved since it was
exported, rewrite the path prefix (repeat for several):

```bash
python -m djai import rekordbox lib.xml --relocate "D:/Music=E:/Music"
```

Every file gets one line: imported, updated, missing, not analysed or failed.
Tracks not yet in the cache are analysed on the imported grid; add
`--no-analyze` to only update tracks already cached.

What comes across: the grid (Rekordbox's first `TEMPO` marker; Serato's
BeatGrid tag), the key (Rekordbox's `Tonality`; Serato's `TKEY` tag, written
when Serato analyses a file; Camelot, Open Key or key names are all read and
stored as Camelot), hot cues and loops in slots 0-7 (a cue named "Drop" becomes
a drop marker), and playlists, into `cache/library/playlists.json`. Rekordbox
memory cues are counted and skipped. Serato grids and cues are read from MP3s
only.

## Fix a beat grid

A wrong grid makes every blend with that track drift. Preflight lists weak
grids, and the UI's library marks a track for REVIEW when its tempo may be
half or double the truth.

During `play`, load the track on a deck, then at the prompt (deck `a` or `b`,
or leave it out for the playing deck):

| Problem | Fix |
|---|---|
| The tempo reads twice as fast | `grid a halve` |
| The tempo reads half as fast | `grid a double` |
| Beats sit early or late against the kicks | `grid a nudge 12` (milliseconds, + or -) |
| The tempo is just wrong | `grid a tap`, typed on the beat 8 or more times |
| Bar 1 is on the wrong beat | `grid a downbeat 1.506` (the time of the first downbeat, in seconds) |

In the web UI, the deck's grid buttons do the same, and the bar-1 handle on the
waveform can be dragged at any zoom.

A fix is saved to the cache at once, marks the grid as corrected by a person,
and survives every later `analyze`, including `--force`. A tempo change is
refused while that deck is in a blend.

A track whose grid is weak and uncorrected is **quarantined**: the autopilot
will not pick it, but you can still cue it by hand. Fixing the grid releases it.
If the detector still disagrees with your fix, preflight names the track in a
warning rather than a failure: it stays trusted and selectable, but is worth
one listen.

## Take a song request

```text
djai> cue levels
```

djai finds the song by fuzzy matching on title and artist, so typos, a missing
"feat." and remix tags are fine. One clear match is queued; several close ones
are listed for you to pick from; no match says so. It never guesses.

Where it goes:

- `cue levels` (or `cue levels next`): plays next.
- `cue levels after 2`: plays after two more tracks.
- `cue levels now`: comes in at the next 4-bar line.

Plain English works too ("can you play Levels after this one"): the model
extracts the song name, and the same lookup finds it.

`queue` shows the queue; `queue move 3 1` and `queue remove 2` edit it. Cued
tracks override autonomous selection, in queue order, and the set plan is
re-made around them. The queue survives a crash.

If the song's tempo is too far from what is playing (past the 8% stretch cap,
even counting half or double time), it stays queued, marked as needing a
bridge. Answer with `bridge tempo` (the playing track echoes out and the song
comes in at its own tempo) or `bridge track` (djai puts a track that bridges
the gap first).

To see what fits before taking a request, `suggest` lists the best next
tracks with every reason: tempo gap and stretch, key relation, energy change,
similarity, mix-point quality.

## Take over, and hand back

| You want to | Type |
|---|---|
| Stop the autopilot from doing anything | `freeze` (or `hold`) |
| Give control back | `resume` |
| Approve each blend yourself | `mode assisted`: it proposes, you say `go`; at the last moment it blends anyway, so the set never runs dry |
| Let it run on its own again | `mode autonomous` |
| Blend into the cued track at the next phrase | `go` |
| Back out of a blend in progress | `cancel` |
| Talk on the mic | `mc on` (music dips 12 dB and the blend waits), then `mc off` |
| Know why it did that | `explain` |

Using a performance control (loop, roll, jump, pitch, sync) also
holds the automation, and the UI shows HELD until you `resume`. A control on a
deck that is part of a running blend is refused and logged, because the blend
is driving that deck.

For an emergency, `cut` (silence), `killbass` and `stop` skip everything and
go straight to the engine. In the UI they are the panic buttons.

## Record a set

Recording is off by default. To record one session:

```bash
python -m djai play --record
```

The master output is written as FLAC to `recordings/` (`--record-dir` to
change). To record every session without the flag, set `RECORD_ENABLED=1`.
Starting a recording deletes the oldest beyond `RECORD_RETENTION` (5). A
recording is about 635 MB an hour; preflight checks there is room
(`preflight --record`).

## Re-analyse after an update

When a new version changes the cache schema, older entries are stale. Run:

```bash
python -m djai analyze ./tracks/
```

Up-to-date entries are skipped; stale ones are re-analysed. A manually
corrected or imported grid, its hot cues and a corrected structure are carried
over from the old entry. `--force` re-analyses everything, still keeping those
corrections.

Analysis is slow (the 105-track crate takes about 45 minutes) and resumable:
if it is stopped, run it again and it continues. On a machine with little
memory, run it in the foreground.

After re-analysing, re-run `python -m djai stems` only if the audio files
changed; stems are keyed by file content, not by the analysis.

The same command also brings sections up to date. Every track with stems gets
its sections re-found from the stems and words (verse, chorus, bridge, build,
drop, breakdown: see [phrase research](phrase-research.md)), in a couple of
seconds a track, without re-measuring anything else. It prints one `sections`
line per track it changes. A structure you corrected by hand is left alone.

## Free the GPU

The language model stays loaded in VRAM for the whole set
(`OLLAMA_KEEP_ALIVE=-1`), because a cold load costs about 49 s on the next
command. djai unloads it by itself when `play` ends, and before `stems` or
`analyze` start. To check or free it by hand:

```bash
ollama ps            # what is loaded, and whether it is on the GPU
ollama stop llama3.1:8b
```

To let it unload after an idle spell instead, set a duration:

```powershell
$env:OLLAMA_KEEP_ALIVE = "30m"; python -m djai play
```

## Inspect one transition offline

To hear or measure a blend without playing a set:

```bash
python -m djai render "Animals" "Levels" --keep-renders
python -m djai render "Animals" "Levels" --style all --keep-renders
```

Tracks are named by title or part of a title. Each render writes the mix and
two gzipped CSVs: what the automation applied per audio block, and both decks'
beats. It is the same engine code that plays live. Without `--keep-renders` or
`--out`, renders are deleted on exit.

## Tag your tracks

The audio says how a track sounds, not what it is to a crowd. Tags say that:

| Tag | What it does to the picks |
|---|---|
| `hit` | The room knows it: a small lift, larger when the floor is thinning or empty. |
| `anthem` | One of the night's big moments: held back until the set peaks, then strongly preferred. An opener never reaches a peak, so it never plays them. |
| `explicit` | Not chosen on a clean night (`"clean": true` in the gig file). `clean` clears it. |
| `block=reggaeton` | The genre block: the next pick leans to the same block, so a run of reggaeton or hip-hop holds together until something better breaks it. |
| `era=2000s` | The same, more gently, for throwbacks. |
| `rating=0-5` | Familiarity for songs that are not quite hits. |

```bash
python -m djai tag gasolina hit block=reggaeton era=2000s
python -m djai tag levels anthem
python -m djai tag                       # list every tagged song
```

At the prompt, `tag <song> <tags>` does the same mid-set, and `tags` lists
them. `-hit` clears one tag, `clear` clears all, and a colon separates a title
that ends in a tag word (`tag hit the road: anthem`). Tags live in
`<cache>/library/tags.json`, so a re-analysis keeps them.

A Rekordbox import seeds tags from each track's Genre, Year and Rating. It
never overwrites a tag you set by hand. ID3 tags from downloads are not read:
their genre is usually "Music" and their year the download's.

Tags never override tempo or key. A tagged track climbs among the tracks that
mix as well as it does; it does not jump a better-matched one.

## Prepare a gig

A gig file says what tonight allows. Every key is optional:

```json
{
  "name": "Friday main room",
  "playlist": "Friday",
  "crate": ["Gasolina", "Levels"],
  "must_play": ["Mr. Brightside"],
  "do_not_play": ["Macarena"],
  "clean": false
}
```

- `playlist` (one name or a list) and `crate` (songs) together are the tracks
  the autopilot may choose from. Playlists come from `djai import`. With
  neither, the whole crate is allowed.
- `must_play` songs join the crate and earn more as the night runs out: twice
  as much at the end as at the start.
- `do_not_play` always wins.
- `clean: true` keeps tracks tagged `explicit` out of the autopilot's picks.

Songs are named as at the prompt (fuzzy title and artist). Check a file first:

```bash
python -m djai gig friday.json
```

It lists what each line resolved to and anything that matched no track or more
than one, and exits non-zero if something did not resolve. Then play with it:

```bash
python -m djai play --ui --gig friday.json
```

The gig only limits the *autopilot*. A song you ask for still plays; the reply
warns you when the gig would not have chosen it. At the prompt: `gig` shows
it, `gig load <file>` and `gig off` swap it, and `gig must <song>`,
`gig never <song>` and `gig allow <song>` edit tonight's lists without a file.

## Tell djai how the floor is

djai measures what it plays, not who is dancing. You tell it, in one tap: the
**Floor** buttons in the booth's status strip, or at the prompt:

```text
djai> floor thinning
```

| Reading | What changes |
|---|---|
| `full` | Keep doing what works: the genre block holds twice as strongly, no energy push. |
| `thinning` | Familiar songs count double, and the next pick leans one step up in energy. |
| `empty` | Familiar songs count triple, the genre block stops holding, the next pick leans harder up, mixes get one step bolder, and a cued track is re-chosen if its blend is not armed yet. |

A reading steers for `CROWD_FRESH_MINUTES` (10 by default) and then expires,
because a floor changes. `floor clear`, or pressing the lit button again,
clears it sooner. `state` shows the reading and the minutes it has left.

## Check everything before a gig

```bash
python -m djai preflight
```

It opens the audio device, checks the cache, quarantines weak grids, decodes
every track (`--decode-limit 20` for a quick run), checks disk space and checks
the model. Every problem is named with the track's path. If you will play
without the model, add `--no-llm`.

The `quality` check names every lossy file below `PREFLIGHT_MIN_BITRATE_KBPS`
(256 by default). It is a warning, not a failure, but take it seriously: a
club system shows 128 kbps damage that laptop speakers hide, and the stems and
the key-lock stretch make it worse. Replace those files with 320 kbps or
lossless copies, ideally extended or DJ-intro edits.

The `memory` check warns when less than `PREFLIGHT_MIN_FREE_MEMORY_MB` (8000 by
default) is free. `play` gives the same warning as it starts. Close other large
programs first: a set that began with about 7,200 MB free froze several times.

Then `python -m djai devices` to confirm the output device, and pass it to
`play --device N` so the set does not land on a different one.
