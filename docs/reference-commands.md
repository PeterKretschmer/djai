# Commands reference

Everything you can type: the `python -m djai` subcommands, and the commands of
the `djai>` prompt that `play` opens. For a first walkthrough see the
[tutorial](tutorial-first-set.md); for specific jobs see the
[how-to guides](how-to.md). Settings are in the
[configuration reference](reference-configuration.md).

## Subcommands

Run as `python -m djai <subcommand> [options]`. `--cache` defaults to `./cache`
and `--logs` to `./logs` everywhere they appear.

### `analyze <folder>`

Analyse every audio file under `folder` (recursively) into the cache: beat grid,
downbeats, key, loudness, structure, vocals, mix points. Offline, and never
during a set. Already-cached tracks are skipped; an entry from an older cache
schema is re-analysed, keeping a manually corrected or imported grid, its hot
cues and a corrected structure.

| Option | Effect |
|---|---|
| `--force` | re-analyse even if cached (corrections are still kept) |
| `--tracker {auto,beat_this,librosa}` | beat tracker: Beat This! when installed (`auto`), required (`beat_this`), or the original librosa detector |
| `--cache CACHE` | cache folder |

It unloads the Ollama model first, to give the GPU to the beat tracker.

### `stems`

Separate every cached track into drums, bass, vocals and other (HDemucs), into
`cache/stems/`. Offline, GPU. Needed for vocal handoffs and short acapellas.
Run `analyze` again afterwards: it reads the stems into the analysis (vocal
bars, vocal cues, bass per bar) for tracks already in the cache.

| Option | Effect |
|---|---|
| `--force` | re-separate even if cached |
| `--only TITLE` | only tracks whose title contains this |
| `--cache CACHE` | cache folder |

It unloads the Ollama model first.

### `play`

Start the engine and the `djai>` prompt. Without `--autostart` both decks start
empty. Open the set by asking for a song (`play <song>` or `cue <song>`), or in
the web UI drag a track from the library onto a deck and press its PLAY.

| Option | Effect |
|---|---|
| `--device DEVICE` | output device index (see `devices`) |
| `--blocksize BLOCKSIZE` | frames per audio callback (default from `AUDIO_BLOCKSIZE`) |
| `--ui` | also serve the web UI; the prompt stays live |
| `--ui-host`, `--ui-port` | where the UI listens (default `127.0.0.1:8765`) |
| `--cue-device CUE_DEVICE` | a second output device for pre-listen |
| `--cue-channels LO,HI` | pre-listen on this 1-based channel pair of the master device, e.g. `3,4` |
| `--no-llm` | never call Ollama; keyword matching only |
| `--record` | record the master output to FLAC (off by default) |
| `--no-record` | never record, even if `RECORD_ENABLED` is set |
| `--record-dir RECORD_DIR` | where recordings go |
| `--no-fallback` | do not arm the fallback player (not recommended in a club) |
| `--autostart` | pick a track and start playing at launch |
| `--gig FILE` | tonight's gig file: the crate the autopilot chooses from, must-play, do-not-play, clean (see [Prepare a gig](how-to.md#prepare-a-gig)). A file that will not load stops `play` with exit code 2 |
| `--cache`, `--logs` | cache and log folders |

When the set ends, `play` unloads the model from the GPU (unless `--no-llm`).

### `preflight`

Check everything a set needs before the doors open: audio device, cache,
grids (quarantining weak ones; a weak grid corrected by hand is a warning, not
a failure), decodable files, disk space, free memory (a warning only), the
model.

| Option | Effect |
|---|---|
| `--no-llm` | do not require Ollama (the set will run rule-based) |
| `--record` / `--no-record` | also check, or skip, space for a recording |
| `--record-dir RECORD_DIR` | where a recording would go |
| `--decode-limit N` | decode only the first N tracks (`0` = all) |
| `-v`, `--verbose` | print decode progress |
| `--blocksize`, `--cache`, `--logs` | as for `play` |

### `import {rekordbox,serato} <path>`

Import beat grids, keys, hot cues and playlists from a Rekordbox XML export,
or a `_Serato_` folder or `.crate` file. An imported grid is marked as corrected
by a person, and an imported key as imported, so analysis never replaces
either.

| Option | Effect |
|---|---|
| `--root ROOT` | Serato: where its relative track paths start (default: the `_Serato_` folder's drive) |
| `--relocate OLD=NEW` | rewrite a path prefix for a library that has moved (repeatable) |
| `--no-analyze` | only update tracks already in the cache |
| `--cache CACHE` | cache folder |

### `score {rekordbox,serato} <path>`

Score djai's analysis against another program's, read-only. For every track in
the export that djai has analysed: the key (exact, and Camelot-compatible), the
BPM (within 0.1; double, half, 3:2, 2:3, 4:3 and 3:4 readings counted as their
own errors) and the first downbeat (within 20 ms of one of djai's downbeats).
Values the cache already imported from that reference are skipped, so run
`score` before `import`. Takes `--cache`, `--root` and `--relocate` as `import`
does.

### `annotate <folder>`

Compare analysed structure (sections, vocal bars) with your own per-track
annotation `.json` files and report agreement, disagreements included.

| Option | Effect |
|---|---|
| `--apply` | after reporting, record the annotations as manual corrections |
| `--report REPORT` | also write the full report as JSON |
| `--cache CACHE` | cache folder |

### `render <track_a> <track_b>`

Render one A to B transition offline, faster than real time, for inspection.
Tracks are named by cache id, title, or a part of the title.

| Option | Effect |
|---|---|
| `--style STYLE` | one of `bass_swap`, `cut`, `echo_out`, `filter_sweep`, `loop_roll_out`, `drop_swap`, `beat_repeat_in`, `backspin`, `double_drop`, `reverb_out`, `brake`, `noise_riser`, `filter_echo`, or `all` for one render per style |
| `--bars BARS` | transition length in bars |
| `--out OUT` | output path stem |
| `--keep-renders` | keep the files in `renders/` (default: removed on exit) |
| `--no-key-lock` | resample deck B to tempo instead of stretching it at original pitch |
| `--blocksize`, `--cache` | as above |

### `reference <sets> <markers>`

Measure the transitions in recorded DJ sets you supply, from a markers `.txt`
file (or a folder of them, one per set). Writes `reference_profile.json`
(`--out` to change). See [tuning.md](tuning.md).

### `clean`

Report reclaimable disk space (old recordings, rotated logs, renders, stale
cache sidecars, stems of tracks no longer in the cache, and stretch temp files
in `cache/_stretch` that an interrupted run left behind, once an hour old) and
delete it only on confirmation. Options: `--cache`,
`--logs`, `--record-dir`, `--renders`.

### `tag [<song> [<tags>...]]`

Tag a song with what the audio cannot say (see [Tag your tracks](how-to.md#tag-your-tracks)):
`hit`, `anthem`, `explicit` (`clean` clears it), `era=<era>`, `block=<genre>`,
`rating=<0-5>`. `-hit` clears one tag, `clear` clears them all. A song alone
shows its tags; no song lists every tagged one. Option: `--cache`.

### `gig <file>`

Read a gig file against the crate, read-only: what each line resolved to, how
many tracks the autopilot will choose from, and anything that matched no track
or more than one (exit code 1 if so, 2 if the file will not load). See
[Prepare a gig](how-to.md#prepare-a-gig). Option: `--cache`.

### `devices`

List usable audio output devices with their indices, for `--device` and
`--cue-device`.

## The `djai>` prompt

Anything that is not a command below is sent to the local model, which turns it
into one action. If the model is slow or down, keyword matching answers instead,
and the commands below keep working: none of them needs the model.

### Panic (immediate, never sent to the model)

| Command | Effect |
|---|---|
| `cut` | cut to silence on the master |
| `killbass` | kill the bass on both decks |
| `stop` (also `quit`, `exit`) | stop both decks and end the set |
| `state` / `status` | print the current state |
| `help` / `?` | the command summary |

### Taking over and handing back

| Command | Effect |
|---|---|
| `freeze` / `hold` | take over from the autopilot |
| `resume` / `unfreeze` | hand it back |
| `go` / `now` | blend into the cued track at the next phrase |
| `cancel` | cancel the transition in progress |
| `mode autonomous` / `mode assisted` | autonomous: it cues and blends on its own. Assisted (co-pilot, also `copilot`): it proposes, you say `go`, and at the last call it blends anyway |
| `mc on` / `mc off` (also `mic`) | dip the music 12 dB for the mic, and hold the blend |
| `explain` / `why` | the last decisions, read back from the log |

Every loop, roll, jump, pitch and sync below holds the automation; `resume` hands it back.

### Choosing what plays

| Command | Effect |
|---|---|
| `suggest [n]` | the n best next tracks (default 5), each with its reasons: BPM gap and stretch, Camelot relation, energy delta, similarity, mix-point quality, tier |
| `cue <song> [next\|now\|after N]` | look a song up by fuzzy title/artist match and queue it: next, now (at the next 4-bar point), or after N tracks. Several close matches list candidates; no match says so |
| `play <song> [next\|now\|after N]` | the same request in plain words (also `queue`, `cue up`, `put on`), parsed in code without the model. With both decks empty, `play <song>` or `cue <song>` (next or now) opens the set on it; `after N` still queues |
| `queue` | show the cue queue |
| `queue remove <n>` / `queue move <from> <to>` | edit the queue |
| `bridge tempo` / `bridge track` | answer a cue that needs a bridge because its tempo is past the stretch cap: `tempo`: deck A echoes out and the song comes in at its own tempo; `track`: a bridging track inside the cap plays first |
| `force <track>` | pin the next track, overriding the selector |
| `plan [minutes]` | (re)plan the set, optionally for this many minutes (10-480) |
| `persona [name]` | show or set the set persona: `default`, `guetta`, `hype`, `warmup` |
| `phase <warmup\|build\|peak\|cooldown\|auto>` | the set arc |
| `phase <name> for <minutes>` | the arc for that long (1-240 min), then back to the phase before it: "build for 20 minutes" |
| `tempo` | say how the set's tempo is moving (its mode, shown in the booth's status bar too) |
| `tempo ride` / `tempo off` | the default: after each hand-over the clock glides to the new track's own tempo |
| `tempo hold` | keep the set at the tempo it is at: every track is matched to it; one more than 8% away plays at its own tempo and becomes the new held one |
| `tempo home <bpm>` / `tempo <bpm>` | steer the set toward a BPM (60-200) a track at a time |
| `tempo curve [<from>] <to> <minutes>` | move the target from `<from>` (default: where the set is) to `<to>` over 1-600 minutes, then hold it there as a home target |
| `harmonic strict\|boost\|free\|auto` | key rules for the picks. `strict` keeps it in key (same, relative, adjacent, or a one-semitone key-shift; falls back rather than strand the set). `boost` takes one Camelot energy-boost move (+2 or +7, same letter) for the next track, then the previous mode. `free` ignores key. `auto` is the usual tiers |
| `key <+-1\|+-2>` / `key 0` / `key reset` | key shift for the next incoming track (key-locked deck, keylock extra); `0` suppresses the automatic clash shift once; `reset` hands it back to the rule |
| `floor full\|thinning\|empty\|clear` | your word on the dance floor (also `packed`, `dying`, `dead`), the same as the booth's Floor buttons. Steers the picks for `CROWD_FRESH_MINUTES`: `full` holds the genre block, `thinning` reaches for familiar songs a step up, `empty` switches it up and re-picks a cued track. See [the how-to](how-to.md#tell-djai-how-the-floor-is) |
| `tag <song> <tags>` / `tags [song]` | set a song's tags (`hit`, `anthem`, `explicit`, `clean`, `era=`, `block=`, `rating=`, `-hit`, `clear`; a colon separates a title ending in a tag word), show one song's, or list all |
| `gig` / `gig load <file>` / `gig off` | show, load or clear tonight's gig |
| `gig must\|never\|allow <song>` | edit tonight's must-play and do-not-play lists without a file |

### Transitions

| Command | Effect |
|---|---|
| `style <name\|auto>` | the style for the next blend (the 13 render styles above, or `auto`) |
| `transitions invisible\|showy\|auto` | the transition mode |
| `act <request>` / `act {json}` | run an action-language plan (see below) |

### Decks and performance

| Command | Effect |
|---|---|
| `loop [a\|b] in\|out\|exit\|halve\|double\|<beats>` | loops; exit keeps phase (slip) |
| `roll [a\|b] <1/8..4>\|off` | loop roll, in bars |
| `jump [a\|b] <±1\|4\|8\|16>` | beat jump, in bars |
| `pitch [a\|b] <±pct>\|reset` | pitch fader, ±8% |
| `sync [a\|b]` | match tempo and phase to the master |
| `quantize on\|off` | snap loops and jumps to the beat grid (default on) |
| `keylock [a\|b] on\|off` | original pitch at any tempo (on), or resample (off) |
| `filter [a\|b] <-1..1> [res <0..1>]` / `filter off` | filter knob: -1 low-pass, 0 off, 1 high-pass |
| `hotcue <n>` / `hotcue set <n>` / `hotcue clear <n>` | jump to, store, or clear a marker |
| `cue a` / `cue b` / `cue off` | route a deck to the pre-listen output |
| `volume <dB>` / `volume up\|down` / `volume 0` | the master level, in dB under full, on the next beat; `up`/`down` move 3 dB. Full (0 dB) is the ceiling: asking past it is refused. The MC dip and glue gestures return to this level |
| `grid [a\|b] halve\|double\|nudge <ms>\|tap\|downbeat <seconds>` | correct a beat grid; the fix is saved and survives re-analysis |

### Feedback and learning

| Command | Effect |
|---|---|
| `that worked`, `that didn't work`, `too early`, `too late`, `more like this`, `less like this` | your word on what just happened, recorded as a labelled event (matched on the whole line, before the model) |
| `feedback <worked\|didnt\|too_early\|too_late\|more_like_this\|less_like_this>` | the same, by name |
| `model` / `model learn` / `model rollback [v]` / `model versions` | show, train, roll back, or list the learned preference model |

## The action language (`act`)

A plan is `{"intent": str, "strategy": name, "actions": [...]}`. Give either a
strategy, which is expanded into actions, or explicit actions. Every plan is
validated against a strict schema, repaired or rejected if it is dangerous, and
then every compiled command still passes the supervisor. A plan that fails
anywhere is reported and never half-applied.

- **Strategies:** `lift`, `calm`, `tension`, `breathe`, `stutter`, `rewind`,
  `next_now`, `echo_out`, `cut_next`, `cancel`, `harder_next`, `none`.
- **Action kinds** (up to 12 per plan): `cue`, `fader`, `eq`, `filter`, `loop`,
  `roll`, `beat_jump`, `pitch`, `fx`, `dynamics`, `transition`.
- **Decks:** `live`, `incoming`, `a`, `b`. **Shapes:** `linear`, `ease_in`,
  `ease_out`, `s_curve`.
- **Anchors** (`start`): `next_beat`, `next_bar`, `next_4_bars`, `next_8_bars`.
  Nothing starts "now"; every action places itself with `at_bar` from the
  shared anchor.

`act <plain request>` asks the model to choose a strategy; `act {json}` runs the
JSON as given. Plain sentences at the prompt go through the intent layer, whose
model chooses one of: `next_track`, `cue_track`, `skip_queued`, `set_energy`,
`set_phase` (with optional `minutes`), `set_transition_style`, `set_harmonic`,
`set_volume`, `set_tempo`, `set_persona`, `hold_blend`, `describe_state`,
`none`. So "keep it in key", "give it a key lift", "turn it down a bit", "take
it up to 128", "mix like James Hype" and "build the energy for 20 minutes" all
work in plain words, and through keyword matching when the model is down.

## The web UI (`play --ui`)

Served at `http://127.0.0.1:8765` by default. It shows live set state, energy
history, master BPM and per-deck stretch, the upcoming plan, suggestions, the
cue queue, waveforms and confidence, and takes the same overrides as the prompt.
Panic (`/panic/{action}`) and overrides (`/override/{action}`) are plain POSTs,
never routed through the model or the WebSocket.
