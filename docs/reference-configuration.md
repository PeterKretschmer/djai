# Configuration reference

Every setting below is an environment variable. All are optional; the default is
what `djai` uses when the variable is unset. Booleans take `1` or `0`. The source
of truth is `djai/config.py`, and this page is generated from it by
`scratch/phase7a/gen_config_ref.py`: if they ever disagree, the code wins.

Set one for a single run, in PowerShell:

```powershell
$env:OLLAMA_KEEP_ALIVE = "30m"; python -m djai play
```

or in bash:

```bash
OLLAMA_KEEP_ALIVE=30m python -m djai play
```

Related: [commands reference](reference-commands.md), [how-to guides](how-to.md).

## The local model (Ollama)

| Variable | Default | What it does |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where the local Ollama server is listening. Override with OLLAMA_BASE_URL. |
| `OLLAMA_MODEL` | `llama3.1:8b` | The local model used for intent parsing. Override with OLLAMA_MODEL. |
| `OLLAMA_TIMEOUT_S` | `8.0` | Hard ceiling on one inference request. Past this the fallback chain takes over -- a slow answer is worth less than a responsive prompt. |
| `OLLAMA_WARMUP_TIMEOUT_S` | `60.0` | The startup warmup gets far longer: a cold load of an 8B model off disk into VRAM is a multi-second stall, and it happens once. |
| `OLLAMA_KEEP_ALIVE` | `-1` | How long Ollama keeps the model in VRAM after a request (Phase 7a step 10). -1 is for good: a cold load of the 8B model costs about 49 s, and with a 30-minute timeout a quiet half hour mid-set paid it on the next command. Every request sends this; the model is unloaded explicitly instead -- when `play` ends and before the GPU batch jobs (`stems`, `analyze`). Override with OLLAMA_KEEP_ALIVE (e.g. "30m"). |

## Audio engine and output

| Variable | Default | What it does |
|---|---|---|
| `AUDIO_BLOCKSIZE` | `2048` | Frames per audio callback. 2048 at 44.1 kHz is ~46 ms of headroom per block, which is what lets the stream ride out the CPU and GPU spikes that local inference causes on the same machine. It is still well inside the 100 ms budget for a panic `cut`. Override with AUDIO_BLOCKSIZE. |
| `LIMITER_KNEE` | `0.9` | Master limiter. Gain reduction begins here and approaches the ceiling asymptotically, so the onset is gradual rather than a corner. Measured need: a beatmatched blend of two loudness-war masters peaks at 1.48, and the sources alone already exceed 1.0, so something has to give and it should not be a hard clip.  RAISED from 0.70 to 0.90 in Phase 1. With every track normalised to LOUDNESS_TARGET_LUFS the limiter is true-peak safety only. Measured before the change: a 30-minute offline set had it reducing gain on 38,071 of 38,759 blocks, 23,038 of them by more than 1 dB -- gain-riding, not protection. |
| `LIMITER_RELEASE_MS` | `150.0` | How fast the limiter lets go after a loud passage, in milliseconds. Long enough not to pump on every kick, short enough not to duck a whole phrase. |
| `LIMITER_SUBBLOCK` | `64` | Gain is recomputed every this many frames. 64 is ~1.5 ms: short enough that the gain envelope is smooth to the ear, long enough that the per-block cost stays trivial. Attack is instantaneous within a sub-block, which is what makes the ceiling a guarantee rather than a hope -- no lookahead, and so no added latency on a monitor path a DJ is cueing against. |
| `ECHO_MAX_SECONDS` | `2.0` | Longest echo the `echo_out` delay line has to hold, in seconds. The ring is allocated once at this size so no tempo ever needs a bigger one mid-set: a dotted eighth at 60 BPM is 0.75 s, and 2 s leaves room for the tail. |
| `LIMITER_LOG_REDUCTION_DB` | `1.0` | Limiter gain reduction beyond this many dB is logged. With loudness normalisation in place, it indicates a bug rather than a hot master. |
| `FEATURE_BUS_CAPACITY` | `512` | Rows of callback telemetry the feature bus keeps (SPEC §1). At a 512-frame block, 512 rows is about six seconds of history -- more than any consumer looks back, and preallocated once at construction. |
| `CUE_RING_BLOCKS` | `8` | Blocks of slack in the cue ring, when cue runs on its own device. The two streams have independent clocks, so the ring absorbs their drift; 8 blocks is ~371 ms at 2048 frames, far more than two sound cards diverge over a set, and pre-listen latency is set by how full the ring runs, not by its size. |

## Loudness

| Variable | Default | What it does |
|---|---|---|
| `LOUDNESS_TARGET_LUFS` | `-14.0` | Integrated loudness (BS.1770, LUFS) every track is normalised to at load. |
| `LOUDNESS_MAX_TRUE_PEAK_DBTP` | `-1.0` | No track is played so loud that its true peak passes this, in dBTP. Measured on the 96-track library: every track needs cutting to reach the target (median -6 dB), yet 14 would still peak above -1 dBTP there -- decoded MP3s overshoot -- so those are cut further and land somewhat under the target.  The peak capped is the higher of the file's true peak and its true peak as a deck plays it, through the three-band EQ at unity. That EQ is flat in level but rotates phase: a 20-minute run measured a track reaching 1.025 into the limiter while its file's true peak, after gain, was -2.6 dBTP. The crossovers had raised it 3.1 dB, and capping on the file alone let it through. |

## Transitions

| Variable | Default | What it does |
|---|---|---|
| `TRANSITION_BARS` | `24.0` | Length of a transition, in bars. 24 bars is ~45 s at 128 BPM.  Measured, not chosen: across 26 marked transitions in two professional sets, every single one ran longer than the 16 bars this used to be, the shortest being 22.4. The reference that transfers is the Peak Hour Tech House set -- 128.0 BPM against this crate's 127 median, same dance/pop family -- whose blends measure 25.68 bars (IQR 25.6-26.8). 24 is the nearest musical length.  The other set (Four Tet, long-form instrumental electronica) measures 37 bars; that one is real but does not transfer to vocal pop, where a longer blend means more of two vocals over each other. See docs/tuning.md. Override with TRANSITION_BARS. |
| `TRANSITION_DESIGN_WAIT_S` | `12.0` | How long the autopilot will hold off arming a transition while a design is still being written, in seconds.  Measured: llama3.1:8b answers in 1.1-3.7 s on this machine, and the autopilot ticks every 0.5 s -- so without a deliberate wait the design was never ready and every transition silently fell back to a preset. The lead window is around 105 s, so waiting a few seconds costs nothing; the wait is additionally cut short if the outgoing track is running out. |

## Tempo, stretch and key lock

| Variable | Default | What it does |
|---|---|---|
| `TEMPO_AMBIGUITY_RATIO` | `0.85` | A track is flagged for review when the grid at twice its detected tempo scores at least this fraction of the detected grid's onset agreement -- and twice the tempo is itself a tempo the detector searches. See :func:`djai.analysis.tempo_ambiguity` for why the second condition exists. |
| `TIME_STRETCH_ENABLED` | `1` | Match tempo by pitch-preserving time-stretch rather than by resampling. Resampling a track 6% moves it a measured 100 cents -- a full semitone -- which is fine in a prototype and not fine in a club. Set to 0 to fall back to resampling everywhere. |
| `MAX_STRETCH_RATIO` | `0.08` | Widest tempo change we will ask for, as a fraction. Beyond this the selector should never have offered the track, and the stretch is refused. |
| `STRETCH_DEADBAND` | `0.002` | Below this much tempo difference, stretching is not worth the CPU: 0.2% is under 4 cents, which is inaudible. |
| `WINDOW_RATE_TOLERANCE` | `0.006` | How far a deck's rate may sit from a one-rate window render (a stem mix rendered at the deck's tempo) before it leaves it. The supervisor bends the rate up to 0.5% to correct drift; the deck steps at rate/stretch, so a nudge plays as a nudge -- which a glide ramp cannot allow, but a flat window can. |
| `STRETCH_CACHE_SIZE` | `2` | How many stretched copies to keep. Each is a full decoded track -- measured at 72 MB for 3.6 minutes and 81 MB for four, at 44.1 kHz stereo float32 -- so this is a memory ceiling, not a hit-rate tuning knob: only the cued track and the live one are ever needed. Two, not four, since Phase 2: four could hold 323 MB of copies for no gain, on a 16 GB machine that also runs an 8B model and has had the OS kill processes for low memory. |
| `MASTER_GLIDE_BARS` | `16` | Bars the master beat clock takes to glide from the tempo a transition ended on to the incoming track's own BPM. The glide is scheduled as one pitch step per bar line, never a per-sample tempo change in the callback.  Without it the clock is pinned to whatever the night opened at: the incoming deck is matched to master before the hand-over, so the hand-over adopts `native * (master/native)` -- master again -- and every later track stays stretched back to the opener's tempo for the rest of the set. |
| `MASTER_TEMPO_LOCKED` | `0` | Hold the master clock wherever it is instead of gliding to each incoming track's tempo. Off by default: it is the fixed-tempo set some operators want, and it is the behaviour the glide exists to end. |
| `KEY_LOCK_DEFAULT` | `1` | Key lock: a deck plays at its original pitch whatever its tempo, using the stretched copy. Per deck, and ON when a deck starts; turning it off on one deck reverts that deck to resampling. Override the starting state with KEY_LOCK_DEFAULT. |
| `FILTER_KNOB_RESONANCE` | `0.3` | Resonance of each deck's filter knob when an operator turns it, 0.0-1.0. A designed transition carries its own `filter_resonance`. |

## Closed loop and the room

| Variable | Default | What it does |
|---|---|---|
| `CLOSED_LOOP_ENABLED` | `1` | The closed loop (SPEC §5): measure the master output and correct energy drops and spikes the playing track does not explain, through the Short band. See djai.room. |
| `ROOM_MIC_ENABLED` | `0` | An optional room microphone, off by default. It only ever adds a second, noisier reading of the room beside the master proxies; the closed loop never acts on it. No input device is opened by this program yet. |

## Recording

| Variable | Default | What it does |
|---|---|---|
| `RECORD_ENABLED` | `0` | Record the master output. OFF by default; opt in with `play --record`. Measured: nine sessions had taken 1.35 GB as 16-bit WAV (~635 MB/hour). Recordings are now FLAC -- lossless and smaller. A killed process leaves a FLAC recoverable up to its last fraction of a second (see SessionRecorder). |
| `RECORD_DIR` | `recordings` | Where session recordings land. One file per run, named for its start time. |
| `RECORD_RETENTION` | `5` | How many FLAC session recordings to keep. Starting a new one deletes the oldest beyond this. Only ``set_*.flac`` files count, so WAV recordings made before recordings were FLAC are never removed automatically: `python -m djai clean` lists them and deletes them only when the operator confirms. |
| `RECORD_RING_SECONDS` | `8.0` | Seconds of audio the recording ring holds. The writer thread only has to keep up on average; this is how long it may stall (a disk hiccup, a virus scanner) before frames are dropped from the FILE. Audio itself is never affected -- the callback overwrites the ring and moves on. |

## Fallback player

| Variable | Default | What it does |
|---|---|---|
| `FALLBACK_ENABLED` | `1` | Arm the fallback player. It exists for one job: never let the room hear silence because a Python-side thread died. |
| `FALLBACK_STALL_MS` | `400.0` | How long the callback may go without completing a block before the watchdog calls the engine dead. Must clear a normal block period with room for an OS scheduling hiccup: 46 ms per block at 2048, so 400 ms is ~9 blocks. |
| `FALLBACK_UNDERRUN_BURST` | `8` | Underruns inside one watchdog tick that count as "missing deadlines repeatedly". A single underrun is system noise; a burst is a dying stream. |
| `FALLBACK_WATCHDOG_HZ` | `20.0` | Watchdog polls per second. The acceptance bar is audible fallback within 500 ms, and the stall threshold already spends 400 ms of that, so the poll interval has to be small next to what is left. |

## Preflight

| Variable | Default | What it does |
|---|---|---|
| `PREFLIGHT_MIN_DISK_MB` | `3000` | Free disk preflight insists on, in MB. A session log is tiny; a recording is ~635 MB/hour, so this is roughly a four-hour night with room to spare. |
| `PREFLIGHT_MAX_DECODE_CHECKS` | `0` | How many cached tracks preflight fully decodes. Decoding a whole crate takes minutes; 0 means every track, which is the thorough pre-gig run. |

## Transition preview

| Variable | Default | What it does |
|---|---|---|
| `PREVIEW_ENABLED` | `1` | Whether to preview at all. Off makes every other setting here inert. |
| `PREVIEW_BUDGET_MS` | `8000.0` | Total wall-clock budget for one preview, in milliseconds, covering every render, measurement and revision. Exceeded means: stop, commit whatever parameters are current, and log a budget-exceeded event.  4000 ms buys one measured round on this machine. A render costs roughly 1.0-1.6 s per pass at the live blocksize (measured: 24 bars of audio, both decks, 28x realtime at blocksize 2048) and a round is two passes -- the mix, and deck B alone so the two can be told apart.  8000 ms buys the second round, which is what *verifies* a revision helped: a critic round measures 3.9-5.0 s, so at 4000 most previews ended in "budget" and kept the armed parameters, because an unverified search result is never committed. Measured over a 20-minute soak at 8000: 3 revised, 3 reverted, none out of budget, and the committed round's loudness dip fell from a median 4.80 dB to 2.86 dB. The preview runs on a worker thread off the pre-roll hook, so the cost is CPU during the lead, not audio-path time: two 25-minute soaks at this budget held 0 underruns and 0 dead air with a worst callback of 24-26 ms. |
| `PREVIEW_MS_PER_AUDIO_S` | `40.0` | What a preview round costs per second of audio in its window, in ms, before one has been measured: render plus measurement. The loop will not start a first render that this says cannot finish inside the budget. Measured on this machine at blocksize 2048: 0.8-1.2 s render and 0.55-0.85 s measurement for a 16-bar window plus 8 bars of context (~45 s), i.e. ~30-45 ms per second. |
| `PREVIEW_PRE_ROLL_S` | `30.0` | How far ahead of a transition's hand-off the preview is started, in seconds. The autopilot usually arms well before this, so in practice the preview starts as soon as the transition is armed; the horizon only matters for a transition armed with less lead than this. |
| `PREVIEW_COMMIT_MARGIN_S` | `1.0` | The preview's parameters are only swapped in while the hand-off is at least this far away. Closer than that, the armed transition stands untouched: a late change is a race with the scheduler, and losing it is worse than not making the change. |
| `PREVIEW_CONTEXT_BARS` | `4.0` | Bars rendered either side of the transition window, so the preview can see what the blend left behind as well as what it did. |
| `PREVIEW_LLM_REVISION` | `1` | Whether the optional single LLM revision pass runs. The rule-based pass is always authoritative and runs first; this only ever proposes. |
| `PREVIEW_LLM_TIMEOUT_S` | `2.0` | How long the LLM revision pass may take. It is given whatever is left of the budget, capped here, and a timeout simply means the rules' answer stands. |
| `PREVIEW_MAX_LOUDNESS_DIP_DB` | `3.0` | Short-term loudness may sag this far below the two sources' average before the crossfade curve is judged wrong. 3 dB is the point a dip stops reading as dynamics and starts reading as a mistake. |
| `PREVIEW_MAX_LOW_OVERLAP_BARS` | `2.0` | Bars in which both decks carry significant sub-200 Hz energy. Above this the bass swap is not doing its job. |
| `PREVIEW_MAX_SPECTRAL_CLASH` | `0.6` | Correlation of the two decks' 200 Hz - 2 kHz spectra during the overlap, above which the midrange is muddy. |
| `PREVIEW_MAX_PEAK_DBFS` | `-1.0` | Master peak ceiling for the rendered window, in dBFS. |
| `PREVIEW_MIN_PHASE_COHERENCE` | `0.5` | Cross-correlation of the two decks' beat positions, below which the grids do not agree. That is a grid fault, not a transition fault, so it forces a cut rather than a revision. |
| `PREVIEW_BAND_PRESENT_FRAC` | `0.18` | A deck's band energy counts as "present" above this fraction of its own peak in the window. Relative, so a quiet breakdown is not read as silence. |
