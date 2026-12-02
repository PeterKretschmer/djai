# djai: progress through the professional-grade brief

This file is the resume point if context runs out. It is updated at the end of every phase.

## djai-perform run (branch `djai-perform`, started 2026-10-29)

Autonomous run of the "perform sets with intention" brief, phases 0-6. The
brief's phases are numbered 0-6 and are unrelated to the older phases below.
Decisions are in `DECISIONS.md`; the code map is in `ARCHITECTURE.md`.

| Step | Status | Notes |
|---|---|---|
| Step 0 orient | DONE | ARCHITECTURE.md (2002603) |
| P0.1 eval harness | DONE | `djai eval`, eval/pairs.json (19 pairs), real-time renders + traces, --remeasure; baseline eval/report_baseline.json |
| P0.2 decision logging | DONE | candidates/scores/runner-up/why in track_cued + transition_armed; state frame why/pick_why (hover) |
| P0.3 annotation tooling | DONE | `djai annotations compare/provisional`; 10 provisional files (PENDING-HUMAN: real ones) |
| P1.1 floor reads bass | RE-APPLIED, criterion not met | reverted (D19), re-applied 2026-10-30 (D35); final holes 10 -> 9 |
| P1.2 vocal handoff | RE-APPLIED, criterion not met | reverted (D19), re-applied (D35); final overlap pairs 7 -> 1, cuts 9 -> 7 |
| P1.3 forced-style refusal | DONE | e4133a9; style_refused + notice, drop styles -> bass_swap |
| P2 structure detection | DONE (criteria PENDING-HUMAN) | eval/report_phase2.json: dips 10->10, cuts 9->8, phrase-misaligned 7->8, no dropouts |
| P3 loops and sections | DONE (listening PENDING-HUMAN) | extend_section; 17 seams, 0 flagged (eval/extend_check.json) |
| P4 performed transitions | DONE ("would a DJ" PENDING-HUMAN) | showy misaligned 3/9 -> 0/5; 3 showy moves gated; acapella family |
| P5 narrative and taste | DONE | 60-min sim: all 5 criteria pass (eval/set_sim.json); +-2 key shift 20/20 vocals pass |
| P6 feedback learning | DONE | memory EMA step 0.05; 6 consistent verdicts flip a pick, never 1; model maps verdicts |

The reverted Phase 1 attempts were re-applied on 2026-10-30 (D35).

RUN COMPLETE (2026-10-29): every phase is DONE, SKIPPED or PENDING-HUMAN; see FINAL_REPORT.md.
Full suite before the Phase 1 re-apply: 91 files, 1,850 tests, all passing. After it: 47 files / 946 tests passed before the system stopped the run for low memory; 44 files not yet re-run (FINAL_REPORT, Tests).


## Current state

- **Phase 0: complete.** All 5 criteria pass. Suite: 717 passed.
- **Phase 1: complete.** All 6 criteria pass. Suite: 751 passed.
- **Phase 2: complete.** 6 of 7 criteria pass. The seventh, zero allocations in the callback, passes only in part (see below). Suite: **773 passed, 0 failed**, in one process, in 12.4 min.
- **Phase 3: complete.** 6 of 7 criteria pass outright. The seventh, section labels verified against 10 annotated tracks, passes on synthetic ground truth only; real-music annotation is a blocker. Suite: **814 passed, 0 failed**, in 20.4 min.
- **Phase 4: complete.** All 5 criteria pass. Suite: **839 passed, 0 failed**, in 20.4 min. One earlier full run failed a Phase 2 allocation test that passes on re-run; it is intermittent, not fixed. See "Known intermittent test" in the Phase 4 section.
- **Phase 5: complete.** All 4 criteria pass; the 60 fps result carries a headless-browser caveat. Suite: **864 passed, 0 failed**, in 29.7 min.
- **Out of scope:** all four items assessed, nothing implemented. See "Out of scope: assessments only".
- **All phases done.** See "Final consolidated report" below.
- **Blockers:** 2. The strict zero-allocation reading from Phase 2, and real-track annotations from Phase 3. See `BLOCKERS.md`.

## Final consolidated report

**Outcome.** Six phases, run in order, each verified before the next began. There are **34 acceptance criteria** (Phase 0: 5, Phase 1: 6, Phase 2: 7, Phase 3: 7, Phase 4: 5, Phase 5: 4):

- **31 pass outright.**
- **1 passes with a stated caveat:** Phase 5's 60 fps, measured headless.
- **2 are recorded as blockers**, because they cannot be fully met within the brief's constraints. Both are partly met, with evidence, and neither was carried forward silently.

The final suite is **864 tests, all passing**.

### Every criterion

| Phase | Criterion | Result |
|---|---|---|
| 0 | Size breakdown before deleting | PASS |
| 0 | 100-track cache ≥ 60% smaller | PASS: 63.2% |
| 0 | 30-min default run writes < 5 MB | PASS: 0.175 MB |
| 0 | `clean` lists and needs confirmation | PASS |
| 0 | Re-running `analyze` is a no-op | PASS |
| 1 | Four grid corrections from UI and REPL, persisted | PASS |
| 1 | Corrections survive re-analysis | PASS |
| 1 | Half-time track flagged ambiguous | PASS |
| 1 | Master never above 1.0 before the limiter (20 min) | PASS on fix attempt 2: 0.886 |
| 1 | Limiter under 1 dB in normal playback | PASS |
| 1 | Supervisor intervention report | PASS: 527 → 0 |
| 2 | 6% stretch keeps pitch | PASS: 0.00 cents |
| 2 | Transients sharper than the phase vocoder | PASS: pre-echo 14× lower |
| 2 | Memory per stretch < 200 MB | PASS: 69.5 MB |
| 2 | Key lock per deck, audible in renders | PASS: 110 cents |
| 2 | Filter full range, no zipper, stable | PASS |
| 2 | Zero callback allocations (profiler) | **BLOCKER**, partly met: no persistent growth, and the filter adds none; `scipy.sosfilt` temporaries remain |
| 2 | Phase 1 loudness still passes | PASS |
| 3 | Sections vs 10 annotated tracks | **BLOCKER**, partly met: 99.0% on 10 synthetic ground-truth tracks; no human annotations of real tracks exist |
| 3 | Drop-to-drop engages | PASS |
| 3 | Vocal clash rejected and logged | PASS |
| 3 | Intensity: quiet banger above loud ambient | PASS: 0.992 vs 0.160 |
| 3 | Selector: warmup ≠ peak | PASS: 0.414 vs 0.605 |
| 3 | Effects render with continuous automation | PASS |
| 3 | Zero underruns, 30 min, all effects | PASS: 0 underruns, 0 late blocks, peak 0.916 |
| 4 | Every control from UI and REPL | PASS |
| 4 | Loop exit preserves phase | PASS |
| 4 | Quantized beat jump exactly on the grid | PASS: +0.000 frames |
| 4 | Manual action mid-transition refused and logged | PASS |
| 4 | Panic under 100 ms | PASS: 92.9 ms at 2048 frames |
| 5 | Rekordbox grids and cues match the source | PASS |
| 5 | Imported grids survive re-analysis | PASS |
| 5 | 60 fps, frame timing reported | PASS with caveat: worst frame 11.2 ms, headless |
| 5 | Zoom full track → 1 bar, grid aligned | PASS: ≤ 0.18 px |

### Blockers (`BLOCKERS.md`)

1. **Phase 2, strict zero allocations in the callback.** Two attempts were made. Allocation-free IIR filtering needs a compiled core, which is out of scope and adds a dependency.
2. **Phase 3, real-track section and vocal annotations.** The detector is verified on synthetic ground truth only. Its vocal detection under-detects on real mixes: "Lean On" comes out 4% vocal. Unblocked by annotating 10 library tracks.

### Fix attempts beyond the first, disclosed

- **Phase 1 limiter peak.** Capping on the played peak rather than the file's true peak. That trade-off leaves 67 of 96 tracks below −14 LUFS.
- **Phase 3 effect send loudness.** It took three fixes:
  1. a headroom cap for designed sends, which fixed `reverb_out`;
  2. tapping sends after EQ and filter, which fixed `filter_echo`;
  3. a headroom cap for preset sends, which fixed `echo_out` (a breach that already existed before Phase 3).
- **Phase 2 allocation test.** Intermittent in full runs until diagnosed as another thread's allocation, then filtered by thread.

### Observations left unchanged (outside the phases' scope)

- Older tests leave around 96 stretch-worker threads running in a full single-process run.
- The supervisor's rate restore and nudge path skips the ±8% bound. A normal session cannot reach it.
- Artist penalties are inactive on this library: its file names have no `Artist - Title`.

### What you need to do

- Run `python -m djai analyze ./tracks/` once. The live `cache/` was never touched, and loudness, sections, vocals and intensity only take effect once measured. Expect about 20–30 minutes for 96 tracks.
- Optionally, annotate 10 tracks to unblock the real-music section and vocal check.
- `pyrubberband` 0.4.0 was installed during measurement and is unused; it can be uninstalled.
- Rubber Band is GPL, vendored under `djai/bin/rubberband/`. That matters if you distribute the program.

## After the report: transition review

After the six phases, a listening-oriented review of the individual transitions found one outright bug, fixed below. It also found several musical weaknesses, which are left for a decision after listening.

### Echo tail cut off (fixed)

- **Bug.** The echo's output was multiplied by the send level, and the echo only ran while a transition was active. Closing the send, or reaching the hand-over, silenced repeats already in the delay line instead of letting them decay. It affected `echo_out`, `reverb_out`, `filter_echo`, and any design with `echo_bars`.
- **Fix** (`djai/engine.py`, `djai/transition.py`):
  - The send now controls only what goes into the delay line. Repeats come back at a fixed `ECHO_RETURN` (0.8) and decay by `ECHO_FEEDBACK` (0.45).
  - The echo keeps running on a countdown of 10 repeats of the delay time (−60 dB), past the hand-over.
  - A still-ringing tail is not wiped by the next transition.
  - CUT and STOP zero it.
- **Verified:**
  - `tests/test_transition_library.py`: **32 passed**, including 4 new tests. The tail rings out after the hand-over and decays below 20% within its run, then silence. A panic cut silences it within one block. A ringing tail carries over. The ring starts clean once the tail has died.
  - Loudness, 20-minute offline runs with the style forced: `echo_out` **0.891**, `reverb_out` **0.891**, `filter_echo` **0.887** into the limiter, 0 blocks limited. These are unchanged from before the fix, so the loudest moments are the music, not the tail.
  - Full suite: **867 passed** (864 before, plus 3 net new echo tests), 0 failed.
    - Run one test file per process: a single-process run of the whole suite, and a loop over the files, were both killed by the OS for low memory on this 16 GB machine (the per-file loop after 30 of 32 files, all passing).
    - The remaining file was run on its own afterwards.

### Listening renders

- **Where:** `renders/listen/`, all 13 styles as WAVs plus `index.json`.
- **Pair:** "Low" (127.99 BPM) into "Animals" (128.00 BPM). No stretching, so each file is exactly the engine's mix. Each style is placed back from deck A's mix-out on the 8-bar grid, with deck B entering at its mix-in. Peaks 0.73–0.80.
- **Caveat.** The offline renderer does not do drop alignment, so `drop_swap` and `double_drop` play their shapes without landing on the two drops.

### Musical weaknesses found (not changed, pending a listen)

- **`bass_swap` (the default).**
  - Fixed 24-bar equal-power crossfade; bass swaps at exactly the midpoint regardless of either track's phrases.
  - Mids and highs of both tracks stay at full for the whole blend.
  - Its shape is pinned by an earlier signed-off test.
- **`filter_sweep`.** Deck B enters with full bass while deck A's high-pass is still near 20–100 Hz, so two basslines overlap for the first bars.
- **`backspin`.** A linear rate ramp to −1.4× over a whole bar. A real spin-back is well under a second and sharply accelerating.
- **`noise_riser`.** Unsynced noise that stops at the hand-over, with no rhythmic gating and no resolution.
- **`drop_swap`, `beat_repeat_in`, `loop_roll_out`.** Deck B rises across the whole window, so its build is audible under deck A's gesture.
- **`double_drop`.** Deck A's bass is killed for all 12 bars and both decks are held about 4 dB down, so there is little double-drop impact.
- **`echo_out`.** At 2 bars, very short for the move.

### Analysis finding: tempo readings pinned at the search ceiling

The first listening pair was "Feels Great" and "Just A Dream", at 179.9965 and 179.9974 BPM. These are the only two tracks at the 180 BPM ceiling, and both songs are around 90 BPM.

- Their half-tempo agreement (0.31 and 0.35) scores below the base (0.46 and 0.51), so the analysis kept the double reading.
- The ambiguity rule only asks about a double tempo, never a half, so neither is flagged for review and the selector would mix them as 180 BPM tracks.
- A small fix would be to flag any track sitting at the tempo search ceiling for review. It is left for a decision because it changes selector preferences.

### Scratch harnesses

These live outside the repo, in `C:\Users\write_ibpgw0r\.claude\jobs\21feb98a\tmp\`:

- `soak_p0.py`: real-time default-flags run.
- `soak_offline_p1.py <tag> [minutes]`: offline audio-time run. Set `SOAK_STYLE=<style>` to force a transition style.
- `p2_measure.py`: all Phase 2 measurements, written to `p2_measure.json`.
- `soak_p3_effects.py`: 30-minute real-time run cycling the effect styles.
- `p3_proto.py`: the section, vocal and intensity prototype.
- `cache_measure_201530\`: a v7 copy of the analysis cache that every harness uses. The live `cache/` is never touched.

**Note for your own library:** the live `cache/` has not been touched. Loudness normalisation only takes effect after `python -m djai analyze ./tracks/`.

## Phase 5: library import and waveforms

Suite: **864 passed, 0 failed**, in one process, in 29.7 min. That includes the 25 new Phase 5 tests and the thread-filtered allocation test.

### What changed

- **Library import** (new file `djai/library_import.py`, standard library only).
  - **Rekordbox XML.**
    - Tracks come from `file://` locations, including drive letters, `%20` and network shares.
    - The grid comes from the first `TEMPO` marker. `Battito` sets which beat is bar 1. Variable tempo is detected and noted.
    - `POSITION_MARK` 0–7 become hot cues and loops. A cue named "Drop" becomes a `drop` cue. Memory cues are counted and skipped.
    - Playlists come from the nested `NODE` tree (`Sets / Peak Hour`), keyed by TrackID or by location.
  - **Serato.**
    - `.crate` files (tag–length–value records, UTF-16 paths relative to the drive) become playlists.
    - "Serato BeatGrid" and "Serato Markers2" are read from ID3v2.3 and v2.4 GEOB frames in MP3s.
  - **Applying an import.**
    - Grids go through `regrid`, or `analyze_file(grid=...)` for tracks not yet in the cache, and are marked `grid_manually_corrected`.
    - Imported cues replace cues at the same index.
    - Playlists are written to `cache/library/playlists.json`, a subfolder that neither `load_crate` nor `clean` reads.
    - `--relocate OLD=NEW` handles moved libraries, and `--no-analyze` limits the import to tracks already cached.
    - Each file gets one summary row: imported, updated, missing, not analysed or failed.
- **CLI.** `python -m djai import rekordbox|serato <path>` (`djai/cli.py`).
- **Waveforms** (new file `djai/waveform.py`).
  - Low, mid and high bands split at the deck EQ's crossovers (250 Hz and 2.5 kHz), taken from the unstretched audio so time stays in original-track seconds.
  - Four resolutions: about 400.9, 100.2 and 25.1 points per second, plus a 1,600-point overview, stored as uint8.
  - Cached in `cache/waveforms/<id>.npz`. The version is checked before any band data is read.
- **UI server** (`djai/ui_server.py`).
  - The waveform payload carries section times and band metadata.
  - `/api/waveform/<deck>/bands/<overview|0|1|2>` serves the bands as binary, with density headers.
  - A `frame_stats` message records the page's own frame timing into state (`ui_frames`), logged about once a minute.
- **Page** (`static/`).
  - New `wavemath.js`: pure view, zoom, grid and bucket maths, shared by the page and the Node tests.
  - `app.js` draws on `requestAnimationFrame`:
    - both decks every frame, with the playhead interpolated between 20 Hz state updates;
    - band-level selection by pixels per second, fetching detail levels on demand;
    - zoom from the whole track down to exactly one bar, by buttons or the mouse wheel, scrolling under a fixed playhead;
    - overlays: section strip, beats (only when at least 4 px apart), downbeats, 8-bar phrase lines, numbered hot cues with drops in red, mix points, and the bar-1 drag handle, which now works at any zoom;
    - frame intervals and draw times sent every 5 s and exposed as `window.djaiFrameStats()`.
- **Docs.** `README.md`: import commands, plus "Library import" and "Waveforms" sections.
- **Tests.**
  - New `tests/test_phase5_import.py` (11 tests) and `tests/test_phase5_waveform.py` (14 tests, including the Node runs of `wavemath.js`).
  - `tests/test_transition_library.py`: the allocation helper now ignores other threads (see "Allocation test" below).
  - `tests/test_phase2_audio.py`: prints allocation sites when that test fails.

### Acceptance criteria

| Criterion | Result | Measurement |
|---|---|---|
| A Rekordbox XML imports grids and cues, verified against the source | PASS | See "Rekordbox import" |
| Imported grids survive re-analysis | PASS | After `analyze_folder(..., force=True)`: `grid_manually_corrected` still set, BPM within 1e-4, bar 1 within 2 ms, cues 1, 3 and 4 kept. The same holds for a Serato import |
| 60 fps, with frame timing reported | PASS, with a caveat (below) | See "Frame timing" |
| Zoom from the full track to 1 bar with correct grid alignment | PASS | See "Zoom and grid alignment" |

#### Rekordbox import

- **Source values written by the test:**
  - TEMPO `Inizio` 0.1 s, 128 BPM, `Battito` 2, so bar 1 falls at 1.50625 s
  - cues: `Intro` at slot 1, `Drop` at slot 3, `Roll` loop at slot 4
  - one memory cue
  - a nested playlist
  - a missing file, and a track with variable tempo
- **Imported:**
  - BPM 128.0000; bar 1 at 1.50625 s (within 1 ms)
  - every stored beat on the source grid (within 1e-3 beats)
  - hot cues at exactly `round(seconds × 44100)`
  - labels `Intro`, `drop` and `Roll`
  - memory cue skipped and counted
  - playlist `Sets / Peak Hour`
  - summary rows `imported` and `missing`, with the variable-tempo note
- **Serato:** BeatGrid (0.25 s, 128 BPM) and Markers2 (1.5 s `drop`, 4.25 s `Verse`) are read from a real MP3's ID3 tag, with the crate `House / Warmup`.

#### Frame timing

Measured in headless Chrome against the real UI server and Session, with both decks playing, over 15 s windows of 600 frames each:

| Zoom | Frame interval p50 / p95 / p99 / max | Draw p95 (both decks) |
|---|---|---|
| Full track | 5.7 / 8.4 / 11.1 / 11.2 ms | 1.8 ms |
| 1 bar | 2.8 / 2.9 / 2.9 / 2.9 ms | 1.4 ms |

- The server received the page's own reports every 5 s, with matching figures and `decks_playing: 2`.
- Screenshots: `tmp\p5_fps\waveforms_full.png` and `tmp\p5_fps\waveforms_one_bar.png`.

#### Zoom and grid alignment

- **Zoom steps** (Node test): the whole track (215.3 s), halving each step, to exactly 1.875 s, which is one bar at 128 BPM. No step is more than 2×.
- **One-bar view:**
  - 4 beats, each exactly 250.000 px apart on a 1000 px canvas (within 1e-9)
  - every line at `(t − t0) / span × width`
  - pixel → time inverse error below 1e-9
- **Live page at one bar:**
  - deck B beats 149.993 px apart against 150.000 px expected (0.0066 px)
  - deck A 150.15 and 149.82 px (0.18 px)
  - inverse error 0

### Measured caveats and deviations (reported, not hidden)

1. **"60 fps" was measured in headless Chrome, which is not locked to a display.** The page ran at 175–357 frames per second, so those rates are not the claim. What carries over to a 60 Hz screen is that every frame, including drawing both decks, finished well inside the 16.7 ms budget: worst 11.2 ms at full zoom, 2.9 ms at one bar. The canvases were 600×144 px at a 1600×1000 window; a larger layout draws more pixels per frame.
2. **The first measurement, in a visible Chrome tab, was invalid and discarded.** The tab reported `visibilityState: "hidden"` and Chrome throttled `requestAnimationFrame`: 10 frames, gaps of 947 ms. That tab was closed so it could not feed throttled reports to the server. The headless page reported `visible`.
3. **By the one-bar measurement, deck A had reached the end of its track.** It was still drawn, but its outro bands were nearly empty, and the one-bar view showed 3 beats instead of 4. Deck B was mid-drop.
4. **Deck A's 0.18 px grid spacing error is sub-pixel.** It is probably the stored beat timestamps' precision rather than the view maths; not verified.
5. **Serato grids and cues are read from MP3s only.** Serato keeps them elsewhere for FLAC and M4A files; those tracks import playlists only.
6. **Memory cues are not imported.** djai has eight hot-cue slots and no memory-cue list.

### Allocation test: diagnosed and fixed

`test_a_resonant_filter_sweep_allocates_nothing_per_block` failed in 2 of the last 4 full runs.

- **Diagnosis.** The diagnostics added in Phase 4 caught the cause in the Phase 5 run: +82,206,048 bytes in 4 blocks, with a traceback through `threading.py`'s bootstrap into `engine.py:457`. That is a Rubber Band stretch reading its output on a `djai-stretch` worker thread. About 96 such threads were alive, left running by earlier tests that create an `Engine` without stopping it. The callback's own entries were about 8 KB over 800 blocks.
- **Fix.** The measurement now excludes traces that pass through the thread bootstrap. The callback runs on the main thread, so this counts exactly what the test is about.
- **Cost.** Standalone, the two allocation tests take about 8 minutes instead of seconds. The deep tracebacks needed to see the bootstrap frame make tracemalloc slower.

### Observations (not changed; outside the phases' scope)

- **Leaked stretch-worker threads in older tests.** Roughly 96 `djai-stretch` threads accumulate over a full single-process run, because tests create `Engine(...)` without calling `stop()`. Harmless to results now that the allocation test ignores other threads, but it is test hygiene worth fixing.
- **The supervisor can set a rate outside ±8%.** `_restore_rate` and `_nudge` set a rate from `master_bpm / native` and submit it without the ±8% check that `validate` applies. A normal session cannot reach this, because loads beyond ±8% are refused. The 60 fps harness did reach it: it played a 160 BPM track unmatched under a 132 BPM master, and the supervisor restored deck B to rate 0.825. A manually pitched deck is unaffected; drift checks skip it first.

## Out of scope: assessments only (nothing implemented)

The brief lists these as assess-only. Facts below were measured on this machine: Windows 11, an RTX 3060 with 12,288 MiB of VRAM, sounddevice/PortAudio, Ollama running.

### Compiled DSP core for 256–512 frame blocks

- **What the Python callback costs today.**
  - Scenario: timed directly (not in real time) with both decks playing, 3-band EQ on both, deck A's resonant filter moving every block and the reverb running, 3,000 blocks per size.

  | Block | Period | p50 | p99 | Max | p99 / period |
  |---|---|---|---|---|---|
  | 256 | 5.81 ms | 0.58 ms | 1.00 ms | 1.22 ms | 17% |
  | 512 | 11.61 ms | 0.76 ms | 1.36 ms | 1.75 ms | 12% |
  | 2048 | 46.44 ms | 1.90 ms | 2.44 ms | 3.90 ms | 5% |

  - No block exceeded even half its period.
  - Caveats: synthetic tones, no stretched deck, no other load.
- **Assessment.**
  - **Speed.** The DSP is not what stops 256–512 frame blocks; the arithmetic fits with room to spare. The risk is jitter from outside the callback: CPython's GIL, garbage collection, and other Python threads. That means the UI server's JSON, analysis, the stretch worker's Python-side work, and the Ollama HTTP client. The current 2048-frame default was chosen for exactly this reason: an 8B model on the same machine. The Phase 3 real-time run at 2048 frames had a 7.16 ms worst callback against a 46 ms budget; the same spike would miss a 5.8 ms budget at 256.
  - **Allocations.** A compiled core is also the only fix for the strict zero-allocation blocker: `scipy.sosfilt` allocates per call.
  - **Options, cheapest first:**
    - `numba` (already installed here, not a declared dependency): `@njit(nogil=True)` biquad/EQ/reverb loops writing into preallocated arrays, which removes the temporaries and releases the GIL during DSP.
    - A small C extension via `cffi` or `ctypes`.
    - Moving the whole callback into C: a PortAudio callback that never takes the GIL, reading an envelope and command ring buffer. That is the only option that removes GIL jitter entirely.
  - **Recommendation.** Before any of that, measure at 512 frames with the LLM loaded and the UI open. If underruns appear, do numba first (biggest effect for least code), then a GIL-free C callback if 256 is a hard requirement. Any of these adds a dependency, which needs approval under the stop conditions.

### MIDI control (Pioneer DDJ)

- **Present:** neither `mido` nor `python-rtmidi` is installed; both would be new dependencies.
- **What already fits.** Every control a DDJ exposes has a Session method as of Phase 4, and a MIDI layer would call the same methods the REPL and the UI use:
  - play/cue
  - hot cues
  - loops, rolls and beat jump
  - pitch
  - sync
  - EQ and filter
  - channel faders and crossfader
- **Work needed:**
  - A MIDI input thread feeding the Session, never the audio thread directly.
  - A mapping table per controller (CC and note numbers from the DDJ's MIDI chart).
  - Jog-wheel handling: relative CC turned into nudges and scratch. Scratch is new engine work: continuous rate following the wheel, which the resampler supports but no control exists for.
  - LED feedback out.
  - Panic buttons must keep their direct engine path.
- **Assessment:** moderate. The architecture is ready; the effort is mapping and jog feel, and it needs the hardware to test.

### Stem separation (Demucs) on the RTX 3060 alongside Ollama

- **VRAM budget.**
  - The 3060 has 12 GB, with 668 MiB in use at idle.
  - `llama3.1:8b` is 4.58 GB on disk, roughly 5–6 GB of VRAM once loaded with context. Ollama keeps it loaded for 30 minutes.
  - That leaves about 5–6 GB. Demucs `htdemucs` needs about 3–4 GB for inference in its default segment mode, and far more on long segments unless `--segment` is kept short.
- **Timing.** Demucs is not real-time on a 3060 for full-quality `htdemucs`: tens of seconds per track, and slower with the LLM competing for the GPU. It would have to be an offline analysis step, cached per track like the waveforms, never live.
- **Other costs.**
  - Dependencies: `torch` with CUDA and `demucs`, both absent; several GB of install.
  - Storage: four stems per track as float audio is about 4× the decoded track size, so they would need compressed caching.
- **Assessment:** feasible as an offline, cached step if analysis runs while Ollama is idle, or with `OLLAMA_KEEP_ALIVE` shortened. Not feasible live. The deck would also need four buffers and per-stem gain: new engine work, in the allocation-free style.

### WASAPI / ASIO testing

- **Present.** PortAudio (via sounddevice) exposes:

  | Host API | Outputs |
  |---|---|
  | MME | 2 |
  | DirectSound | 2 |
  | WASAPI | 1 (the default output device) |
  | WDM-KS | 17 |

- **ASIO is not available.** The sounddevice wheel's PortAudio is built without it, which is common because of Steinberg's SDK licence. ASIO would mean a PortAudio build with ASIO, or a different binding, and a driver: the interface's own, or ASIO4ALL.
- **Current behaviour.** `pick_output_device` ranks host APIs and falls back until one opens. WDM-KS was the one that worked on this machine earlier.
- **What testing would take.**
  - Open WASAPI shared and exclusive mode, and WDM-KS, at 256, 512 and 2048 frames.
  - Run the Phase 3 real-time soak on each, counting PortAudio's own underflow flags. The fake device in the soaks cannot do that.
  - Record the latency PortAudio reports.
  - Also:
    - WASAPI exclusive mode takes the device away from other apps.
    - Shared mode resamples if the device isn't at 44.1 kHz.
    - The cue output on channels 3/4 needs a multi-channel device.
- **Assessment:**
  - The WASAPI and WDM-KS tests need only the hardware present and an hour of soak per mode; no code changes.
  - ASIO needs a dependency or build change, and hardware with an ASIO driver.
  - Neither was run here: the brief says not to touch system audio configuration, and a real-device soak plays audio through the speakers.

## Phase 4: performance controls

### What changed

- **Six controls, each available from both the REPL and the UI:**
  - loop in, loop out, auto-loop, halve, double and exit
  - loop roll: 1/8, 1/4, 1/2, 1, 2 or 4 bars
  - beat jump: ±1, ±4, ±8 or ±16 bars
  - pitch fader: ±8%, with reset
  - sync: matches tempo and phase to the master
  - quantize toggle, on by default
- **The REPL and the page run the same Session methods.** Every position is resolved from the beat grid on the control thread; the audio thread only assigns. Files: `djai/cli.py`, `djai/ui_server.py`.
- **New commands:** `SetLoop`, `ExitLoop`, `BeatJump`, `SetPitch` and `SyncDeck`. The supervisor validates each of them:
  - pitch and sync rates must be within ±8%
  - a loop must have a positive length and start inside the track
  - a jump must not leave the track, allowing for the time until it fires

  Files: `djai/commands.py`, `djai/supervisor.py`.
- **Deck and engine changes.**
  - Loops are slip loops. Every exit resumes where straight playback would have been.
  - `Deck.jump` moves the playhead, the slip position and any engaged loop together, and bumps `load_seq` so the drift monitor re-baselines.
  - `SetPitch` on the master deck retunes the master clock.
  - `SyncDeck` sets the rate and shifts phase in one command.
  - `manual_pitch` clears only when a different track loads, not on a pause or re-cue.
  - `DeckState` reports loop state, loop length in beats, pitch % and manual pitch.

  Files: `djai/deck.py`, `djai/engine.py`.
- **Drift correction leaves a manually pitched non-master deck alone** until it is synced. Files: `djai/supervisor.py`.
- **Holds and refusals.**
  - Every deck gesture holds the automation: the Session's `manual_held` flag, shown as HELD in the UI, including gestures made from the REPL.
  - `resume` or RESUME clears the hold.
  - A gesture on a deck in a running transition is refused and logged as `manual_refused`.
  - Quantize is not a deck gesture, so it still works during a transition.

  Files: `djai/cli.py`, `djai/ui_server.py`.
- **Page.** Each deck gets LOOP, ROLL, JUMP and PITCH rows. Roll buttons are momentary: press to roll, release to let go. There is a pitch slider with RESET and SYNC, and a QUANT button. The panel follows the state feed. Files: `static/index.html`, `static/app.js`, `static/style.css`.
- **Docs.** `README.md` gets new command rows and a "Performance controls" section.
- **Tests.** New file `tests/test_phase4.py` (25 tests). `tests/test_phase2_audio.py` now prints allocation sites when its allocation test fails.

### Acceptance criteria

| Criterion | Result | Measurement |
|---|---|---|
| Every control works from the UI and the REPL | PASS | Every REPL form and every UI `perform` op is exercised, including all six roll sizes, and engine state is checked after release. The page carries every op and the momentary roll |
| Loop exit preserves phase (test) | PASS | A 1-beat loop is driven for 3.5 beats, then exited. The playhead lands where straight playback would be, within 1 frame |
| Beat jump lands exactly on the grid with quantize on | PASS | See "Beat jump" below |
| A manual action during a transition is quantized cleanly or refused and logged | PASS | Refused and logged: roll, jump, pitch, loop in and sync on decks in a running transition give 5 `manual_refused` entries. Quantize still toggles |
| Panic buttons still act in under 100 ms | PASS | See "Panic cut" below |

#### Beat jump

- +4 bars moved exactly **338,688.00** frames. That is the grid distance, with **+0.000** frames error.
- It fired **7.62 ms** past the beat line, inside one 512-frame block (11.6 ms).
- The phase is unchanged: exactly 16 beats.
- Unquantized, the jump fires at once. A jump off either end of the track is refused.

#### Panic cut

- With a 1-bar roll and +3% pitch engaged, the mix is silent after **2 blocks** of 2,048 frames: **92.9 ms**.
- Two blocks is the cut's normal cost at this block size: the gain ramps down across the first, and the second is silent. The loop and pitch add nothing.
- The existing cut, stop and UI-panic latency tests also pass.

### Other measurements

- **Sync.** A deck at rate 1.0300, 977 frames off the master, went to rate **1.0000** with a phase error of **0.0000 beats** afterwards.
- **Master pitch.** Moving the master deck's fader +2% moves the master clock by exactly +2%.
- **Suite.** 839 passed, including the 152 tests Phase 4 touches most (UI server, supervisor, engine, stop recovery, integration), which also passed in their own run.

### Known intermittent test

`test_phase2_audio.py::test_a_resonant_filter_sweep_allocates_nothing_per_block` has been intermittent in full single-process runs.

| Run | Result |
|---|---|
| Phase 3 final | Pass |
| First Phase 4 full run | **Fail:** sweep +102,820 B/block against a +53.7 baseline |
| Second Phase 4 full run, no code change | Pass |
| Standalone | Always passes |

The Phase 2 profiler measured no persistent per-block growth in the callback. The likeliest cause is another thread in the pytest process allocating during the measurement, since tracemalloc records every thread. It is unconfirmed. If the test fails again, it now prints allocation sites and live threads to show the source.

### Deviations (reported, not hidden)

1. **Every loop exit is a slip exit,** not a CDJ-style "carry on from the loop end". This keeps phase and the master's bar lines exact for any loop length. A non-slip exit after a loop that isn't a whole number of bars would move the deck's bars against the master's, and the drift monitor would resync it.
2. **A manual action during a transition is refused, not quantized.** The brief allows either. The crossfade drives both decks against a fixed length, so moving one mid-blend would blend two different places in the track.
3. **The pitch fader's 0% is native tempo, not the beatmatched rate.** Moving it takes the deck out of drift correction until `sync`.
4. **The pitch fader resamples around a key-locked copy.** Key lock stretches a deck to the rate it was loaded at. Moving the fader away from that rate shifts pitch by the difference. Re-toggling key lock does not fix it: it re-stretches at the load rate, not the fader's rate. A key-locked pitch fader is not implemented.

## Phase 3: musical intelligence

### What changed

- **Structure detection, cache schema v8.** v5–v7 entries upgrade in place with the new fields empty. `analyze` fills them in without touching the tempo or grid.
  - **Sections** (intro/build/drop/breakdown/outro) are stored as bar ranges.
    - Boundaries: checkerboard novelty over the bar self-similarity of MFCCs and chroma, plus the level change at each bar line, weighted toward 8- and 4-bar lines.
    - Labels: the first and last of three or more segments are intro and outro. A segment within 3 dB of the loudest is a drop. One rising at least 0.2 dB/bar into a drop is a build. Anything else is a breakdown.
  - **Vocal bar ranges** come from HPSS in 200 Hz–4 kHz. A bar is vocal when the harmonic band's normalised flux exceeds 0.11 and its energy share exceeds 0.5.
  - **Intensity** is a 0–1 score on loudness-normalised audio: percussive share 45%, onset flux 35%, onset density 20%.
  - **Artist** is parsed from `Artist - Title` file names.
  - Files: `djai/analysis.py`.
- **Placement uses structure.**
  - **Outro over intro** is the default: deck A's outro start meets deck B's intro.
  - **Drop to drop:** when both tracks have labelled drops and the style is auto, the drops are lined up, using section drops merged with drop hot cues.
  - **Start guard:** relaxed to 25% for drop-aligned transitions only, via a new `StartTransition.drop_aligned` flag. Everything else keeps 40%.
  - Files: `djai/phrase.py`, `djai/cli.py`, `djai/commands.py`, `djai/supervisor.py`.
- **Vocal-clash avoidance.**
  - `supervisor.check_vocal_clash` walks the envelope the engine will run. It rejects and logs `vocal_clash_rejected` when both decks are audible with vocals for at least 1 bar while the incoming low band is open. A cut incoming bass is the exception.
  - With `vocal_aware` on, placement first tries moving deck A earlier and/or deck B later by 8 or 16 bars. Failing that, it hard-cuts at the planned hand-off and logs `vocal_clash_fallback`.
  - New schema field `vocal_aware` (bool, default true).
  - Files: `djai/supervisor.py`, `djai/cli.py`.
- **Set arc.**
  - The selector takes a set phase: warmup aims for intensity ≤ 0.45, peak for ≥ 0.6, and build or cooldown step ±0.08 from the current track.
  - Penalties: the same artist within 5 tracks, the same key within 3, and vocal-led tracks back to back. The history lives on the Session.
  - The set phase is exposed as REPL `phase <name>`, a UI dropdown, the intent action `set_phase` in the schema, prompt and keywords, and the state feed.
  - Files: `djai/selector.py`, `djai/cli.py`, `djai/intent.py`, `djai/ui_server.py`, `static/`.
- **Effects.**
  - New styles: `reverb_out` (echo into a reverb tail), `brake` (the record stops over 1–2 beats), `noise_riser` (4–8 bars) and `filter_echo`.
  - Schema fields `reverb_bars`, `brake_beats` and `riser_bars` are validated, including that brake and backspin exclude each other. There are 3 new few-shot examples, 11 in all, and the prompt is still under 500 words.
  - **Reverb:** a preallocated 8-line FDN in the callback. Every delay is at least one block, so it runs block-wise with no per-sample loop.
  - **Riser:** rendered on the control thread at arm time; the callback only plays it back.
  - **Brake:** uses the `RATE_A` envelope column, and the drift monitor ignores a deck whose rate is being moved on purpose.
  - Envelope columns `REVERB_SEND` and `RISER_GAIN`; CSV columns `reverb_send` and `riser_gain`.
  - Files: `djai/transition.py`, `djai/engine.py`, `djai/supervisor.py`, `djai/intent.py`, `djai/render.py`.
- **Send loudness fixes, found by soaking each effect style alone.**
  - Echo and reverb now tap each deck after EQ and filter, before its fader.
  - Every send is capped at the headroom deck A's dry level leaves.
  - Files: `djai/deck.py`, `djai/engine.py`, `djai/transition.py`.
- **Docs:** `README.md`, covering commands, structure and set arc, and effect sends.
- **Tests.**
  - New: `tests/test_phase3.py` (37 tests), plus structured ground-truth tracks in `tests/synth.py`.
  - Updated for the 21-field schema, 11 examples, v8 upgrades, echo styles and the robust allocation slope: `test_designed_transitions.py`, `test_transition_library.py`, `test_high_energy.py`, `test_placement.py` and `test_phase2_audio.py`.

### Acceptance criteria

| Criterion | Result | Measurement |
|---|---|---|
| Section labels verified against 10 annotated tracks | **PASS on synthetic ground truth; real tracks blocked** | 10 tracks with known layouts: **99.0%** of bars labelled right, boundaries **44/45** within 2 bars (worst track 90.9%). Real-music annotations do not exist; see `BLOCKERS.md` |
| Drop-to-drop engages | PASS | Both tracks with drop sections: placement returns "drops aligned" with both drops landing on the window's end bar (test). Drop-aligned transitions pass at 30% of the track, non-aligned are refused at 30%, all are refused below 25% |
| A vocal-clash pair is rejected and logged | PASS | `vocal_clash_rejected` logged with clash bars ≥ 1. Not rejected while the incoming low band is cut, or when only one deck has vocals |
| Intensity ranks a quiet high-energy track above a loud ambient one | PASS | Quiet drums at −30 dBFS: **0.992**. Loud pads at −1 dBFS: **0.160** |
| Selector sequences differ for warmup vs peak | PASS | See "Set arc on the real library" below |
| Each effect renders offline with continuous automation | PASS | See "Effect renders" below |
| Zero underruns across a 30-minute run using all effects | PASS | See "30-minute real-time run" below |

#### Set arc on the real library

96 tracks, 10 picks each from the median-intensity track:

| Phase | Result |
|---|---|
| Warmup | mean intensity **0.414**, 90% of picks in band |
| Peak | mean intensity **0.605** |
| Build | ends at 0.619 |
| Cooldown | ends at 0.363 |

A synthetic crate test also passes: warmup mean below 0.45, peak mean above 0.6.

#### Effect renders

- Every effect engages: `reverb_send` peaks above 0.5, `a_rate` falls below 0.1, `riser_gain` rises above 0.1, and `a_filter` above 0.5.
- No automated column steps more than its limit between blocks. The one allowed step is deck A's rate or filter knob returning to neutral on the final block, while deck A is silent.
- Mix peaks stay at or below 0.99.
- The reverb tail is measurable after its send closes.

#### 30-minute real-time run

- **38,761** blocks at 2048 frames.
- **0** engine underruns and **0** late blocks.
- Callback p50 0.605 ms, p99 2.01 ms, max 7.16 ms, against a 46.44 ms period.
- All four effects ran: `reverb_out` ×3, `brake` ×3, `noise_riser` ×2, `filter_echo` ×2.
- Master peak into the limiter **0.916**, 0 heavy blocks, 0 clips, 0 interventions.

### Other measurements

- **Vocal detection on synthetic ground truth:** precision **100%** (205 true positives, 0 false positives), recall **94.9%** (11 missed).
- **Library, 96 tracks at v8:**
  - Intensity: 0.278 to 0.731, median 0.458.
  - Sections: every track has an intro, an outro and a drop. Totals: 183 drops, 113 breakdowns, 46 builds.
  - Vocal fraction: median 0.025. Only 3 tracks count as vocal-led, because detection under-detects on real mixes (see the blocker).
- **Master peak into the limiter**, 20-minute offline runs with each style forced, before and after the send fixes:

  | Style | Before | After |
  |---|---|---|
  | `echo_out` | 1.202 (12 blocks over 1.0) | 0.891 |
  | `filter_echo` | 1.091 | 0.887 |
  | `reverb_out` | 1.026 | 0.891 |
  | `brake` | 0.891 | not re-run |
  | `noise_riser` | 0.887 | not re-run |
  | Default mix | 0.886 | 0.886 |

  With the old raw tap, `echo_out` measured 1.154, so that breach predates Phase 3. The first real-time effects run peaked at 1.009; after the fixes it peaks at 0.916.
- **Set-phase weight:** chosen by measurement. At 1.2, warmup and peak averaged 0.467 and 0.539; at 3.0, 0.414 and 0.605. 4.0 was no better.

### Deviations (reported, not hidden)

1. **Sections and vocals are verified on synthetic annotated tracks, not human-annotated real tracks.** Vocal thresholds tuned on synthetic voices under-detect real vocals; "Lean On" is flagged 4% vocal. The vocal-clash rule is only as good as those ranges. It is logged in `BLOCKERS.md`, with the annotation format that would unblock it.
2. **Intro and outro are positional.** The first and last of three or more segments always get those labels, which fixed a 32-bar vocal intro being called a drop. Every library track therefore has an intro and an outro.
3. **Effects run in the callback.** As in Phase 2, the stop condition is read as a ban on coefficient and curve maths per block. The reverb is block-wise with preallocated rings. The riser's DSP runs on the control thread.
4. **`echo_out` changed character.** The send headroom cap applies to every preset, so its echo now swells as the dry signal falls instead of arriving at full level while the track is still up.
5. **Effect sends are post-EQ and post-filter.** An echo carries the deck's EQ and filter, so a bass-cut echo stays bass-cut.
6. **The vocal-clash fallback is a cut at the planned hand-off,** when no nearby placement avoids the clash.
7. **Artist is only known from `Artist - Title` file names.** This library's names have none, so the artist penalty is inactive on it.

## Phase 2: audio quality

### What changed

- **Time-stretch uses Rubber Band, not the librosa phase vocoder.** It runs the R3 ("fine") engine on the stretch worker, never in the callback. The copy is built during the cue's pre-roll into a buffer allocated on the worker. If the stretch fails, the deck resamples and a log line says why.
  - The tool is called directly, not through `pyrubberband`. The wrapper writes 16-bit WAV, which clips overs, and holds two extra full-length copies in memory.
  - The input is written as float in chunks. The output is read straight into the buffer the deck plays.
  - Temp files go in `cache/_stretch/` inside the project, and are deleted after each stretch.
  - The binary is vendored at `djai/bin/rubberband/` (v4.0.0, Authenticode-signed, GPL). `pyrubberband` is not a runtime dependency.
  - Files: `djai/deck.py`, `djai/engine.py`, `djai/bin/rubberband/`, `pyproject.toml`.
- **Key lock is per deck, on by default.**
  - A stretched copy keeps a reference to its source. Turning key lock off swaps the source back under the playhead, with a 64-frame crossfade.
  - Turning it on requests a copy. It swaps in when ready, via a callback from the stretch worker.
  - Loads and stretch requests honour the flag.
  - Controls: `keylock [a|b] on|off` in the REPL, and a KEY button per deck in the UI.
  - Renders take `key_lock=`, and `render --no-key-lock`.
  - Files: `djai/deck.py`, `djai/engine.py`, `djai/commands.py` (`SetKeyLock`), `djai/cli.py`, `djai/ui_server.py`, `djai/render.py`, `static/`.
- **Each deck has a resonant filter.**
  - It is an RBJ biquad after the EQ, on one centre-detented knob. Left is low-pass from 20 kHz down to 60 Hz. Right is high-pass from 20 Hz up to 12 kHz. Resonance runs 0–1, which is Q 0.707–4, level-compensated.
  - Every coefficient is built once, into a table of 1024 knob steps × 17 resonance steps. The callback indexes the table and runs `sosfilt`.
  - While the knob moves, coefficients step every 64 frames and the filter state carries across. Inside the detent, the filter is bypassed bit-for-bit.
  - Controls: `filter [a|b] <-1..1> [res <0..1>]` in the REPL, and a FILTER slider per mixer strip in the UI.
  - Files: `djai/deck.py`, `djai/commands.py` (`SetFilter`), `djai/engine.py`, `djai/cli.py`, `djai/ui_server.py`, `static/`.
- **`filter_sweep` has been rewritten to use the filter.** It no longer drops the EQ bands in turn.
  - New envelope columns: `FROM_FILTER`, `TO_FILTER` and `FILTER_RES`.
  - Designed `hp_out` and `lp_in` also drive the filter.
  - Every transition hands back open filters, as do an abort and a stop.
  - Files: `djai/transition.py`, `djai/engine.py`, `djai/render.py` (CSV columns `a_filter` and `b_filter`).
- **The model's schema has a new field, `filter_resonance` (0.0–1.0).**
  - It is in `TransitionParams`, the decode schema, the prompt text and all 8 examples.
  - The supervisor validates it and rejects non-numbers, booleans, anything outside 0–1, and omission.
  - Files: `djai/transition.py`, `djai/intent.py`, `djai/supervisor.py`.
- **Docs and packaging.** `README.md` (dependencies, settings, commands, deck section, limits) and `pyproject.toml` (adds `pyloudnorm`).
- **Tests.**
  - New: `tests/test_phase2_audio.py`, 22 tests.
  - Updated for the filter rewrite and the 17-field schema: `test_transition_library.py`, `test_designed_transitions.py` and `test_high_energy.py`.

### Acceptance criteria

| Criterion | Result | Measurement |
|---|---|---|
| 6% stretch keeps its pitch, by spectral peak comparison | PASS | See "Pitch" below |
| Transients measurably sharper than the phase vocoder | PASS | See "Transients" below |
| Peak memory per stretch under 200 MB | PASS | See "Memory" below |
| Key lock toggles per deck, audible difference in rendered WAVs | PASS | See "Key lock" below |
| Filter sweeps full range, no zipper noise, stable at high resonance | PASS | See "Filter" below |
| Zero allocations in the callback, verified with a profiler | **PARTIAL** (logged as a blocker) | See "Allocations" below |
| Phase 1 loudness criteria still pass | PASS | See "Loudness" below |

#### Pitch

- **Tone at 440 and 660 Hz.**
  - Peaks: original 440.1 and 659.5 Hz. Rubber Band keeps 440.1 and 659.5 Hz. Resampling moves them to 467.0 and 699.8 Hz.
  - Measured shift: 0.0 cents with Rubber Band, +100.0 cents with resampling.
- **Real track: 30 s of "Don't Let Me Down".**
  - Original peaks: 51.1, 102.3, 133.2, 207.3 and 461.6 Hz. Rubber Band's are identical.
  - Resampled peaks: 55.2, 109.0, 141.3, 220.7 and 489.9 Hz.
  - Measured shift: 0.0 cents with Rubber Band, +95 cents with resampling.

#### Transients

The metric is measured on a click train: 18 short 3 kHz bursts.

- **Compactness:** click energy within [−1 ms, +5 ms] of its peak, as a share of energy within [−20 ms, +50 ms].
- **Pre-echo:** energy within [−20 ms, −1 ms], as a share of the same window.

| | Compactness | Pre-echo |
|---|---|---|
| Original | 1.0000 | 0.0000 |
| Phase vocoder | 0.9913 | 0.0057 |
| **Rubber Band R3** | **0.9996** | **0.0004**, 14× lower |

An earlier, simpler metric agrees: energy in the first 5 ms is 0.72 for R3 against 0.65 for the phase vocoder.

#### Memory

Measured on "Don't Let Me Down", 208.7 s long.

- **Peak traced during the stretch: 69.5 MB.** That is the one output buffer.
- RSS growth: 69.5 MB.
- The Rubber Band child process peaks at 7.9 MB.
- The stretch took 17.6 s.
- For comparison, the phase vocoder peaked at **2,100 MB**.

#### Key lock

- Real render, "Don't Let Me Down" into "Whatever You Like", rate 1.0666:
  - The key-locked tail and the resampled tail are **110.0 cents apart**; 111.7 were expected.
  - Tail peaks, key lock on: 57.9, 82.1 and 341.8 Hz. Key lock off: 61.9, 87.5 and 364.7 Hz.
  - The two WAVs are `tmp\p2_keylock\keylock_on.wav` and `keylock_off.wav`.
- Synthetic render test: the resampled tail is within 25 cents of the expected offset, and the key-locked tail is within 15 cents of the source.
- Per-deck toggling is tested in both directions, with the other deck untouched, and the swap is click-free.

#### Filter

**Zipper noise** is measured as out-of-band energy, relative to total, on pure tones at resonance 1:

| Sweep | 64-frame steps | Per-block steps |
|---|---|---|
| 7.4 s (160 blocks) | −75.8 dB | −70.0 dB |
| 0.93 s (20 blocks) | **−65.5 dB** | −51.5 dB |
| 0.46 s (10 blocks, very fast) | −57 dB | −45 dB |

The test enforces under −60 dB, and at least 10 dB better than per-block stepping, for the 0.93 s sweep.

**Stability:**

- Every biquad in the table has its poles inside the unit circle.
- Full sweep, detent → fully left → fully right → detent, at resonance 1:
  - On noise: output finite, peak under 4.
  - On a real track: finite, peak 0.585 → 0.744.
- Knob fully left removes a 3 kHz tone by more than 40 dB. Fully right removes a 200 Hz tone by more than 40 dB.
- The passband stays within 0.5 dB at resonance 0. Resonance 1 adds more than 6 dB at the cutoff.
- The detent is bit-identical to having no filter.

#### Allocations

Profiled with tracemalloc around `Engine.callback`, 512-frame blocks:

| Case | Net growth | Transient peak per block |
|---|---|---|
| EQ only | −1.33 B/block | 60,963 B |
| Filter sweeping | −1.83 B/block | 60,944 B |
| Filter held at resonance 1 | −1.53 B/block | 60,944 B |
| Key-lock swap every 50 blocks | −0.58 B/block | 60,944 B |

No allocation persists, and the new features add nothing over the existing EQ. But `scipy.signal.sosfilt`, used by the v1 EQ and by the filter, returns fresh temporaries on every call and has no `out=` parameter. So the callback is not allocation-free in the strict sense.

#### Loudness

20-minute offline set:

- **Normal style mix:** peak into the limiter **0.886**, 0 blocks over 1.0, 0 blocks limited, 0 log entries, 0 interventions.
- **Every transition forced to the resonant `filter_sweep`:** peak **0.890**, 0 blocks over 1.0, 0 blocks limited.

### Deviations (reported, not hidden)

1. **Rubber Band is called directly, not through `pyrubberband`.** The reasons are the 16-bit clipping and the extra full-length copies, described above. Nothing was added beyond the approved dependencies.
2. **The filter runs in the callback, like the EQ.** I read the stop condition "no DSP, curve, or filter math inside the audio callback" as a ban on computing coefficients or curves there, which the callback never does. It indexes a prebuilt table and runs the filter. No filter can work without running in the audio path at all.
3. **Key lock cannot swap in faster than the stretch.** R3 takes about 17 s for a 3.5-minute track. The autopilot's cue lead is two phrases, which covers that. An immediate manual load resamples until the copy arrives.
4. **Memory while a deck plays a stretched copy.** The unstretched source stays referenced as long as that copy does, about 74 MB for a 3.5-minute track, so key lock can be turned off without re-decoding.
5. **Offline soaks still resample.** They outrun the stretch worker, so every load resampled (18 of 18). Stretching itself is covered by tests and renders.
6. **`pyrubberband` 0.4.0 is installed but unused.** It was installed during measurement and can be uninstalled.

## Phase 1: beatgrid, loudness, supervisor audit

### What changed

- **The supervisor audit's root cause is fixed.**
  - `RATE_A` was being assigned as an absolute rate, which reset every outgoing deck to 1.0 mid-blend. It is now a multiplier on the rate the deck had at transition start.
  - An abort restores the matched rate.
  - The supervisor ignores a deck playing backwards.
  - Interventions: 527 → 0.
- **Beatgrid correction.** Halve, double, nudge, tap and set-bar-1 work from both the REPL and the UI. Corrections persist, and survive re-analysis.
- **Tempo ambiguity.**
  - Onset agreement is scored at the detected tempo, half and double.
  - A track is flagged when double scores ≥ 85% of base *and* the double is itself at most 180 BPM.
  - The library shows a REVIEW badge, and the selector applies a penalty.
- **Loudness.**
  - Integrated LUFS, file true peak, and true peak as played through the EQ.
  - Gain to −14 LUFS is applied at load, capped on the higher of the two peaks.
  - The limiter knee moved 0.70 → 0.90. Limiting deeper than 1 dB is logged.
- **Cache schema v7.** Entries from v5 and v6 upgrade in place.

### Acceptance criteria

| Criterion | Result | Measurement |
|---|---|---|
| All four grid corrections work from UI and REPL, and persist | PASS | automated tests |
| Manual corrections survive re-analysis | PASS | BPM within 1e-6, bar 1 within ±2 ms |
| A half-time-detected track is flagged ambiguous | PASS | synthetic 150 BPM read at 75 is flagged; real library flags 2 |
| Master never exceeds 1.0 before the limiter, 20-minute run | PASS (on the 2nd attempt) | peak 0.886; the first run failed at 1.0249 |
| Limiter applies under 1 dB in normal playback | PASS | 0 blocks limited |
| Written report of the intervention distribution | PASS | 527 → 0 |

### Deviations

- **The ambiguity rule is restricted to plausible doubles.** Unrestricted, it flagged 59 of 96 tracks.
- **The loudness cap uses the played peak.** As a result, 67 of 96 tracks land below −14 LUFS, in the range −17.66 to −14.00.

## Phase 0: disk footprint

All 5 criteria pass:

- The cache is 63.2% smaller.
- A 30-minute run writes 0.175 MB.
- `clean` lists everything and deletes only after confirmation.
- `analyze` is a no-op on an already-cleaned library.
- The suite passes: 717 tests.
