# Blockers

Acceptance criteria that could not be made to pass after two attempts, with the failure output. Appended as they occur; never silently carried forward.

## Phase 2 — "Zero allocations in the callback, verified with a profiler" (strict reading)

**Status:** partially met. It passes under the standard the test suite has always used, but fails the literal reading. The literal fix needs work that is out of scope.

**What passes:** no allocation persists. Measured with tracemalloc around `Engine.callback`, 512-frame blocks, two decks playing, as net bytes per block (growth over 800 blocks minus growth over 400):

| Case | Net bytes / block | Largest short-lived allocation in one callback |
|---|---|---|
| EQ only (before any Phase 2 feature is active) | -1.33 | 60,963 B |
| Filter sweep, knob moving every block | -1.83 | 60,944 B |
| Filter held at high-pass, resonance 1 | -1.53 | 60,944 B |
| Key-lock buffer swap every 50 blocks | -0.58 | 60,944 B |

The filter and key lock add **no** allocation over the pre-existing callback: the transient peak is identical. `tests/test_phase2_audio.py::test_a_resonant_filter_sweep_allocates_nothing_per_block` enforces it.

**What fails:** the callback is not allocation-free in the strict sense. Every block creates short-lived arrays, about 61 KB at the peak. `scipy.signal.sosfilt` returns a new output array and a new state array on every call and has no `out=` parameter. The deck's three-band EQ has made four such calls per block since v1, and the new filter uses the same function.

**Attempts:**
1. Built the filter to add nothing beyond the existing mechanism. Coefficients come from a prebuilt table, and numpy work goes through `out=`. Result: no added allocation, measured above; the `sosfilt` temporaries remain.
2. Looked for an allocation-free IIR within the allowed dependencies. `scipy.signal.lfilter` and `sosfilt` both return new arrays. A recursive filter is inherently per-sample, and a Python per-sample loop is roughly 100× too slow for real time. Nothing in numpy or scipy runs a biquad in place.

**What it would take:** a compiled, per-sample DSP core (C, or Numba/Cython) that writes into preallocated buffers. That is the "compiled DSP core" item in OUT OF SCOPE, and it would also add a dependency beyond pyrubberband, pyloudnorm and scipy, which needs approval.

## Phase 3: "Section labels verified against 10 manually annotated tracks" (real tracks)

**Status:** met on synthetic ground truth only. Verifying against real music needs human annotations, and none exist in the project.

**What passes:** 10 synthetic tracks, each built with a known layout (`tests/synth.py:STRUCTURED_LAYOUTS`) and known sung sections. They are checked by `tests/test_phase3.py`.

- Sections, prototype run: 44 of 45 boundaries found within 2 bars, with no false boundaries. After the build-slope fix, bar-label accuracy is predicted to be 99.1% (up from 89.7%). The test suite measures the final figure.
- Vocal bars: precision 100% (205 true positives, 0 false positives) and recall 95% (11 false negatives).

**What is not verified:** accuracy on real tracks. I cannot annotate by listening. A sanity run on 5 library tracks looked like this:

- **Section labels:** plausible. For example, "Animals" came out as intro 0–16, then alternating drops and breakdowns, then outro 152–161.
- **Vocal detection:** its thresholds were tuned on synthetic voices, and it clearly under-detects dense real mixes.

  | Track | Bars flagged as vocal |
  |---|---|
  | Don't Let Me Down | 26.8% |
  | Levels (radio edit) | 25.0% |
  | Lean On | **4.2%**, though it is vocal throughout |
  | Levels × Slide | 1.9% |
  | Animals | 1.9% |

  So the vocal-clash rule will currently miss many real clashes. The supervisor logic itself is tested and does reject clashes, but the vocal bar ranges it is given are not trustworthy on real music.

**Attempts:**
1. Tuned on synthetic ground truth: flux alone, then flux plus band share.
2. Checked the result against real tracks. Flux alone would flag nearly every real bar (real flux runs 0.23–0.36 against a threshold of 0.11); flux plus band share under-detects. A real-music threshold cannot be set honestly without labelled bars.

**What would unblock it:** bar-range annotations for 10 library tracks. Mark each section (intro/build/drop/breakdown/outro) and each vocal range. With those, the thresholds can be re-tuned and the criterion checked on real music. The test harness is already written.

## Phase 2 (SPEC §2, current brief): "Agreement with the operator's own annotations on 10+ tracks"

**Status:** open. The measuring side is built and tested; the annotations are the operator's to make, and none exist.

**What exists:** `python -m djai annotate <folder> [--apply] [--report out.json]`. One JSON file per track: `{"track": "<title or id>", "sections": [{"label", "start_bar", "end_bar"}], "vocal_bars": [[start, end]]}`, with bars counted from the first downbeat and end-exclusive. It reports bar-label accuracy, boundary recall and precision within 2 bars, and vocal precision and recall per bar, and it lists every disagreeing bar range rather than only counting them. Agreement is always measured *before* `--apply` records the annotations as authoritative corrections. `tests/test_understanding.py` covers the report, the apply, and a correction surviving a forced re-analysis. The synthetic ground truth (10 tracks, `tests/test_phase3.py`) still passes.

**What is not verified:** agreement on real music. The Phase 3 blocker above (vocal thresholds tuned on synthetic voices) still stands, and the new vocal uncertainty figure is a floor, for the same reason.

**What would unblock it:** annotation files for 10 or more library tracks in one folder, then `python -m djai annotate <folder> --report scratch/annotation_report.json`. Run it without `--apply` first, so the report compares against what analysis produced.

## Phase 3 (current brief): the Phase 2.3 fuzz criterion regressed — "1,000-payload fuzz ... zero artifacts"

**Status:** RESOLVED on 2026-09-23 with option (a), which the operator chose. `Deck._run_filter` now takes a filter move that crosses the detent over two blocks: first to the centre, then to the target. The replayed jump drops from 6.05e-3 to 8.0e-4. The fuzz passes with a worst second difference of 3.60e-3 (pre-Phase-3: 3.58e-3). The regression test is `tests/test_deck.py::test_a_filter_move_across_the_detent_is_spread_over_two_blocks`, and it fails on the pre-Phase-3 deck. The history below is kept for the record.

**Original status:** failing, narrowly. The cause is a defect that predates Phase 3. Fixing it touches signed-off Phase 2 code, so the fix is the operator's call.

**What fails:** `tests/test_actions.py::test_1000_random_payloads_never_raise_and_never_click`. The worst second difference is **5.17e-3 at payload 438**, against a bar of 5e-3. Before Phase 3 the worst was 3.58e-3, at payload 508.

**Root cause:** at payload 438 an action-language filter move sends deck A's filter from **−0.197 (low-pass) to +0.927 (high-pass) within one block**, crossing the detent and switching filter side. Replaying that jump on a bare deck (105 Hz tone, gain 0.875, rate 1.0732, resonance 0.306) gives these results over 8 block phases:

| Deck | Worst second difference |
|---|---|
| Pre-Phase-3 (`scratch/backup_pre_phase3`) | **6.05e-3** |
| Current | **6.05e-3** (identical) |

So the step is latent in the Phase 2 filter. Phase 3 did not create it. Phase 3 changed which states the fuzz's random path visits, because shapes are now generated where presets used to be, and the path now reaches this jump.

**Attempts:**
1. The first new failure the fuzz found (4.6e-2 at payload 567) was a different root cause, and it is fixed. A live deck at full gain that reached the end of its audio stopped dead in one sample. `deck.py` now fades out the last 5 ms, 1024 frames before the end, on a smoothstep curve measured on the fractional position. The regression test is `tests/test_deck.py::test_a_deck_reaching_the_end_of_its_audio_fades_rather_than_clicks`; the pre-Phase-3 deck fails it at up to 0.305.
2. The filter step was isolated and shown to be identical on the pre-Phase-3 code. It has not been fixed, because both fixes are outside Phase 3.

**Options:**
- (a) Spread a side-crossing filter move over two blocks in `Deck._run_filter`. This is a Phase 2 DSP change.
- (b) Have the action supervisor repair any one-step filter move that crosses the detent into a two-step trajectory. This is a Phase 2.3 repair rule.
- (c) Accept 5.17e-3 as a known marginal case.

## Room microphone input device (Phase 4, SPEC §5) — deferred by the operator, 2026-09-24

The room mic is built up to the device and no further: `djai/room.py` has `RoomMic` (off by default, `ROOM_MIC_ENABLED`), the same proxies as the master output, and a `signal_quality` measure against the master. Blocks arrive through `RoomMic.feed(block, engine_frame)`. Nothing in the program opens an audio input device, because adding one is a stop condition in the brief. The operator chose to defer it.

What adding it would take: an input stream (sounddevice) whose callback copies blocks into a ring, stamped with the engine frame, and a reader that calls `feed`. The closed loop never acts on the mic: `tests/test_closed_loop.py::test_disabling_the_room_mic_changes_nothing_but_signal_quality` holds that line.

## Phase 6b: pitch-locked tempo rides. Dropped at the probe, 2026-09-24

**Status:** not built. Probe check (a) failed, and by the brief's rule the fix leaves the phase. The source is untouched (the pre-phase copy is in `scratch/backup_pre_phase6b/`).

**The defect is real and bigger than rides.**
- Every `SetPitch` step moves a key-locked deck's rate while it keeps playing a copy stretched to the old rate, so the pitch shifts by `rate / stretch_rate`.
- `_schedule_master_glide` does this after nearly every hand-over: up to 16 steps, one per bar, back to 1.0. The pitch is only restored when the last step swaps to the source.
- Measured over 27 logged glides (soak and session logs): peak detune 27 cents at the median, 112 cents at p90, 144 cents at worst. 70% of glides exceed 20 cents.
- Tempo rides (`_schedule_tempo_ride`, gaps of 8-14%) have the same mechanism, up to 8 steps at least 2 bars apart.

**Probe (a), timing** (`scratch/phase6b/probe_timing.py`, 3 real tracks):
- A full-track Rubber Band stretch takes 15.8-20.6 s, which is 8.1-11.2 bars at the track's tempo.
- Steps land every 1 bar (glide) or at least every 2 bars (ride), and there is one stretch worker. Pre-stretched swaps per step would arrive about 10x too late.
- Checks (b)-(h) were not run, because (a) alone rules the design out. Two of them are already covered by existing code: position mapping and seam crossfades both happen in `Deck.swap_audio`.

**What it would take (each is the operator's decision):**
1. **Streaming time-stretch.** Stretch block by block on a worker ahead of the playhead, not whole tracks. This is the "streaming stretch" deferral from Phase 1. It likely needs a new dependency: a real-time Rubber Band binding, or a WSOLA library such as audiotsm. Adding a dependency needs approval.
2. **Windowed copies.** Stretch only the next few bars for each step, in parallel child processes. That means new buffer-lifetime logic in the deck and extra memory pressure on a 16 GB machine that already reaps background jobs. Unmeasured.
3. **Accept it.** The glide's detune is slow, and it is restored at the end of every glide.

**Option 1 research, 2026-09-24.** Candidates were installed only in a throwaway venv. Nothing was added to dj-ai. Probes: `scratch/phase6b/probe_streaming.py` and `probe_r3_sync.py`. Each replays a real master glide (1.05 -> 1.00, 16 steps, one per bar at 128 BPM) and changes the ratio live, block by block.

| Candidate | Pitch, ±5 cent bar | Beat timing vs ideal (constant latency removed) | CPU per s of audio | Latency |
|---|---|---|---|---|
| **pylibrb 0.1.2, Rubber Band R3 real-time** (GPL-2.0, Windows wheel) | 656/658 windows in; worst 19.6 c in one 0.1 s blip at the last step | worst 1.1 ms | 0.09 s | 46 ms |
| pylibrb, Rubber Band R2 real-time | 26 c throughout (p99) | worst 1.4 ms | 0.04 s | 23 ms |
| python-stretch (Signalsmith, MIT) | 86 c: it transposed rather than stretched as bound | frames 19 ms | 0.05 s | 120 ms |
| today (resampled glide) | 79 c | — | — | — |

- **Verdict:** R3 real-time meets the pitch and timing bars.
- **What blocks integration** is the engine, not the library. A deck maps position to its buffer through one constant `stretch_rate`, and the callback may not run Python or allocate. So streaming needs either a worker-filled ring ahead of the playhead, or a deck time-map for variable-rate renders. Jumps, loops and supervisor nudges invalidate either one. That is its own design and probe.


**Correction, 2026-09-24 (found while soaking the pylibrb build).** The "27 logged glides, peak detune median 27 c / max 144 c" figure above is wrong. Those glides were logged but never played:
- At every autopilot hand-over, `cli.py` schedules the master glide (`_schedule_master_glide(other)`, about line 4623), then about 20 lines later calls `_drop_unlanded_ride()`. That cancels every command on the shared ride token, including the glide it just scheduled.
- Evidence: session_20260924_141301 logs 20 `master_glide` but only 2 `tempo_ride_step`. A traced soak showed the glide's ramp requested and rendered in 2.2 s, and no glide `SetPitch` ever reached `Engine._apply`.
- So after a hand-over the deck keeps its matched tempo on a correctly pitched copy. There is no drift from glides; instead the set never glides back to the incoming track's own BPM.
- Tempo rides do land. Before this phase they left the deck detuned by the whole ride until the track ended.
- This pre-dates Phase 6. Fixing it (drop the old ride before scheduling the glide) changes live tempo behaviour and awaits the operator's decision.


**Resolved, 2026-09-25.** Phase 6b was rebuilt on pylibrb ramps (operator-approved dependency, `keylock` extra), and the glide-cancel bug is fixed. Glides and rides now play at original pitch. See scratch/phase6b/report.md.

## Phase 7a (sound and harmony): deferred at sign-off, 2026-10-03

**Status:** every acceptance criterion met; the operator signed the phase off. These were accepted as deferrals, not failures. Full report: `~/.gstack/projects/write_ibpgw0r/phase7a-report-20261002.md`.

- **Drop and structure understanding (to 7b).** "Real" and "strongest" drops are a loudness heuristic on the full mix: a jump of at least 5 dB into bars at or above the track's median. 89 of 262 drop markers qualify, labelled drops can still be wrong, and a vocal-only breakdown reads as quiet.
- **Off-beat librosa grids.** The librosa-fallback downbeat estimator keeps the phase it was tuned on (`ponytail:` in `analysis._estimate_downbeats`). Beat This! and manual grids override it, so the crate is unaffected. Belongs with grid work.
- **Key-detection accuracy is unmeasured.** 0 of 105 files carry a key tag, so Krumhansl stays.
- **The set planner does not use tier 2** (`planner.plan_set` calls `rank_candidates` without `key_shift`, so it defaults to False).
- **Deck A's bass and drum stem strip-down is retired** (operator A/B on #3 and #5: the separated remainders sounded watery). The low end changes hands through the EQ swap. Voice handoffs, short acapellas and incoming-deck stem moves stay.
- **Cache schema v11.** Pre-v11 sidecars are stale (per-beat features a beat late) and are re-analysed by `analyze`. A manually corrected or imported grid, its cues and a corrected structure are carried over from the old entry. Housekeeping lists stale sidecars as reclaimable.

## Phase 7b (understanding): deferred at sign-off, 2026-10-08

**Status:** signed off by the operator at the round 5 behaviour ("signed off at round 5, choice a"). These items were accepted as deferrals, not failures. Full report: `~/.gstack/projects/write_ibpgw0r/phase7b-report-20261005.md`.

- **Vocal-handoff timing (to 7c, choice A).** On ear-check pairs #1, #8 and #9, deck A's voice is still cut a little. On #11, deck B starts mid-vocal. The timing is a trade-off between a cut line and a gap with no voice. Rule tweaks in rounds 3 and 6 traded one for the other, so 7c builds this from operator feedback.
- **#12, drop entry under lyric_hook (7c candidate).** The lyric_hook reason now low-passes Body Talk's drop entry. The operator preferred the plain blend. The round 6 fix was reverted with the rest of round 6.
- **Lyric cues 86.6% within 150 ms of a stem onset**, against the brief's 90%. Accepted by the operator (decision 4). The shift-sweep timing gate passes at 92.1%.
- **8 tracks have untrusted words** (4 misread languages, 4 vocal chops or bleed). They keep 7a's stem-level exits.
- **A continuous singer** (Where Them Girls At, pair #1) has no word gap to hand over in.
- **Transcription is a manual batch.** New tracks get sung words only when `scratch/phase7b/transcribe.py` runs (the asr stage in `scratch/phase7b/asrvenv`, then `align`), followed by `analyze`. Re-separating stems (`stems --force`) makes a track's words stale until it is transcribed again.
- **Found after sign-off (doc review, 2026-10-08), carried to 7c by the operator:**
  - **The energy floor does not read bass content live.** `transition.floor_bars` gained `a_bass`/`b_bass` (D24), but its two live callers (`transition.repair_floor`, `cli._floor_stem_moves`) do not pass them, so the floor still counts EQ and gain only. Wiring it in changes how blends sound, so it needs an ear check.
  - **Vocal cues are not re-measured when stems arrive.** A track analysed before its stems gets `vocal_cues` with no hook, and `analysis.needs_vocal_cues` re-measures only when words appear. The current crate is unaffected: every track had stems when its cues were measured.

## Stretch temp files pile up when a run is killed (found 2026-10-08)

`deck.time_stretch` writes each Rubber Band input/output pair to `cache/_stretch/` and deletes it after reading it back. A process killed mid-stretch (a timeout, the memory reaper, a crash) never reaches that delete, and `djai clean` does not look in `cache/_stretch/`. By 2026-10-08, 1,697 orphans had piled up, taking 68 GB of the project's 84 GB. They were deleted at the operator's request. Fix candidate for 7c: have `housekeeping.find_reclaimable` list `_stretch` files owned by no running process (the file name starts with the writer's PID), or clear the folder at startup.

## Live sets 2026-10-14 and 2026-10-20: resyncs and a silent fallback

### Hard resyncs on 2026-10-14. RESOLVED 2026-10-20

`logs/session_20261014_200847.jsonl` logged 9 hard resyncs in three clusters. The 7b report's "0 hard resyncs in every soak since" held for the soaks only: they never drew these cases. There were three causes:

1. **Drop-aligned entries put the bar lines a beat or two apart, and the supervisor corrected them.**
   - Since 7a D18, drops are aligned to the beat, so deck B's bar lines can sit 1-2 beats off deck A's on purpose.
   - `supervisor._baseline_offset` held deck B to whole bars, read the offset as drift, and jumped it mid-blend: Hotel Room Service +952 ms (2.000 beats), The Groovy Cat +472 ms (1.000 beat).
   - **Fix:** it now holds the beat, not the bar (operator choice A).
2. **Levels' cues are off its grid.**
   - All six of its hot cues sit 0.242 beat (115 ms) after its hand-corrected grid.
   - **Fix:** `cli.arm_transition` now starts deck B on the grid beat nearest its entry, whatever the entry came from (operator choice A).
3. **A late `Resync` lost its lateness.**
   - The engine applied it up to one block (46 ms) late and dropped the difference, so every resync repeated each bar at -20 to -46 ms until one landed under 20 ms.
   - **Fix:** it is now compensated, as `LoadTrack` already was.

**Tests:**
- `tests/test_engine.py::test_a_late_resync_lands_where_it_would_have_on_time`
- `tests/test_supervisor.py::test_a_deck_entering_a_whole_beat_off_the_bar_is_held_there`
- `tests/test_supervisor.py::test_a_deck_entering_between_beats_is_detected`. It replaces `test_a_deck_entering_off_the_bar_grid_is_detected`, whose contract changed.
- `tests/test_phase3_stems.py::test_an_off_grid_hot_cue_entry_starts_on_the_beat`

Each failed on the pre-fix code.

**Checked live:** the 2026-10-20 set had 0 resyncs. That includes the same Levels hot-cue entry and two drop-aligned entries.

**Backup:** `scratch/backup_pre_resync_20261020/`.

### The fallback stayed silent after the stream died. RESOLVED 2026-10-20

`logs/session_20261020_133342.jsonl`:
- The output is device 3, the Dell AW2521H monitor's audio over HDMI/DisplayPort through DirectSound. Its stream stopped 5 s after an operator stop. The callback raised nothing, so the device dropped out under PortAudio.
- The watchdog ignored that nothing was playing and handed over to the fallback player.
- The fallback reopened only device 3, which was still gone, so no music played. The session log still said "master output handed to the fallback player".

**Fix:**
- `fallback.py` tries the engine's device, then the system default.
- `fallback_engaged` now records which device the fallback got, or `NO OUTPUT` with every error.
- A fallback that found no device retries every 2 s.
- With both decks stopped, a dead stream is not covered. It is reopened (`Engine.reopen_stream`), so the next PLAY is heard, and each attempt is logged as `audio_stream`.
- `Engine.running` no longer raises on a closed stream.

**Tests:** five in `tests/test_fallback.py`, each failing on the pre-fix code.

**Suite:** 59/59 files, 1,544 passed.

**Not verified on hardware:** a real device dropout cannot be staged in a test.

**Backup:** `scratch/backup_pre_fallback_20261020/`.

**Advice:** pick a WASAPI device or a USB interface over the monitor's HDMI audio (`python -m djai devices`, then `--device`).

### Fixed 2026-10-22: underruns just before an autopilot arm (found 2026-10-20)

**Evidence:**
- **2026-10-14:** 7 underruns, every one within 0.5 s of a `set_plan` run or a heavy arm, all in the first 5 minutes.
- **2026-10-20:** 6 underruns, three of them 1 s before an arm (17:39:31, 17:41:47, 17:43:33 UTC).

**Likely cause:** transition planning on the main thread starving the audio thread, probably by holding Python's GIL (the lock that lets only one thread run Python at a time).

**2026-10-21:** 2 underruns in 12 min, 1 heard by the operator. Both came 0.1 s before `set_plan`, not at an arm. The suspect is `Session.replan`, which re-plans the set on every cue.

**Measured** (`planner.plan_set` on the crate, with a 5 ms sentinel thread):
- 1208 ms cold, then about 195 ms per run.
- The worst stall another thread sees is 17-24 ms, against the 46 ms block.

So the planner alone stays within budget. Planner plus the callback's own mixing, on a busy machine, can overrun it.

**Status:** try `AUDIO_BLOCKSIZE=3072` first (70 ms per block, still inside the 100 ms panic budget). Code changes only if underruns are still heard at that size.

**2026-10-22:** smoke test on the real cache, one AI transition each, booth page open:
- At 2048: 2 underruns, 0.1-0.3 s after `track_cued` and just before `set_plan`.
- At 2048 with no browser page: also 2, at the same points. The UI does not cause them.
- At 3072: 0 underruns from session start to end.

**3072 is rejected:** it breaks the PANIC budget. A cut is silent on the second block after it is submitted:
- At 2048, that is 2 x 46.4 = 92.9 ms.
- At 3072, it is 139.3 ms, and `test_phase4.py::test_panic_still_cuts_in_under_100ms_with_a_loop_and_pitch_engaged` fails.

Any blocksize above about 2200 frames misses 100 ms, so the default stays 2048.

**Next:** fix the cause rather than the buffer. Stop set planning (`Session.replan`, `set_plan`) stalling the audio callback; the likely mechanism is the GIL. This is planner/engine work.

**Cause, measured 2026-10-22.** Six profiled runs of the real app on the 105-track cache, three AI transitions each, booth page open. Each run used timers around each cue step, PortAudio's own callback timestamps, and a 5 ms sentinel thread that samples every thread's stack when it wakes late.
- Every underrun landed inside `planner.plan_set`, at startup (`start_first_track`) and after every cue (`cue_next`, then `_after_cue`, then `replan`).
- `plan_set` is about 140 calls to `selector.rank_candidates`: roughly 220 ms of pure Python in one burst.
- The stretch worker (writing its temporary WAV), the ramp worker and the UI socket were busy at the same moments.
- The callback itself took under 1 ms. It arrived 230-290 ms late, by both our clock and PortAudio's: it was waiting for the GIL.
- A 1 ms thread switch interval did not help (2 underruns, 246 ms gap). There is no single hot spot to optimise away: the time is spread over many small scoring functions.

**Fix.** `plan_set` sleeps `PLAN_YIELD_S` (1 ms) after each ranking, which hands the GIL over at fixed points. The plans it makes are unchanged, and a test checks this.

| Run (2048 frames) | Underruns | Worst callback gap |
|---|---|---|
| before (3 runs) | 2, 2, 3 | 239-249 ms |
| with the pause (2 runs) | 0, 0 | 83-84 ms |
| same machine state, pause disabled (control) | 0 | 236 ms |

In the last three runs, about 15% of callbacks arrived 80 ms apart. The control run had it too, with the pause off, so this is the machine's audio stack, not the change. It caused no underruns.

**Ceiling.** Each plan now takes about 140 ms longer, on the autopilot thread. If the crate grows enough for the pauses to add up, plan in a separate process.

### Open: a requested `drop_swap` with no drops to align runs a plain swap (found 2026-10-20)

- With the style forced to `drop_swap`, Animals -> Maps and Maps -> Forever logged "drop alignment unavailable, placed on a phrase" and ran an 8-bar swap from Maps' mix_in.
- The operator marked Animals -> Maps "didn't work".
- **7c candidate:** say so at the prompt, or choose another style.

### A rate clamped to the stretch limit was refused. RESOLVED 2026-10-21

`logs/session_20261021_140206.jsonl`:
- `arm_transition` clamps deck B's rate to exactly 1.08. Its sibling `_rate_for` stays 1e-9 inside the limit, for the reason that follows.
- The supervisor checked `abs(rate - 1.0) > 0.08`, and `abs(1.08 - 1.0)` is `0.08000000000000007`.
- Loading Feels Great onto deck A was refused 309 times in 2.5 minutes.
- Gyal You a Party Animal ran out, and `recovered_from_silence` cut to the cued track.

**Fix:** `supervisor._beyond_stretch` gives the `LoadTrack`, `StartTransition` and `SetRate` checks a 1e-9 tolerance, as the pitch check already had. Every caller may now clamp to the limit.

**Test:** `tests/test_supervisor.py::test_validator_accepts_a_rate_clamped_to_the_stretch_limit`, which failed on the pre-fix code with the live message.

**Backup:** `scratch/backup_pre_ratecap_20261021/`.

### Evidence for 7c: a bass hole at a bar-0 swap (found 2026-10-21)

**Blend:** Bailando -> Gyal You a Party Animal, an LLM design with `low_swap_bar: 0` over 1 bar on an `equal_power` curve.

**What the preview critic measured:**
- `low_dip_db` -13.57.
- `loudness_dip_db` 2.53.

**What the operator heard:** "empty space".

**Why nothing caught it:**
- Deck B's bass is present from its mix_in, so `bass_handover` (D24) has nothing to move.
- The gap is deck A's bass removed while deck B's fader is still nearly closed.
- This is the "energy floor does not read bass" item from 7b: `floor_bars(a_bass=, b_bass=)` is not passed by `repair_floor` / `_floor_stem_moves`.
