# To-do run progress

Branch `todo-run`, worktree `.claude/worktrees/todo-run`, started 2026-10-24
from master `00e0196`. A new session resumes from the first unticked item.
Status values: done / done-needs-listening / partial / skipped / needs-operator.

Mixxx studied: https://github.com/mixxxdj/mixxx at
`2f4234b03fe481e8971b6c6c9458abe6b0bdffc3` (shallow clone in
`C:\Users\write_ibpgw0r\Desktop\mixxx-research\mixxx`, outside the repo).

## Section 0 — Mixxx research
- [x] 0.1 Shallow clone, commit hash recorded — **done** — Mixxx 2f4234b0 cloned shallow to Desktop/mixxx-research/mixxx (commit: d757ba6)
- [x] 0.2 Subagent study of topics a–i — **done** — three read-only subagents covered a-c, d-e, f-i; findings in docs/mixxx-research.md (commit: c0a7b89)
- [x] 0.3 docs/mixxx-research.md — **done** — docs/mixxx-research.md, 9 sections with Mixxx paths, item links, adopt/not-adopt (commit: bc9126d)

## Section 1 — Make the controls work
- [x] 1.1 Diagnose dead knobs/faders, root cause — **done** — root cause in Notes: a74a50e left knobs/faders as handler-less divs and dropped dragmath.js; fixed at the root in 1efa34e (pre-run); verified by elementFromPoint hit-test + harness (commit: a895890)
- [x] 1.2 Wire every mixer control end to end — **done** — built in 1efa34e/fd6b310/00e0196 (pre-run); harness round trip: every EQ, filter, channel fader, crossfader and master fader drag -> ok ack + feed value; wheel, arrows, double-click reset pass (commit: 8e102cc)
- [x] 1.3 Gain/Trim (or disabled with tooltip) — **done** — engine has no gain stage; Gain shown disabled with title 'Not supported by the engine yet' (1efa34e), asserted by harness and test_ui_controls; no page DSP built (commit: c3b99cd)
- [x] 1.4 Play/Pause and CDJ Cue — **done** — Play/Pause + CDJ Cue in b6a91cb (pre-run): paused sets cue at playhead, playing returns to cue and pauses; hold-to-preview not supported (needs an engine transport state, see mixxx-research b); harness transport check passes (commit: 7dcfe4f)
- [x] 1.5 Takeover through the existing override — **done** — a hand on any deck control runs takeOver(d) through UIServer.hold_automation (1efa34e); MANUAL on strip and deck; Resume AI clears it; harness asserts both (commit: e942e5c)
- [x] 1.6 Channel meters from state — **done** — meters read per-deck and master peaks from the 20 Hz state feed, with fall-back and peak hold in app.js (commit: 049cfb1)
- [x] 1.7 Drag a track onto a deck loads it — **done** — library/plan/Up next rows drop onto a deck or its lane and send load (dbd1905); harness drag-load + collapsed-lane drop pass (commit: d7b6eb5)

## Section 2 — Layout and polish
- [x] 2.1 Loaded deck readouts — **done** — 501dbfd (pre-run): title + artist (artist shown when the tag exists), BPM in digit cells, Camelot key, elapsed/left, Cue/Play, waveform; empty deck keeps the dashed .empty drop zone (todo-1440-*.png) (commit: 827b970)
- [x] 2.2 Mixer as primary zone — **done** — ea5ef04/e9315c4 (pre-run): wider mixer, knobs with pointer line and centre detent, strip order Gain/Hi/Mid/Low/Filter with meter+fader, master + Limit between strips, crossfader under both (commit: 17ec5ef)
- [x] 2.3 One Upcoming panel — **done** — 32d921d (pre-run): one Upcoming panel, AI next + plan, Up next drop target, library search; chips and free-text input kept (commit: a41bfc4)
- [x] 2.4 Take over A/B grouped and prominent — **done** — 82833bb (pre-run): Take over A/B lead the override row in deck colours, Lock/Skip/Redo quieter (commit: 2ae2099)
- [x] 2.5 Waveform zone collapses when both decks empty — **done** — aa913ea (pre-run): both decks empty folds the waveforms into a short drop strip; harness waves-empty/restored shots + drop test (commit: 01f70e1)
- [x] 2.6 Cut/Stop labels and tooltips — **done** — c6a2150 (pre-run): Cut 'Mute both' and Stop 'Rewind, hold AI' with titles stating each endpoint; PANIC the largest red block (commit: bb5023f)
- [x] 2.7 Drift next to deck info — **done** — 82833bb (pre-run): drift reads under the incoming deck's tempo; harness drift shot (commit: e11d498)

## Section 3 — Measure analysis against a reference
- [x] 3.1 Import KEY from Serato tag / rekordbox Tonality — **done** — rekordbox Tonality + Serato ID3 TKEY parsed by to_camelot (Camelot/Open Key/names, cents dropped) into ta.camelot/key_name with key_imported carried through re-analysis; tests/test_key_import.py 29 passed, test_phase5_import 13 passed (commit: 7fd494f)
- [x] 3.2 Scoring command — **done** — python -m djai score {rekordbox,serato} <path>: per-track + overall key exact/compatible, BPM within 0.1 with double/half/3:2/2:3/4:3/3:4 apart, downbeat within 20 ms; read-only; tests/test_reference_score.py 11 passed (commit: 25453e7)
- [x] 3.3 Run scoring or write operator steps — **needs-operator** — no library track carries a reference tag and no XML/_Serato_ exists; exact operator steps in Notes (analyse in rekordbox or Serato DJ Lite, then djai score) (commit: 68dbfd7)

## Section 4 — Transition sound
- [x] 4.1 Renderer lines up drops — **done-needs-listening** — render_transition places drop_swap/double_drop with the live drop rules (Session._drop_frames/_drop_entry_frame, 8-bar min run-up); flag RENDER_ALIGN_DROPS; Wild Ones->Animals renders in renders/ab/4.1 (0 limited, 0 overlap before/after); tests/test_render_drops.py 5 + test_render 11 passed (commit: c21d422)
- [x] 4.2 filter_sweep bass hold — **done-needs-listening** — B's low band held until the first bar line after A's HP passes FLOOR_HP_HZ (bar 3 of 8); flag TRANSITION_FILTER_SWEEP_BASS_HOLD; bass overlap 1->0 bars on both pairs, limiter 0->0; test_transition_library 54, phase2 filter 7, test_transition_sound pass (commit: 949e112)
- [x] 4.3 double_drop together, one bassline — **partial** — deck B's bassline only (already); both decks 0.62 -> 0.69 (+0.9 dB), flag TRANSITION_DOUBLE_DROP_LOUDER. Full level measured 121 limited blocks (0.8/0.8: 5) and conflicts with the high-energy tests that pin equal headroom; renders/ab/4.3 notes table. Listening needed (commit: 3251000)
- [x] 4.4 echo_out ~4 bars, synced, natural tail — **done-needs-listening** — send shut on the bar line, 1-beat repeats at feedback 0.65 ring ~3 bars past it (~4 bars of echo); window stays 2 bars (pinned by test_designed_transitions); per-style feedback armed on the control thread; flag TRANSITION_ECHO_OUT_TAIL; limiter 0->0, overlap 0->0; transition_library 54 (incl. echo allocation), engine+designed 94 pass (commit: 3fa713e)
- [x] 4.5 backspin < 1 s, accelerating — **done-needs-listening** — spin over last 1.5 beats (0.70 s at 128), squared rate curve to -1.4x, linear fade; peak reverse rate kept at -1.4 by the pinned high-energy tests; flag TRANSITION_BACKSPIN_FAST; limiter 0->0, overlap ref 1->0; test_high_energy 68 + test_transition_sound pass (commit: 0038789)
- [x] 4.6 noise_riser gated, builds, clean hand-over — **done-needs-listening** — riser cut into pulses on deck A's grid (quarters, then eighths, sixteenths for the last quarter), rendered at arm time from BPM + start offset; one-block cut on the hand-over downbeat; flag TRANSITION_RISER_GATED; limiter 0->0, overlap 0->0; riser tests across 7 files + test_transition_sound pass (commit: 6b582d1)
- [x] 4.7 drop_swap / beat_repeat_in / loop_roll_out hold Deck B — **done-needs-listening** — B silent until A's gesture's last stretch, then rises under an opening low-pass (drop_swap/beat_repeat_in from 0.75, loop_roll_out from 0.5 with the bass swap moved to the release bar); continuous per the pinned lane-step limit; flag TRANSITION_HOLD_INCOMING; limiter 0->0, overlap unchanged; test_high_energy 68 + test_transition_sound pass (commit: 332de71)
- [x] 4.8 bass_swap on a phrase line — **done-needs-listening** — low end hands over on the 8-bar line nearest the midpoint, later on a tie (24 bars: 12 -> 16); faders unchanged; flag TRANSITION_BASS_SWAP_ON_PHRASE; pinning test test_the_precomputed_bass_swap_matches_the_original_curve updated (reason in commit); limiter 0->0, overlap 0->0; library 54, render 11, designed 64, engine 30, integration 23, preview 44 pass (commit: 93a996e)
- [x] 4.9 Energy floor gets a_bass/b_bass — **done-needs-listening** — repair_floor (3 callers) and Session._keep_the_floor pass a_bass/b_bass to floor_bars; guard keeps a bass-aware repair only if it adds no two-bassline bar (first measurement: Rock Your Body->Down +1 overlap bar, fixed); flag TRANSITION_FLOOR_READS_BASS; 6 rendered pairs sample-identical, 68/600 sweep cases change params; Bailando bar-0 hole not fixable by the floor (needs a later swap); test_energy_floor 5, library floor 5, designed 64 pass (commit: a63ffbb)
- [x] 4.10 Vocal handoffs #1, #8, #9, #11 — **partial** — #11 fixed: drop-exit blend starts 4 bars later so I'm Good's voice returns before its first line (36.71 s -> 29.21 s), flag TRANSITION_VOICE_WAITS_FOR_DROP; #1/#8/#9 continuous singers, no pause in the allowed window, no safe rule change (needs operator A/B on placement); all other ear-check plans identical to master; limiter not engaged, overlap 0->0; test_voice_wait 3 pass (commit: d92d0fc)

## Section 5 — Smarter set decisions
- [x] 5.1 Camelot energy boost at planned peaks — **done** — plan_set: the first slot at each arc peak (planner.arc_peaks) asks once, via selector.apply_harmonic boost mode, for a +2/+7 lift with no tempo ride; PEAK_BOOST_BONUS lets the beam take it; Slot.boost shown in the plan; tests/test_peak_boost.py 4 + test_set_planning 12 pass (commit: 91714b7)
- [x] 5.2 Load lock confirmation — **done** — inline ask on a playing deck (pre-run, never confirm()) now reads 'This will cut the live track: X gives way to Y at the next phrase'; real-mouse test: Keep leaves the deck and feed untouched, Replace gets the server's 'loads next phrase'; test_load_lock 1 + test_ui_page pass (commit: f961b68)
- [x] 5.3 Keep/reject feedback into family-fit weights — **done** — feedback.family_weights: net kept/rejected verdicts per generated family (gen_<family>), STEP per verdict, WEIGHT_RANGE (NIGHT_RANGE tonight), after MIN_VERDICTS; effective() merges it; generate_transition adds 0.5*log2(weight) to _family_fit (<= +/-1); Session passes self.family_weights; test_family_learning 5, phase4_learning 29, transition_generation 27, phase4 24 pass (commit: 1a225f5)

## Section 6 — Experiments (flags default OFF)
- [x] 6.1 Stem separation overlap + shifts, test cache — **done-needs-listening** — STEMS_OVERLAP / STEMS_SHIFTS / STEMS_STRIP_DOWN (all default off); 7 tracks of pairs #2/#3/#5/#9 re-separated (0.25 overlap, 2 shifts) into cache_stems_test_6_1 only; real-time current-vs-new renders with strip-down on in renders/ab/6.1: limiter never engaged, overlap equal; RoFormer requirements in notes; test_stem_passes 2 pass (commit: b01e369)
- [x] 6.2 Mid-EQ dip on long blends — **done-needs-listening** — TRANSITION_MID_DIP (default off): half-sine dip of deck A's mids to 0.7 at the middle of blends >= 16 bars, presets and designs; with/without bass_swap renders in renders/ab/6.2: limiter 0, overlap 0; test_mid_dip 3 + transition_library 54 pass (commit: a618d41)
- [x] 6.3 Texture memory over last 3–4 tracks — **done-needs-listening** — SELECTOR_TEXTURE_MEMORY (default off): similarity averaged over current + 3 previous tracks; plan A/B in renders/ab/6.3: 12 of 18 slots change but texture-to-3-back 0.846 -> 0.831 (no gain on this crate); test_texture_memory 3, selector_intent 47, tempo_journey 29 pass (commit: 9ccb164)

## Final pass
- [x] Full suite file by file — **pass**: 74 files, 1752 tests, 0 failures,
  including every callback allocation test (log:
  `scratch/todo-run/suite.log`). The first pass (`suite_pass1.log`) had 8
  failures in 5 files, all caused by this run and all fixed:
  - `test_housekeeping` (3): `cmd_render` read `result.drop_aligned` from the
    test's stand-in result (4.1). Fixed in 97fcd2d.
  - `test_phase1_sync` (2): deck A must be reversing by 95% of a backspin.
    Reshaped to a quarter-sine yank (4.5). Fixed in b221871.
  - `test_actions` fuzz and `test_live_robustness` sudden silence (1 each):
    a click from echo_out's send closing within an eighth of a one-bar
    play-now window. Found by switching the to-do flags on one at a time;
    the send now closes over the middle half (4.4). Fixed in b221871.
- [x] Full UI round trip — **pass**: booth harness 12 passed (real mouse,
  acks plus feed values, hit-tests, drag-load, transport, PANIC last). Shots
  `.ui-review/2026-10-24-todo-run/final-1440-*.png` in the main checkout.

## Notes

### 1.1 Root cause of the dead knobs and faders
The booth redesign in `a74a50e` drew the mixer from the state feed and wired
nothing. The knobs and faders were plain `div`s with no event handlers, and
`dragmath.js` was no longer loaded by `index.html`. Evidence, from the
baseline hit-test (`.ui-review/2026-10-24-ui-controls/00-baseline-diagnose.json`
in the main checkout): `document.elementFromPoint` at each knob's centre
returned the knob itself, so nothing covered the controls, but each one had
`handlers: []` and a real mouse drag sent no socket frames. Fixed at the root
in `1efa34e`: every control is an `<input type="range">` laid over its
drawing and wired by `wire()` (DragMath grab-plus-delta, pointer capture,
wheel, arrow keys, double-click to centre EQ and filter, sends throttled to
~30/s with the last value always sent). This was merged to master before this
run started, so Section 1 and Section 2 were verified in this run, not rebuilt.

### Section 1–2 verification (this run, 2026-10-24)
- `tests/test_ui_controls.py` 21 passed, `tests/test_ui_drag.py` +
  `tests/test_ui_page.py` 30 passed (real Chromium, trusted mouse events).
- Booth harness (`.ui-review/2026-10-24-todo-run/harness_test.py` in the main
  checkout, git-excluded): 12 passed. It hit-tests every control with
  `elementFromPoint`, drags each EQ, filter, channel fader, the crossfader and
  the master fader with the real mouse, and requires a 2xx/ok ack AND a later
  state frame with the new value. It also checks the wheel, arrow keys,
  double-click reset, MANUAL on and off (Take over / Resume AI), drag-to-load
  on the deck and the collapsed lane, transport, and no console errors, and
  presses PANIC/Cut/Stop only as the last action. Screenshots:
  `todo-1440-empty.png`, `todo-1440-loaded.png` (plus 1024 and 1920).

### 3.3 Operator steps for the analysis accuracy numbers
No reference exists yet: none of the 105 MP3s in `tracks/` carries a `TKEY`,
Serato or rekordbox tag (byte scan, 0 hits; BLOCKERS.md also says "0 of 105
files carry a key tag"), and there is no rekordbox XML or `_Serato_` folder on
this machine. To get the numbers:

1. Analyse the crate in one program (both is fine):
   - **rekordbox** (free): add the `tracks/` folder to the collection, select
     all, right-click > Analyze Track (BPM + key). Then File > Export
     Collection in xml format, e.g. to `C:\Users\<you>\Desktop\rekordbox.xml`.
   - **Serato DJ Lite** (free): drag the `tracks/` folder into a crate, select
     all, Analyze Files. Serato writes the key (`TKEY`) and the beatgrid into
     each MP3 and the crate into `<drive>\Users\<you>\Music\_Serato_`.
2. Score **before** importing (an import makes djai use those values, and they
   are then skipped as "already imported"):
   - `python -m djai score rekordbox C:/Users/<you>/Desktop/rekordbox.xml`
   - `python -m djai score serato "C:/Users/<you>/Music/_Serato_" --root C:/`
3. Optional, after reading the numbers: make the reference values djai's own
   with `python -m djai import rekordbox <xml>` (or `import serato <folder>`).
   The tracks keep the imported grid and key through re-analysis.

### Resume info (A/B renders)
- A/B renders and notes: `renders/ab/<item>/` in the MAIN checkout
  (`C:\Users\write_ibpgw0r\Desktop\dj-ai\renders\ab\`), not the worktree.
- Harness: `ab.py` (render + measure one style on pair `ref` = Low ->
  Animals or `drops` = Wild Ones -> Animals), `batch.sh`, `probe.py`,
  `ab49.py`, in the job folder `C:\Users\write_ibpgw0r\.claude\jobs\9c070309\tmp\`.
  Copied to `scratch/todo-run/` in the main checkout at the end of the run.
- Measures: peak into the limiter (Engine.master_peak_in), blocks with
  limiter gain < 0.999, and two-bassline overlap (preview._low_overlap_bars on
  each deck's sub through gain x low band x high-pass response).
- Several existing signed-off tests pin shapes the to-do asked to change
  (echo_out length, double_drop headroom, backspin end rate, lane step
  limits). They were not edited; each item worked inside them and says so.
