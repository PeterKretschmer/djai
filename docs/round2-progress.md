# Round 2 progress

Branch `round2`, worktree `.claude/worktrees/round2`, from master `8bb1a1a`
(2026-10-26). Source: the operator's listening verdicts on the to-do run's
renders (memory `dj-ai-todo-run`) and the recommendations they approved
("all of it"). A new session resumes from the first unticked item.

Approved test changes: the operator agreed that the signed-off tests pinning
echo_out's 2-bar window, the backspin's speed and shape, and double_drop's
equal sub-unity headroom may change where the listening showed those shapes
don't work. Every changed test is named, with the reason, in its commit.

## Scoring (rekordbox 7.2.19 export, 2026-10-26)
`python -m djai score rekordbox "C:/Users/write_ibpgw0r/Desktop/Track Analysis.xml"`
- Key: 68/105 exact (65%), 91/105 Camelot-compatible (87%).
- BPM: 103/104 within 0.1 (99%); 1 half-tempo reading.
- Downbeat: 12/104 within 20 ms raw. But 87 tracks are within 100 ms with a
  median signed offset of -30.8 ms (djai earlier; IQR -38 to -25), and 76 of
  those are within 20 ms once that constant is removed. In djai's own decoded
  audio the kick onsets land +6 ms after djai's beats, so djai's grids are
  right for what djai plays. The 31 ms is the MP3 decoder-delay difference
  between rekordbox and djai's decoder. 8 tracks have the right beats but a
  different "one"; about 10 are off by a fraction of a beat.

## Items
- [x] R0 Scoring/import: report the constant offset; import shifts rekordbox times by the measured decoder offset (calibration knob) — **done** — rekordbox MP3 times shifted by REKORDBOX_MP3_OFFSET_MS (-31, measured) on import and scoring; score reports the constant offset and accuracy with it removed; downbeats 12% -> 73% within 20 ms; test_import_offset 3 + scoring/import 53 pass (commit: 71a0ff6)
- [x] R1 Deck A holds through deck B's drop (double_drop, bass_swap); double drop at 0.8/0.8 — **done-needs-listening** — deck B entering on its own real drop enters 8/16 bars earlier so the drop lands on the hand-over (TRANSITION_DROP_AT_HANDOVER); double_drop 16 bars, A whole drop at 0.8, B at 0.69 rising (TRANSITION_DOUBLE_DROP_WHOLE); 0 limited blocks; test_high_energy headroom test changed (approved); ear-check re-arm pending R9 (commit: a480584)
- [x] R2 #11 vocal fix: flag off, re-check against the words, fix properly — **partial** — voice-wait rule off by default; on the new words I'm Good sings continuously, so every return point trades a mid-line entry, a ~3 s gap or a 2 s overlap: operator decision (renders/ab/round2/R2/notes.md) (commit: 4ea1ee2)
- [x] R3 Loop roll: enter the loop at once; no audio past the loop end — **done-needs-listening** — deck loop wrap is exact; the roll shape was the bug (a 4-bar loop held 2 bars never repeats). Now 1, 1/2, 1/4, 1/8 bars, two bars each (TRANSITION_LOOP_ROLL_SHORT); two loop-length tests follow LOOP_ROLL_BARS; high_energy 68 pass (commit: 6ae01b3)
- [x] R4 filter_sweep: deck B's bass later (bar 5-6 of 8) — **done-needs-listening** — deck B's bass in filter_sweep enters no earlier than bar 4 of 8 (FILTER_SWEEP_BASS_BAR), was bar 3; limiter 0, overlap 0; transition sound/library 76 pass (commit: 2bc4d8f)
- [x] R5 echo_out longer and more noticeable — **done-needs-listening** — echo_out 4 bars (was 2) with its repeats returning at 1.0 (was 0.8), per-style return armed on the control thread (TRANSITION_ECHO_OUT_LONG); limiter 0, overlap 0; click tests and transition tests pass; pinned length test changed (approved) (commit: a57ea47)
- [x] R6 backspin longer and convincing — **done-needs-listening** — backspin over 3 beats (1.4 s at 128): yank to -3x in the first fifth, spin down to -0.6x as it fades, bass handed over in the first 35%; limiter 0; envelope overlap 0 (harness 1 on ref is a rate artefact); pinned test changed (approved); high_energy/phase1_sync/sound/fuzz pass (commit: 9651419)
- [x] R7 noise riser "a little early" — **done-needs-listening** — riser starts into its buffer by the release lateness (<= 1 block) so pulses sit on deck A's beats; with R1 the incoming drop now lands on the riser's peak; phase3 45, sound 22, library 54 pass (commit: f052312)
- [x] R8 beat_repeat_in: autopilot never picks it — **done** — beat_repeat added to AUTOPILOT_EXCLUDED and stutters stripped from non-operator designs (like loops); the beat_repeat_in preset stays for the operator; generation/dj_craft/round2 95 pass (commit: 981bdf2)
- [x] R9 Better stems: back up, re-separate the crate (overlap 0.25, 2 shifts), make them the default, re-analyse — **done-needs-listening** — stems backed up, whole crate re-separated (overlap 0.25, 2 shifts, now default), words re-aligned (Okay, Just Keep Watching now untrusted), stem analysis re-measured; ear-check handoffs move on #6 (-1.2 s), #8 (+2.6 s), #12 (+8 s); old/new stem renders in renders/ab/round2/R9 (commit: a9e0a37)
- [x] R10 Vocal pairs #1/#9 placement A/B renders — **partial** — #9 rendered placed as now / +2 / +3 bars (ends bar 72/74/75, 3 bars next to the 191.4 s pause) for the operator; #1 one-beat fade not rendered (heard as a cut on #4), #8 has no pause (commit: 9a7fa8e)
- [x] Final: full suite file by file, UI round trip, renders/ab/round2/ — **pass**:
  76 files, 1758 tests, 0 failures (one file per process, in the foreground;
  test_phase3_stems in two halves), including every callback allocation
  test. Booth harness 12 passed. Renders and notes in `renders/ab/round2/`.

## Notes

### R0 result
Re-scored with `REKORDBOX_MP3_OFFSET_MS=-31`: downbeat within 20 ms 76/104
(73%, from 12%), leftover constant offset +0.2 ms. Key and BPM unchanged
(65% exact / 87% compatible; 99%). The remaining 28 downbeat misses: 8 tracks
with the right beats but a different "one", about 10 off by a fraction of a
beat, the rest 20-40 ms. Key is the weakest number: 37 tracks disagree, 14 of
them not even Camelot-compatible.
