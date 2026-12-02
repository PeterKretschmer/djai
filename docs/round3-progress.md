# Round 3 progress

Branch `round3`, worktree `.claude/worktrees/round3`, from master `7c0b9b8`
(2026-10-26). Source: the operator's listening on the round-2 renders.
A new session resumes from the first unticked item.

Verdicts kept as they are: R1 (bass swap, double drop), R4 filter sweep,
R7 riser, R9 new stems on #6 ("really good") and #12 ("good").

## Items
- [x] T1 Loop roll: no audio after the roll (words heard afterwards); hand over by a direct cut into deck B's high-energy drop — **done-needs-listening** — loop released with deck A already silent (no words after); roll alone at full, deck B silent, direct cut on the release into deck B's strongest drop (entry = drop - 8 bars); TRANSITION_CUT_INTO_DROP; continuity test allows the one hand-over step (commit: c628401)
- [x] T2 echo_out: "too much echo" on the reference pair (drops pair good) — **done-needs-listening** — echo_out feedback 0.65 -> 0.6 and return 1.0 -> 0.9; window stays 4 bars; limiter 0, overlap 0; sound + library pass (commit: b7ca6c7)
- [x] T3 backspin: "spin doesn't work at all" - find out why, then fix — **done-needs-listening** — the spin worked but deck B was at 93-100% through it; now deck B silent through the spin and cut in on its strongest drop (entry = drop - 4 bars); fuzz, high_energy, sound, round3 pass (commit: c628401)
- [x] T4 #8 on the new stems: "some quiet space in between tracks" — **done-needs-listening** — the swap wanted bar 9 and rounded up to 12, a 3-bar hole; a swap one bar past a 4-bar line now stays (9); every other pair plans as in round 2; TRANSITION_SWAP_NEAR_LINE; test_dj_craft's 9->12 case now 9 (commit: d8ff072)
- [x] T5 #9 rule: a short exit over a continuous singer slides up to 3 bars toward deck A's next vocal pause ("3 bars later fits best") — **done-needs-listening** — a short exit whose cut lands in one of deck A's words slides up to 3 bars to the first bar between words; only #9 moves, 3 bars, ending on bar 75; TRANSITION_EXIT_ON_PAUSE (commit: d8ff072)
- [x] Final: full suite file by file, UI round trip, renders/ab/round3/, merge when green — **done** — all 78 test files pass file by file, except a pre-existing timing flake in test_fallback's dead-callback watchdog test (failed 2 of 6 runs; round 3 does not touch the fallback path); UI round trip 12 passed; renders and notes in renders/ab/round3/T1-T5; merge waits for the operator's listening

Open with the operator: #11 choice (renders/ab/round2/R2/notes.md); R1 vocal
pairs #1/#4/#12 not commented (taken as fine).

## Notes
