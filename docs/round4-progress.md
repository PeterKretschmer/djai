# Round 4 progress

Branch `round3`, worktree `.claude/worktrees/round3`, on top of round 3
(`cdd2dee`, 2026-10-27). Source: the operator's listening on the round-3
renders and the live-placed A/B renders (`renders/ab/round4/live/`).
The operator approved all of it: "keep phrase matching as a general rule for
a smooth transition, but don't make it necessary".

Verdicts kept as they are: T5 (#9 exit slide, "good transition"), the echo
out on Wild Ones -> Animals ("good, no notes").

## Items
- [x] U1 Backspin: deck B already running when the spin ends; the spin set off inside Sia's "wild ... ones" — **done-needs-listening** — deck B in at full on the spin's last beat (its last beat before the drop); the exit slide also checks where deck A leaves normal play, and covers the backspin preset (Wild Ones slides 3 bars; Low stays)
- [x] U2 Echo out, Low -> Animals: "weird pitch change in the second track" — **done-needs-listening** — a key-shifted deck at 1.0x went back to its raw source on a stem swap, a semitone down; the engine now sends it back to its shifted copy at any rate (traced: both of Animals' swaps at +1 semitone)
- [x] U3 Loop roll: "looped words do also need to make sense" — **done-needs-listening** — the roll engages on the first beat of its window where one of deck A's words starts (Low: beat 2, "fire"; Wild Ones: beat 4, "you")
- [x] U4 #11 option 2 for every transition: deck B's voice comes back at the start of its sung line — **done-needs-listening** — the word after the deepest breath in the bar before (I'm Good: "Baby, don't you know", 39.92 s); moves #1, #8, #9, #12 too; TRANSITION_VOICE_AT_LINE_START
- [x] U5 #8: "a little bit of watery sound and a gap in the music" — **done-needs-listening** — the gap is Smack That's own stops (180.5 s: its full mix 10 dB down, the instrumental 15 dB); holding its voice past them measured worse and was removed; with U4 the incoming voice and so the bass swap come a bar earlier (bar 8), before the stops
- [x] U6 Phrase matching by default, breakable on purpose — **done-needs-listening** — deck B's entry moves up to 4 bars so both decks' phrases match, grids from the section in force (when the next agrees); deliberate breaks logged as `phrase_break`; #1 now matched (Rock My Body at bar 0); TRANSITION_PHRASE_MATCH
- [x] Final: full suite file by file, UI round trip, renders/ab/round4/, commit — **done** — all 80 test files pass file by file; UI round trip 12 passed; renders and notes in renders/ab/round4/ (notes.md); code in 2b4b5db. One existing test changed: test_phase3_stems' short-exit return now pins both behaviours, round 7b's with TRANSITION_VOICE_AT_LINE_START=0 and round 4's line start with it on

## Notes
Re-arming all eleven ear-check pairs against round 3: #2-#6 and #10 plan
exactly as before; #1, #8, #9, #11 and #12 change as above. #2 (drops lined
up) and #9 (exit slide) stay off-phrase on purpose.

## Round 5 (2026-10-27)
Operator on the round-4 renders: echo out good on both pairs; backspin "play
the second track a second earlier"; loop roll "good, but the track should enter
the loop and not play anything after it and make it make sense (loop a
specific word for example)". Then: "merge once you're done".

- [x] V1 Backspin: deck B in at full a beat plus BACKSPIN_LEAD_S (1 s) before the cut, so under nearly all of the spin
- [x] V2 Loop roll: the first beat in the window's first 8 where a word starts with nothing new sung before the next beat is looped one beat long -- that word -- then a half and a quarter of it (Wild Ones: "you"; Low: beat 2); else round 4's roll
- [x] Final: renders/ab/round5/ (notes.md), all 80 test files pass file by file, UI round trip 12 passed, round3 merged into master
