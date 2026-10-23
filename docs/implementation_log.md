# Implementation log: DJ craft into djai

Phase 3 of the club-readiness work. What was built, which rule from
[the research](dj_research.md) or which gap from
[the gap analysis](controller_gap_analysis.md) each change answers, the files
touched, and what was deliberately left. Built 2026-10-21 on branch
`worktree-dj-craft`.

## In one paragraph

djai already did most of what the research asks: phrase-placed blends, LR4
bass swaps, vocal-clash refusal, Camelot tiers, tempo rides, loudness
normalisation and a limiter. The gaps were sharper than they looked:

- **Deck B entered off its own phrase on two thirds of blends.** Its
  mix-in sat on an 8-bar line for only 34 of 105 crate tracks.
- **The bass swap sat at a share of the blend**, not on a phrase line.
- **There was no master level, no strict key mode and no timed energy
  direction.**
- **Every style request through the model arrived empty.** This was a
  pre-existing bug, found while testing.

Each of those is now a rule in the code, reachable by voice or text, with a
test that fails if it breaks.

## What was built

| # | Change | Rule or gap it answers | Files |
|---|---|---|---|
| 1 | **Deck B enters on its own phrase.** `phrase.phrase_entry_frame` moves the incoming track's entry from its mix-in to the nearest 8-bar line of its own grid (earlier on a tie). It is used by `plan_transition` and by the cut, play-now, go-now and vocal-clash-cut plans in `arm_transition`. Drop-aligned and hot-cue entries keep their own alignment. | "Start the track to be mixed in at a phrase boundary"; "bars are grouped into phrases of eight"; never mix off-phrase (research §1 A1, A3, A5; §9 B7). Gap: "start the incoming track on *its* phrase", P1. | `djai/phrase.py`, `djai/cli.py` |
| 2 | **The bass swap lands on a 4-bar line.** `transition.phrase_swap` moves a managed swap *up* to the next 4-bar line of the blend (bar 15 of 24 becomes 16), never earlier, only in blends of 8 bars or more. Double drops and short gestures are left alone. `build_envelope_from_params` applies it, so every path is covered (generator, model design, preview revision, render), and `arm_transition` logs it as `bass_swap_on_phrase`. | "Swap on a phrase boundary, at the start of a new 8, 16 or 32-bar section, timed to the downbeat"; "bass re-entry is almost always an increment of 8 bars" (research §4 A1). Gap: "bass swap on a phrase line", P1. | `djai/transition.py`, `djai/cli.py` |
| 3 | **Harmonic modes**: `selector.HARMONIC_MODES` (`auto`, `strict`, `boost`, `free`) via `rank_candidates(harmonic=…)`, threaded through every ranking the session makes, plus `plan_journey` and `select_next`. `strict` keeps only compatible or key-shift-rescued picks and falls back rather than strand the set. `boost` puts one in-tempo Camelot energy-boost move first (+2 or +7, same letter) and lasts one cue. `free` ignores key tiers. `selector.energy_boost` recognises the boost moves. Changing the mode re-cues a cued track. | Safe moves, energy boost "in moderation", "the wheel is a guide, not a rulebook", "have chunks of the set where you ignore key" (research §3 B2, B3, B7). Gaps: "keep it in key", P1; energy-boost moves, P2. | `djai/selector.py`, `djai/cli.py` |
| 4 | **Master level with a hard ceiling.** New `SetMasterLevel` command. The engine holds the operator's level as a multiplier on the master gain, so the MC dip and glue dips return to it, not to full. `Session.set_master_level` works in dB, refuses to push past 0 dB with the reason, and floors at −24 dB. | "Keep out of the red"; "not enough volume calls for more amps and speakers, not more gain"; "pick a level early and resist the urge to continue to increase it"; the limiter is a safety net (research §6 B4–B6). Gap: master level control, P1. | `djai/commands.py`, `djai/engine.py`, `djai/cli.py` |
| 5 | **Timed set phases.** `set_set_phase(name, minutes)`: "build for 20 minutes", then back to the phase before it, expired on the autopilot tick. The selector already moves one intensity step per pick in a build or cool-down. | Change energy one level at a time (Mixed In Key); give the room a direction and a breather (research §7). Gap: timed energy direction, P1 (the operator's own example). | `djai/cli.py` |
| 6 | **Chat layer.** Four new intent actions: `set_harmonic`, `set_volume`, `set_tempo`, `set_persona`. `set_phase` gains `minutes`. Each has keyword fallbacks so it works with Ollama down. The system prompt was tightened to stay under its 400-word test cap with 13 actions and 6 examples. `play like james hype` is now a persona request (`play like a prayer` is still a song). | User brief: "echo out into the next track", "keep it in key", "build energy for 20 minutes". Gap: chat control, P1. | `djai/intent.py`, `djai/cli.py` |
| 7 | **Bug fix: model style requests carried no style.** Ollama's schema-constrained decoding only emits declared params, and `style` was never declared. The baseline prompt also returned `set_transition_style` with no style ("let this one trail off into a delay", measured on llama3.1:8b). `style` is now declared, with the 14 style names as an enum. A test holds the enum equal to `transition.STYLE_CHOICES`. | Found during verification; the chat layer could not choose a style through the model at all, only through keyword fallback. | `djai/intent.py` |
| 8 | **Prompt commands**: `harmonic <mode>`, `key <±n>\|0\|reset`, `volume <dB>\|up\|down`, `phase <name> for <minutes>`. Each claims the line only when it parses; a sentence that starts with the word ("key boost please") still goes to the model. | Gaps: key shift (operator), P2; master level, P1. | `djai/cli.py` |
| 9 | **Operator key shift.** `key +1` transposes the next incoming track ±1–2 semitones through the same render the automatic clash shift uses. It needs key lock and the keylock extra. `key 0` suppresses the automatic shift once. The live deck is never re-keyed mid-track. | CDJ-3000 KEY SHIFT / rekordbox key shift pads (S2, S13); Guetta uses key adapt rather than re-keying offline (research §11). Gap: key sync / key shift, P2. | `djai/cli.py` |
| 10 | **Cut, don't boost, in the action language.** An EQ band in an `act` plan is held to +1.2 dB (gain 1.15) with a note. | "You should almost never boost an EQ past 1 o'clock"; "take away, don't add" (research §4 A5). Gap: cut-only EQ, P2. | `djai/actions.py` |
| 11 | **Levels in `state`.** Master level, mix peak in dBFS, limiter reduction (flagged above 1 dB), the phase with minutes left, and the harmonic mode. | DJM master meter and CLIP indicator (S3, S4); keep the meters out of the red (research §6 B1). Gap: level meters, P2. | `djai/cli.py` |
| 12 | **Docs and help.** Command reference, transitions and tempo/key explanations, and the REPL help list. | — | `docs/reference-commands.md`, `docs/explanation-transitions.md`, `docs/explanation-tempo-and-key.md`, `djai/cli.py` |

### Tests added

`tests/test_dj_craft.py`, 65 tests, one group per rule:

- **Phrase alignment.** The nearest 8-bar line, ties going earlier. A
  placed blend lines up both grids. An armed blend's deck B load starts on
  its phrase.
- **Key compatibility.** Boost moves are +2 or +7, same letter. Diagonals
  and tritones still clash. `strict` filters and falls back. `boost` puts
  only in-tempo boosts first. `free` ranks by score. A boost lasts one cue.
  Changing the mode re-cues.
- **BPM-jump limits.** No tempo path stretches past the 8% cap or rides past
  6%, across 60–200 BPM. Tier 1 needs ≤5%. A track with no path is never
  offered.
- **Bass-swap timing.** Swaps move up to the 4-bar line and never earlier.
  Short gestures and double drops are left alone. In the built envelope the
  low band hands over on bar 16 and the two low bands never sum above unity
  ("never two basslines at once").
- **Gain staging.** The master level scales the output and can't boost. A
  dip returns to the operator's level. `volume` refuses to pass full and
  floors at −24 dB. The action-language EQ cap holds. `state` shows levels.
- **Chat.** Keyword mappings for every new request. The schema names every
  action and style. Intents reach the session. Sentences still reach the
  model. The operator key shift is consumed once.

## Dependencies added

None. Everything above is the standard library, numpy, and code already in
djai.

## What changes in how a set sounds (ear-check these)

Both are deliberate, research-driven, and covered by tests. Both move audio
the operator signed off on in earlier phases, so they are worth a listen
before a gig:

1. **Deck B can enter up to 4 bars away from its old mix-in**, on its 8-bar
   line. Usually that means up to 4 bars earlier: deck A is held until deck
   B's music arrives, so the room hears no gap. On the crate, 71 of 105
   tracks move.
2. **The bass swap can come up to 3 bars later** than designed, never
   earlier. Deck A keeps its bass slightly longer; no bass hole can open.

`python -m djai render "<A>" "<B>" --keep-renders` renders a pair through the
same code, as before.

## Replaced, not deleted

No file and no feature was removed.

- **The intent system prompt was rewritten** to fit four new actions under
  its 400-word cap. It is the same instructions, tighter. The original is in
  the baseline commit `efbed82` (`djai/intent.py`).
- **Five `mix_in * SAMPLE_RATE` entry expressions** (in `plan_transition`
  and `arm_transition`) now call `phrase.phrase_entry_frame`. Parking,
  recovery and forced-cut start frames still use the raw mix-in, on purpose.

## Left for later

| Item | Priority | Why it was not built |
|---|---|---|
| 4 decks (James Hype plays four) | P2 | Changes the engine's two-deck core (`Engine`, transitions, supervisor). That is a core-architecture rewrite, which is a stop condition. |
| MIDI / HID controller mapping | P2 | Needs a controller to verify against, which the operator may not have. It would also add `mido` + `python-rtmidi`. |
| Booth output | P2 | Needs a third output device. The club mixer's booth covers it today. |
| On-demand beat FX (echo / reverb on a live deck) | P2 | Echo and reverb sends exist only as transition envelope columns. Firing them outside a blend needs an engine change to own those sends. |
| Loop to extend a short outro instead of cutting | P2 | Interacts with placement, the start guard and the loop-free autopilot rule (the operator removed autopilot loops). Needs its own design and an ear check. |
| Acapella over an instrumental on request (Hype's "first trick") | P2 | Stems exist, but the 4-bar acapella cap was the operator's ear-check decision. Lifting it is theirs. |
| Load lock on the live deck | P2 | The UI's phrase-quantized load onto a playing deck is a deliberate gesture. A lock is a behaviour change to agree first. |
| Key shift of the incoming track at its shifted key in the ranking | P2 | The automatic shift already ranks by shifted key (tier 2). The operator's manual shift does not. |
| Key with key lock off (a 6% tempo change moves the key a semitone) | P2 | Key lock is on by default (`KEY_LOCK_DEFAULT`), so the selector's key is right in normal use. |
| Gate cues, memory cues, saved / active loops, cue colours, loop move | P3 | Performance-pad features; djai has no pads. |
| Sampler, slicer, instant doubles, dual-layer decks | P3 | Performance features outside an autonomous mixer's job today. |
| Broadcast, DVS, lighting sync, streaming, Ableton Link | P3 | Integrations; DVS and lighting need hardware, streaming needs paid services. |
| Ratings / tags / smart playlists | P3 | Library management; the selector plays the whole crate. |
| 96 kHz processing, EQ models, channel compressor | P3 | Sound-quality options with no gap a crowd would hear. |

## [uncertain] items to review

From the research ([full index](dj_research.md#index-of-uncertain-items)),
the ones that touch what was built or chosen:

- **Phrase length.** Sources say 8, 16, or 4/8/16 bars. djai uses an 8-bar
  entry grid and a 4-bar swap line as the consensus base units.
- **Swap speed.** Instant on the downbeat (house/techno EQ swap) vs gradual
  over 8–16 bars (trance, progressive, deep). djai keeps each design's
  `low_swap_bars` and moves only *where* the swap starts.
- **The EQ boost cap.** Taking "1 o'clock" as +1.2 dB assumes a knob linear
  in dB from 12 o'clock (0 dB) to the +6 dB stop. Real tapers vary.
- **Stretch cap.** djai's 8% hard cap is above the 5–6% many sources give
  for audible key-lock artefacts. Tier 1 already prefers ≤5%. The cap was
  left where the operator set it.
- **Energy boost size and frequency.** Mixed In Key's current page gives only
  +2; its older book gives +2 and +7. "One or two boosts an hour" was seen
  only in a search snippet. djai never boosts on its own; the operator asks.
- **Echo-out beat value.** 1/2 or 1 beat (Digital DJ Tips) vs 1/4 or 1/8
  (mixgraph). djai's 3/4-beat echo is a dotted eighth no source names as
  standard. Left as is.
- **Mixing over a breakdown.** Mixed In Key says don't; mixgraph and DJ.Studio
  teach it. No change made.
- **Festival track length.** "1–2 minutes per track" for festival sets is not
  confirmed by any source. The `hype` and `guetta` personas were left as they
  were.

## Verification

- **New tests:** `tests/test_dj_craft.py`, 65 passed.
- **Full suite**, one file per process as the README prescribes:
  60 files, 1,610 tests. The first pass gave 1,608 passed and 2 failed:
  - `test_high_energy::test_the_command_prompt_names_every_style` was a real
    regression from the prompt rewrite (style names lost their quotes). The
    quotes were restored at no word cost, and the file passes.
  - `test_control_surface::test_ui_polling_has_no_timing_impact` failed on a
    13.3 ms worst block while the live Ollama and app checks were loading
    the machine. Re-run alone, it passes (worst block 0.71 ms against an
    11.6 ms budget).

  The prompt-touching files were then re-run (`test_high_energy`,
  `test_intent_ollama`, `test_dj_craft`, `test_actions`): all pass. The
  baseline was 1,544 tests at the last sign-off (BLOCKERS.md); the 65 here
  are new.
- **App launch:** `python -m djai play --ui` against the live crate, with
  empty decks, fed `state`, "keep it in key", `volume -3`, `harmonic`,
  `phase build for 20 min`, `state`, `stop`.
  - Model ready in 2.3 s; every command answered.
  - `state` showed `master -3 dB | … | phase build (20 min left) | key strict`.
  - 0 underruns.
- **Chat against local Ollama (llama3.1:8b, endpoint and model unchanged).**
  All 10 phrases came back from the model itself (no fallback) with the
  right action and params:
  - "echo out into the next track" → `echo_out`
  - "keep it in key" → `strict`
  - "build energy for 20 minutes" → build, 20
  - "give the crowd a key change lift" → `boost`
  - "turn it down a little, it's too loud" → −3 dB
  - "take the tempo up to 128" → 128
  - "play like james hype" → `hype`
  - "something harder" → `next_track` +0.9
  - "play levels next" → cue
  - "let it trail off into a delay" → `echo_out`
