# Controller and software gap analysis

Phase 2 of the club-readiness work. Part 1 lists what professional DJ
hardware and software gives a DJ, and compares djai against it feature by
feature. Part 2 does the same for the DJ-craft rules found in
[the research](dj_research.md), because for an AI DJ the rules are features
too. What was built from this is in the [implementation log](implementation_log.md).

**Statuses are as djai stood before Phase 3** (commit `62246da`).

## How to read it

- **Status:** **present** means djai does it; **partial** means it does
  some of it, or does it a different way; **missing** means it doesn't.
  Where djai does something no pro unit does, the row says so.
- **Priority:**
  - **P1:** needed for club use.
  - **P2:** expected by pros.
  - **P3:** nice to have.
  - **—:** present, nothing to do.
- **Source:** an S-number from the [source list](#sources) at the end
  (official manuals and product pages, plus a few reviews), or a section of
  [dj_research.md](dj_research.md).

djai is not a controller. It is an autonomous two-deck mixer that plays
from a laptop into the club's own mixer. Priorities are set for that job:

- A pad mode matters less than a rule the autopilot must follow.
- A booth output matters less when the club's DJM already has one.
- Anything that needs hardware the operator may not own (DVS, a MIDI
  controller, a microphone) is never P1.

## Part 1: what pro gear does, and djai

Feature specs come from 39 fetched sources: 31 official, 8 reviews or
retailer spec sheets.

### 1. Deck and transport

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Play / CUE behaviour | CUE during playback jumps to the cue point and pauses; holding CUE previews from it (Cue Point Sampler) | partial. Decks park at the analysed mix-in and the UI has PLAY. There is no hold-to-preview cue button. | P3 | S2, S13 |
| Pitch fader ranges | CDJ-3000 ±6 / 10 / 16 % / WIDE; SC6000 ±4–100 %; Traktor 2–100 % | partial. `pitch [a\|b] ±pct` with one fixed ±8 % range (`MAX_STRETCH_RATIO`). No range select. | P3 | S2, S32, S29 |
| Pitch bend / nudge | Momentary bend buttons; jog edge bend | partial. The supervisor nudges drift automatically (5–20 ms), and `grid nudge` fixes grids. There is no manual bend. | P3 | S32, S2 |
| Key lock / Master Tempo | Tempo without pitch change (MT) | **present.** On by default per deck: Rubber Band R3, plus pylibrb ramps for glides. | — | S2, S27 |
| Key sync / key shift | KEY SYNC to the master's key; KEY SHIFT ±1 semitone per press, rekordbox −12 to +12 | partial. An automatic ±1 semitone key-shift rescues a clash (tier 2). The operator has no key-shift command. | P2 | S2, S13 |
| Beat sync / tempo master | Sync to a master deck; tempo-only or tempo + phase | **present.** `sync [a\|b]`, a travelling master clock, and a drift monitor (nudge or resync). | — | S2, S29 |
| Instant doubles | Load the master's track on another deck at the same position | missing | P3 | S2, S32 |
| Slip mode | Playback runs on silently under loops, rolls, scratches and reverse | partial. Loop exit keeps phase and rolls are slip. Reverse and hot cues are not slip. | P3 | S2, S13 |
| Reverse / censor | DIRECTION lever; censor (reverse while held) | partial. An engine `SetReverse` is used by the action language's `reverse` FX. There is no prompt command. | P3 | S2, S32 |
| Quantize | Snaps cues, loops and jumps to 1/8–1 beat | **present.** `quantize on\|off`, on by default. | — | S2, S32 |
| Beat jump | 1/2–64 beats | **present.** `jump ±1/4/8/16` bars. | — | S2 |
| Auto cue | Cue to the first sound | **present**, and smarter: decks park at the first *sustained* downbeat (mix-in). | — | S2 |
| Continue / auto-load next | CONTINUE play mode | **present.** The autopilot cues and mixes continuously. | — | S2 |
| Load lock | LOAD LOCK refuses a load onto a playing deck. James Hype's Printworks failure was loading onto the playing deck. | partial. A UI load onto a playing deck is not refused: it becomes a cut, quantized to the next phrase boundary. | P2 | S2; research §10 |
| Emergency loop | CDJ loops a beat if the next track can't start | **present** (different mechanism): an end-of-track fade, a recover-from-silence cut, and a fallback player with a watchdog. | — | S2 |
| Gate cue | A hot cue plays only while held (CDJ-3000X), a James Hype technique | missing | P3 | S11; research §10 |
| Tempo reset | One button back to 0 % | **present.** `pitch reset`; the master tempo also glides home after each blend. | — | S2 |
| Dual-layer decks | Two tracks per player | missing | P3 | S31 |

### 2. Cues and loops

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Hot cues | 8 per track (CDJ, Serato, Traktor, SC6000); up to 16 in rekordbox | **present.** 8 per track, labelled, with `hotcue set/jump/clear`, persisted. | — | S2, S13 |
| Hot cue colours | Coloured pads, user names | partial. Names (labels) only, no colours. | P3 | S32, S2 |
| Memory cues | Up to 10 navigation cues per track, separate from hot cues | missing as a separate type | P3 | S13, S2 |
| Intelligent cue creation | rekordbox auto-sets cues from phrase analysis | **present.** `analyze` sets mix in/out, vocal in/out, hook, drop and break cues from structure and stems, and keeps imported or hand-made cue sets. | — | S12 |
| Auto loops | 1/64–512 beats (rekordbox), 1/32–32 (Traktor) | **present.** `loop <beats>` at any length, plus in/out/halve/double/exit. | — | S13, S25 |
| Loop move | Beat jump moves an active loop | missing | P3 | S2, S32 |
| Saved / active loops | Stored loops; loops that engage when reached | missing | P3 | S2, S32 |
| Loop roll | Momentary loop, slip on release | **present.** `roll 1/8..4` bars. | — | S32 |

### 3. Mixer

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Channel count | 4 (DJM-900NXS2, A9, FLX10, S4); 6 (DJM-V10); 2 (Rane One, Prime Go) | partial. 2 decks. James Hype plays 4 decks as standard. | P2 | S3, S7, S5; research §10 |
| 3-band EQ and isolator kill | −26 to +6 dB, with an isolator (full kill) mode | **present.** Linkwitz-Riley 3-band (−49 dB kill at 60 Hz), boost to +6 dB. | — | S4 |
| Selectable EQ models | Traktor: Classic, P600, NUO, Xone, Z ISO, P800 | missing | P3 | S29 |
| Trim / auto-gain | Traktor auto-gain on load | **present.** BS.1770 normalisation to −14 LUFS with a true-peak cap. | — | S29 |
| Channel compressor | DJM-V10 | missing | P3 | S7 |
| Fader / crossfader curves | 3 curves each (DJM-900NXS2) | **present** as transition curves: equal power, linear, s-curve, fast-in, slow-in. | — | S4 |
| Filter per channel | Sound Color FX filter, HPF/LPF | **present.** `filter [a\|b] -1..1 [res]`. | — | S3 |
| Master level control | Master knob; a level set at soundcheck and left there | **missing.** Master gain is used only by the MC dip and glue gestures. The operator cannot turn the master down. | **P1** | S4; research §6 |
| Booth output | BOOTH out (DJM-900NXS2, V10, A9 with booth EQ) | missing. Master plus a cue output only. The club's mixer has a booth. | P2 | S4, S6 |
| Headphone cue / split cue / cue mix | Cue level, cue↔master mix, mono split | partial. Either deck can be routed to a second device or channel pair. There is no split mode or cue/master mix. | P3 | S4 |
| Level meters / clip | Master meter and CLIP indicator | partial. The UI shows master peak in dBFS, limiter gain reduction and per-deck meters. The prompt `state` shows no levels. | P2 | S3, S4 |
| Master limiter | Traktor Classic / Transparent; headroom −3 to −12 dB | **present.** Soft-knee master limiter (knee 0.90) as a safety net only. | — | S29 |
| Mic / talkover | Mic inputs, EQ, talkover ducking | partial. `mc on` dips the music 12 dB (talkover). There is no mic input. | P3 | S4, S8 |

### 4. Effects

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Beat FX (echo, delay, reverb, roll, brake, spiral, …) | 14 beat-synced FX on a DJM, fired any time, 1/16–4 beats | partial. Echo, reverb, brake, backspin, loop roll, beat repeat and a noise riser exist **inside transitions**. On demand there are only riser, reverse, filter swell and volume dip (action language). No echo or reverb on a live deck outside a blend. | P2 | S3, S4 |
| Beat-synced FX time | FX lock to the tempo | **present.** The echo delay is beat-synced. | — | S4 |
| FX band select | Apply FX to LOW/MID/HI only (DJM-900NXS2) | partial. Sends are taken after the deck's EQ, so an echo of a bass-swapped deck carries no bass. There is no explicit band select. | P3 | S3; research §5 |
| Sound Color FX | Space, Noise, Crush, Filter, Dub Echo, Sweep | partial. Filter, plus a noise riser. | P3 | S3 |
| Release FX | Vinyl Brake, Echo, Backspin exits | **present** as transition exits: echo_out, brake, backspin, reverb_out. | — | S13 |
| Stem FX / stem parts | FLX10 part select; Serato Stems FX | partial. Offline stems; named mixes (acapella, instrumental, no-bass) swapped under the playhead on a bar. | P3 | S5, S18 |

### 5. Library and prep

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| BPM / beatgrid analysis | rekordbox high-precision grids | **present**, and more: Beat This! grids with a measured confidence and quarantine of weak grids. | — | S12 |
| Beatgrid editing | Grid adjust, flexible grids | **present.** `grid halve/double/nudge/tap/downbeat`; a fix survives re-analysis. No flexible (multi-tempo) grids. | — | S2, S24 |
| Key analysis and notation | Classic / Camelot / Open Key | **present.** Camelot. Accuracy unmeasured (no tagged crate). | — | S12, S32 |
| Phrase analysis | rekordbox Intro / Up / Down / Chorus / Outro | **present.** Intro / build / drop / breakdown / outro bar ranges, mix-point quality, drop strength. | — | S12, S13 |
| Vocal position | rekordbox AI vocal detection | **present.** Vocal bars from stems, sung-word timings. | — | S12 |
| Ratings, colours, tags | My Tag, ratings, colour filters | missing | P3 | S13 |
| Related tracks / suggestions | rekordbox Related Tracks, Track Suggestion | **present.** `suggest` with every reason (tempo path, Camelot relation, energy, similarity). | — | S13 |
| Smart playlists | Rule-based crates | missing (the selector plays the whole crate) | P3 | S13, S16 |
| Playlists / history | Playlists, history lists | **present.** rekordbox / Serato playlist import; played history; session log; `explain`. | — | S2, S13 |
| Energy rating | No per-track energy field found in rekordbox, Serato, Traktor or Engine | **present**, and beyond pro gear: a measured 0–1 intensity drives selection and the set arc. | — | S13 |
| Cue / grid import | rekordbox XML, Serato | **present.** `import rekordbox\|serato`. | — | S13 |
| Streaming sources | Beatport, Tidal, SoundCloud, Apple Music | missing (paid services) | P3 | S16, S19 |

### 6. Performance

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Pad modes | Hot cue, beat loop, slicer, sampler, key shift, stems | n/a. No pad hardware. The prompt and UI cover hot cues, loops and rolls. | — | S10, S13 |
| Slicer | 8 slices of a phrase | missing | P3 | S32 |
| Sampler | rekordbox 4×16 slots; Serato 32 | missing | P3 | S13, S18 |
| Real-time stems | rekordbox, Serato, Traktor, VirtualDJ separate live | partial. Stems are separated offline (HDemucs) and named mixes swap live. Acapellas are capped at 4 bars (separated acapellas sound watery). There is no on-request acapella-over-instrumental mashup (James Hype's "first trick"). | P2 | S13, S17; research §10 |
| 4-deck control | FLX10, DDJ-1000, S4, Prime 4+ | missing: 2 decks | P2 | S5, S9 |
| Mix Point Link | Mix-out / mix-in points link the next start | **present**, automatically: placement planned back from the outro, drop-to-drop alignment. | — | S13 |
| Automix | rekordbox Automix, Traktor Cruise, VirtualDJ | **present.** It is the core, with designed transitions, a pre-play critic and set planning far past automix. | — | S13, S28 |
| Pre-listen / sandbox | VirtualDJ Sandbox, CDJ Touch Cue | **present.** Cue output, plus an offline render of every transition before it plays. | — | S38, S1 |
| Ableton Link / MIDI clock | Traktor, SC6000, VirtualDJ | missing | P3 | S28 |

### 7. Display and feedback

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Waveforms | 3-band coloured; overview plus zoom | **present** (UI three-band waveforms) | — | S1, S2 |
| Phrase display | rekordbox phrases on the overview | **present** (UI draws the sections) | — | S13 |
| Beat countdown | Bars and beats to the next cue | partial. The prompt says "fires in N bars", and `state` lists queued commands in bars. | P3 | S2 |
| Phase meter | Bar and beat offset from the master | partial. Drift is monitored and logged, not drawn. | P3 | S2 |
| Key / BPM display, compatible key colouring | Key green when compatible with master | **present.** The UI colours Camelot compatibility. | — | S2 |

### 8. Recording, output, integration

| Feature | What pro gear does | djai status | Priority | Source |
|---|---|---|---|---|
| Set recording | rekordbox WAV, Traktor Mix Recorder | **present.** `--record` to FLAC, crash-recoverable. | — | S13, S29 |
| Live broadcast | Traktor / VirtualDJ Icecast | missing | P3 | S28, S38 |
| DVS | Timecode vinyl | missing (hardware) | P3 | S3, S20 |
| Redundancy | Pro DJ Link caching; dual USB changeover | **present**, beyond pro gear: fallback player, watchdog, device failover, crash-safe set state. | — | S1, S3 |
| Lighting sync | rekordbox Lighting, SoundSwitch | missing | P3 | S14, S34 |
| MIDI / HID mapping | MIDI learn in every package | missing. No MIDI. Needs a controller to verify against, which the operator may not have. | P2 | S13, S24, S39 |
| Audio quality | 96 kHz / 32-bit float | partial. 44.1 kHz, float32. | P3 | S1 |

## Part 2: DJ-craft rules (research) and djai

Each rule is from [dj_research.md](dj_research.md); the section number is
given. The source URLs are in that document next to each rule.

| Rule | What working DJs do | djai status | Priority | Source |
|---|---|---|---|---|
| Start the blend on the outgoing phrase | Mix in at a phrase boundary of the outgoing track | **present.** A blend starts on deck A's 8-bar line, worked back from its outro. | — | §1 A3 |
| Start the incoming track on *its* phrase | The incoming track starts on beat 1 of its own phrase, so the two structures line up | **partial.** Deck B enters at its mix-in, which is a downbeat but an 8-bar line for only 34 of 105 crate tracks. Two thirds of blends were off-phrase on the incoming side. | **P1** | §1 A3, A5; §9 B7 |
| Bass swap on a phrase line | Swap on the downbeat of a new 4/8/16-bar section | **partial.** The swap sits at a share of the blend (bar 12, 15 or 18 of 24), not on a phrase line. | **P1** | §4 A1; §1 A4 |
| Never two basslines at once | One full low end at a time | **present.** Managed swap, LR4 kill, a preview critic counting low-overlap bars. | — | §4 A1; §9 B2 |
| Key-compatible selection | Same, ±1 or relative on Camelot | **present.** Tiers: compatible within 5 % first, then a key-shift rescue. | — | §3 B2 |
| "Keep it in key" on request | Some sets or sections stay harmonic | **missing.** Key is a preference only; no strict mode. | **P1** | §3 B2, B7 |
| Energy-boost key moves | +2 (and +7) on the same letter, used sparingly for a lift | **missing.** Read as a clash. | P2 | §3 B3 |
| Avoid diagonal and tritone moves | 8B→7A, keys 6 apart | **present** (they count as clashes) | — | §3 B4 |
| BPM jump limits | ±5 % per track by default; bigger jumps via a ride, half/double, echo or a cut | **present.** Tier 1 within 5 %, hard cap 8 % (the 8 % sits above the 5–6 % sources suggest [uncertain]), rides, half/double, `bridge tempo`. | — | §2 A2, A4, A5 |
| Return to native tempo after the mix | "Ideally within the first minute" | **present.** The master tempo glides home over 16 bars (~30 s at 128). | — | §2 A3 |
| Master level fixed, never redlined | Pick a level and leave it; turn down, not up; the limiter is a safety net | **partial.** Loudness normalisation and a limiter exist, but there is no operator master level and nothing refuses a push past full. | **P1** | §6 B4–B6 |
| Cut, don't boost EQ | Almost never boost past 1 o'clock | **partial.** Generated envelopes stay at or under unity, but the action language accepts EQ to 2.0 (+6 dB). | P2 | §4 A5 |
| Energy one level at a time | Change energy by one level per track | **present.** Build and cool-down step 0.08 intensity per pick; the planner arcs. | — | §7 |
| Timed energy direction | "Build for the next 20 minutes" | **missing.** A phase lasts until changed. | **P1** (the operator's own example) | §7 |
| Vocals never over vocals | 4–8 bars of overlap at most | **present.** The supervisor refuses vocal clashes; voice handoff at breaths and line ends. | — | §1 A4; §9 B3 |
| Don't overuse one transition / FX | Filter or echo every time is a mistake | **present.** A diversity window keeps a shape from repeating within 4 transitions. | — | §9 B4 |
| Echo out, brake, spinback, double drop, drop swap | Named transitions for named situations | **present.** 13 named styles plus reason-driven generation. | — | §5 |
| Loop to extend a short intro or outro | Loop a clean 4–8 beat section to make room | missing. A late pick with no room becomes a cut. | P2 | §5 A5; §8 B5 |
| Chat control of all of the above | — | **partial.** Chat reaches style, phase, energy, cue and hold. Key rules, master level, tempo target and persona are prompt commands only (tempo, persona) or absent (key, level). | **P1** | user brief |

## What Phase 3 takes on

**All P1 rows:**
- Incoming phrase alignment.
- Phrase-line bass swaps.
- "Keep it in key".
- Master level with a hard ceiling at full.
- Timed energy phases.
- Chat access to all of them.

**P2 rows that fit the existing architecture without a rewrite:**
- Energy-boost key moves.
- Cut-only EQ in the action language.
- An operator key-shift command.
- Levels in `state`.

**P2 rows left, with reasons:**
- **4 decks:** changes the engine's two-deck core, which is a stop condition.
- **MIDI mapping:** needs a controller to verify against.
- **Booth output:** needs a third output device.
- **On-demand beat FX:** echo and reverb live only inside the transition envelope today.
- **Loop extension of short outros.**
- **Acapella-over-instrumental mashups:** the 4-bar acapella cap was the operator's ear-check decision.
- **Load lock:** the UI's phrase-quantized load is a deliberate gesture.

The [implementation log](implementation_log.md) records each one.

## Sources

Official manuals and product pages unless marked.

- S1 Pioneer DJ CDJ-3000 overview: https://www.pioneerdj.com/en/product/player/cdj-3000/black/overview/
- S2 CDJ-3000 Operating Instructions: https://www.fullcompass.com/common/files/87303-CDJ3000UserManual.pdf
- S3 Pioneer DJ DJM-900NXS2 overview: https://www.pioneerdj.com/en/product/mixer/djm-900nxs2/black/overview/
- S4 DJM-900NXS2 Operating Instructions (ManualsNet mirror): https://manualsnet.com/pioneer/djm-900nxs2
- S5 Pioneer DJ DDJ-FLX10 overview: https://www.pioneerdj.com/en/product/controller/ddj-flx10/black/overview/
- S6 Pioneer DJ DJM-A9 overview: https://www.pioneerdj.com/en/product/mixer/djm-a9/black/overview/
- S7 Pioneer DJ DJM-V10 overview: https://www.pioneerdj.com/en/product/mixer/djm-v10/black/overview/
- S8 DJM-V10 spec listing (retailer): https://shop.showtec.co.uk/products/pioneer-djm-v10
- S9 Pioneer DJ DDJ-1000 overview: https://www.pioneerdj.com/en/product/controller/ddj-1000/black/overview/
- S10 Pioneer DJ DDJ-XP2 pad modes: https://www.pioneerdj.com/ro/product/features/controller/ddj-xp2-16-pad-modes/
- S11 Digital DJ Tips, CDJ-3000X launch (review): https://www.digitaldjtips.com/alphatheta-launches-cdj-3000x/
- S12 rekordbox feature overview: https://rekordbox.com/en/feature/overview/
- S13 rekordbox 7.2.18 Instruction Manual: https://cdn.rekordbox.com/files/20260807093645/rekordbox7.2.18_manual_EN.pdf
- S14 Pioneer DJ, rekordbox Lighting mode: https://www.pioneerdj.com/en/news/2018/new-lighting-mode-coming-to-rekordbox/
- S16 Serato DJ Pro: https://serato.com/dj/pro
- S17 Serato Stems: https://serato.com/dj/pro/stems
- S18 Serato DJ Lite vs Pro: https://serato.com/upgrade
- S19 Serato DJ Pro 4.0.1 release notes: https://serato.com/dj/pro/downloads/4.0.1/releasenotes
- S20 Rane SEVENTY: https://serato.com/dj/hardware/rane-seventy
- S24 Native Instruments Traktor Pro 4: https://www.native-instruments.com/en/products/traktor/dj-software/traktor-pro-4/
- S25 Traktor Pro manual, Advanced Usage: https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/advanced-usage-tutorials
- S27 Traktor Pro manual, Basic Usage: https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/basic-usage-tutorials
- S28 Traktor Pro manual, Advanced Operation: https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/advanced-operation-of-traktor
- S29 Traktor Pro manual, Preferences: https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/preferences
- S31 Denon DJ SC6000 PRIME: https://www.denondj.com/sc6000-prime
- S32 SC6000 PRIME User Guide v3.0.0: https://cdn.inmusicbrands.com/engine/v3.0.0-18d8cce4/SC6000%20PRIME%2C%20SC6000M%20PRIME%20-%20User%20Guide%20-%20v3.0.0.pdf
- S34 Engine Lighting by SoundSwitch: https://support.enginedj.com/support/solutions/articles/69000793757-what-is-engine-lighting-by-soundswitch-and-is-there-a-subscription-fee-
- S38 VirtualDJ features: https://virtualdj.com/products/virtualdj/features.html
- S39 VirtualDJ: https://www.virtualdj.com/

The full feature list behind these tables (about 95 rows, 39 sources, with
the [uncertain] items: the DJM-900NXS2 Helix effect, the DJM-A9 FX list,
Engine DJ stems licensing, and the rekordbox pad-mode list) was gathered in
the Phase 2 research pass. Uncertain specs were not used to set a priority.
