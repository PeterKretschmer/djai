# djai booth design system

The booth screen is read at arm's length, in the dark, by someone whose
hands are busy. Everything here serves three questions, in this order:
**is it safe** (PANIC, held, clipping), **what is playing** (decks,
waveforms, mixer), and **what is the AI about to do** (next track, when,
how, which set phase).

Implemented as CSS custom properties at the top of `static/style.css`.
`app.js` reads the deck and band colours from there for the canvases, so a
token change reaches the waveforms too.

## Colour

Strict neutral darks: true black and grey with no blue or purple tint, and
no gradients used for decoration. Colour is reserved for meaning. Every
state that colour shows is also shown in words or in shape.

### Surfaces and ink

| Token | Value | Use |
|---|---|---|
| `--bg` | `#000000` | page |
| `--s1` | `#0c0c0c` | zone panels |
| `--s2` | `#151515` | raised controls, rows |
| `--s3` | `#1f1f1f` | pressed / hover, inactive segments |
| `--line` | `#2c2c2c` | hairlines, control borders |
| `--line-2` | `#454545` | stronger borders, grid lines on canvas |
| `--ink` | `#f4f4f4` | primary text (19:1 on `--s1`) |
| `--ink-2` | `#a6a6a6` | labels, captions (8.3:1 on `--s1`) |
| `--ink-3` | `#858585` | disabled, unlit lamps and steps (5.2:1 on `--s1`, 4.9:1 on `--s2`) |

Every text pair is at least 4.5:1, except the PANIC word, which is large
display text on `--danger` (3.2:1, above the 3:1 large-text bar). Small
text on `--danger` is black (5.8:1).

### Functional accents

| Token | Value | Means | Never used for |
|---|---|---|---|
| `--go` | `#2fe07a` | playing, running, safe to proceed | decoration |
| `--warn` | `#ffb020` | attention: low time with no mix armed, drift, AI held | normal status |
| `--danger` | `#ff3b30` | PANIC, clipping, limiter, errors, under 30 s with nothing armed | anything routine |
| `--ai` | `#a98bff` | the AI is acting or planning: plan, cued, armed, technique | manual state |

### Deck identity

| Token | Value | Use |
|---|---|---|
| `--a` | `#4aa8ff` | deck A: letter tile, channel strip, its lane in the mix ribbon |
| `--b` | `#ff5cc6` | deck B: same |

Deck colour marks identity only. It never signals a state, and the deck
letter always sits beside it.

### Waveform bands (canvas)

Low in a warm colour, high in a cool one, drawn in that order so the highs
read on top. This follows the common warm-to-cool convention, in djai's own
three colours.

| Token | Value | Band |
|---|---|---|
| `--band-low` | `#ff6a3d` | low (kick, bass) |
| `--band-mid` | `#f2d36b` | mid |
| `--band-high` | `#8fd8ff` | high (hats, air) |

Beat grid: short ticks at both edges for beats, a full-height line at 40%
white for downbeats, and solid white with a flag carrying the bar number for
8-bar phrases. Drops get a white flag with the word DROP at the foot of the
view. The AI's armed mix start is a dashed `--ai` line with an "AI MIX" flag.
The part already played is dimmed. The playhead is a 3 px white line with
notches top and bottom, and the time to go sits in the top-right corner.

## Typography

All three faces are bundled in `static/fonts/` under the SIL OFL. The page
never loads a font from the network.

| Role | Face | Token | Notes |
|---|---|---|---|
| Display: titles, deck letters, PANIC, section heads | Big Shoulders (variable 400-900) | `--display` | condensed industrial grotesque; long titles fit and it reads as hardware labelling |
| Numbers: BPM, key, time, countdown, bars, meters, drift | Atkinson Hyperlegible Mono (variable 200-800) | `--mono` | fixed-width digits, so a countdown never shifts sideways; 0/O and 1/l/I are unambiguous |
| Text: labels, buttons, library, status | Atkinson Hyperlegible Next (variable 400-800) | `--text` | made for low-vision legibility |

Type scale (px): 12 label caps, 14 small, 16 body, 20 control, 28 subhead,
40 deck title, 56 primary number, 88 countdown. Labels use uppercase with
0.08em tracking at 12-13 px in `--ink-2`. Values are never smaller than 16 px.

## Spacing and shape

- Spacing scale: `--sp-1` 4, `--sp-2` 8, `--sp-3` 12, `--sp-4` 16,
  `--sp-5` 24, `--sp-6` 32 px.
- Radii: `--r-1` 2 px (meters, segments), `--r-2` 4 px (controls, rows),
  `--r-3` 6 px (zone panels). Corners stay small, like hardware.
- Hit target: `--hit` 44 px minimum. Primary booth actions are 56 px or more.
- Panels butt against each other with a 4 px black gutter, so the screen
  reads as one surface divided into zones rather than a set of floating cards.

## Layout zones

```
+-----------+---------+-----------+
|  DECK A   |  MIXER  |  DECK B   |   performance row
+-----------+---------+-----------+
|  WAVEFORM A (zoomed + overview) |   one beat scale for both,
|  WAVEFORM B (zoomed + overview) |   so the grids line up by eye
+--------------+--------+---------+
|  AI / SET    | QUEUE  |  PANIC  |   what happens next, how to stop it
|  next, when, | plan   |  CUT    |
|  overrides   | library|  STOP   |
+--------------+--------+---------+
|  TALK TO THE AI  ·  status line  |
+----------------------------------+
```

PANIC is always on screen, never scrolls, and is the largest control.

## Components

- **Deck header**: deck letter tile in the deck colour; title in display
  40 px; artist under it; transport lamp (PLAYING in `--go` with a ▶ glyph,
  PAUSED, or EMPTY); MASTER, KEY LOCK and STRETCH lamps.
- **Deck numbers**: BPM (mono 56) with signed tempo % under it, key in
  Camelot (mono 56), remaining time (mono 56, `−m:ss`). Under 30 s with no
  mix armed it turns `--danger`; with a mix armed it stays white.
- **Phrase strip**: bar n/8 and 8 cells; energy 1-10 as 10 cells.
- **Waveform**: zoomed three-band view with grid, phrase flags, drop flags,
  the armed mix-start line in `--ai`, and the remaining time drawn in the
  corner. Below it, a whole-track overview with section labels, mix in and
  mix out, and the played part dimmed.
- **Channel strip**: HI, MID, LOW and FILTER knobs (bevelled cap, pointer
  line, arc showing the cut or boost); tall vertical fader with a ridged cap
  and dB ticks; a segmented meter with a peak-hold line (deck colour up to
  -6 dB, `--warn` to -1.5 dB, `--danger` above).
- **Crossfader**: horizontal, A to B, with a mini curve glyph showing the
  equal-power law and the label "EQUAL POWER".
- **Mixer control rule**: the mixer shows the AI's moves at all times. A
  channel's knobs and fader become operable when that deck is taken over,
  and the crossfader when either is, so a stray touch never holds the AI
  mid-set. An operable strip is outlined in `--warn`, and its lamp changes
  from AI (`--ai`) to MANUAL (`--warn`). Drags are the grab value plus the
  pointer's travel (`dragmath.js`), so a control never jumps when touched.
  Knobs also take arrow keys, Home/End and Delete (centre), plus
  double-click to centre.
- **Material**: knob caps and fader caps are the only places with a
  gradient, a small bevel that makes them read as physical controls.
  Nothing else uses gradients.
- **AI panel**: a driver lamp (AI DRIVING in `--ai`; MANUAL · AI HELD or
  LOCKED · AI HELD in `--warn`; PANIC · AI HELD in `--danger`, always in
  words), repeated as the panel's 4 px left edge; a step rail for the next
  mix (PLANNING → CUED → ARMED → MIXING, past steps readable, the current
  one filled); a set-phase rail built from the phases the server offers
  (the current one filled white); the next track and the AI's reason for it;
  the countdown in time, with "In N bars" / "Bar n of N" above the
  technique in the mono face and `--ai`; the crossfade ribbon; the
  overrides. The held banner says the decks play on.
- **Queue**: Up next (drop target), AI plan chips (draggable), library
  with filter.
- **Buttons**: `--s2` fill, 1 px `--line-2` border, 4 px radius, text in
  `--text` 700. Pressed (`aria-pressed`) fills with the meaning colour.
  Focus is a 2 px `--ink` outline with a 2 px offset, on every control.

## References

Conventions djai adopts from the Phase 0 study of rekordbox, Serato DJ Pro,
Traktor Pro, VirtualDJ, djay Pro and Engine DJ (`.ui-review/research.md`,
not committed):

- **Deck A left, mixer centre, deck B right** (djay states it outright;
  Serato and rekordbox use the same split). Hands find the decks where they
  expect them.
- **Two waveform views per deck, zoomed plus whole-track overview**
  (rekordbox, Traktor's Stripe, djay, Serato). Phrasing needs the zoomed
  view; planning needs the overview.
- **Warm-low, cool-high frequency banding** (Serato, djay and Engine 1.5
  use warm-to-cool ramps). djai uses its own three colours.
- **Stronger downbeats and phrase markers on the grid** (djay numbers bars,
  Serato numbers grid lines, Traktor bar markers).
- **Remaining time as the primary time readout, with a low-time warning**
  (Traktor, rekordbox, Engine, VirtualDJ). djai ties the warning to the
  plan: it only goes red when nothing is armed.
- **Alphanumeric (Camelot-style) key** (rekordbox Alphanumeric, VirtualDJ's
  harmonic value, Traktor's Open Key), with key lock shown beside it.
- **Channel strip order EQ → meter → fader, segmented LED-style meters with
  clip** (rekordbox, Traktor).
- **Red means alarm** (Traktor reserves red for faults and the track end).
- **AI state, inspired by rekordbox MIX POINT LINK's three-state button and
  its count to the next cue in bars**: djai shows PLANNING / CUED / ARMED /
  MIXING and counts to the mix in bars. It also shows the AI more
  prominently than any of the six do; none puts automation state outside a
  side panel.
- **Stopping automation never stops the music** (rekordbox Automix lets
  the track play out). djai's held banner says the deck plays on.

Nothing is copied wholesale. No logos, product names, icons or complete
colour schemes are used.
