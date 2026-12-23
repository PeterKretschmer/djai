# How a transition is made

A transition goes through five decisions, in order: **where** it sits in the
two tracks, **what shape** it has, whether the shape keeps the room's energy
up, what happens to the **voices and stems**, and whether a numerical
**preview** says it needs fixing. This page explains each, and why it works
that way. Tempo and key matching are on their own page,
[explanation-tempo-and-key.md](explanation-tempo-and-key.md).

## Where: placement

A blend has a fixed length in bars (`TRANSITION_BARS`, 24 by default, which is
about 45 s at 128 BPM; every one of 26 transitions measured in two
professional sets ran longer than 22 bars). Placement decides which bars of
each track it covers.

**A blend ends where deck A's outro starts** (`phrase.blend_end_bar`), and is
worked back from there at full length. Deck A's outro is where a DJ lets go of
a track; running past it hands over too late, and ending a blend on deck A's
`mix_out` point made blends end late on 88 of 104 tracks, by a median of 8
bars. Deck A's `mix_out` is used instead only when it has no outro, or when the
labelled outro starts implausibly early (under 40% of the track), which means
the label is wrong.

**Drop to drop.** When both tracks have labelled drops and the style is auto,
the drops are lined up instead, so deck B's drop lands where the hand-over
happens. This only aims at a **real drop** on deck B: a jump of at least 5 dB
into four bars at or above the track's median level. Of several real drops the
strongest wins (ties within 1 dB go to the earliest). Drop markers a bar or so
apart are merged, and each is snapped to the bar where the loudness actually
jumps. Deck A then plays whole through its build, and the hand-over is the
drop. The exception is a design whose point is a gesture on deck A (backspin,
brake, beat repeat, echo, loop, double drop): there deck A's gesture is the
move. The run-up into the drop is at least 8 bars, so deck B enters on a phrase
line instead of a few beats before its drop.

**Short showy exits land on something.** When a generated showy design ends
deck A in 8 to 16 bars (a spin, a brake, an echo, a stutter, a riser), deck B
is placed so its strongest real drop, else its hook, arrives as deck A leaves.
A design that names its own cue keeps it, and double drops place themselves.

"Real" and "strongest" are a loudness heuristic on the full mix. A
vocal-only breakdown reads as quiet, and a labelled drop can still be wrong.
This is listed as deferred work in [BLOCKERS.md](../BLOCKERS.md).

**Both tracks on the phrase.** Deck A's start sits on its own 8-bar line, and
deck B enters on *its* nearest 8-bar line (`phrase.phrase_entry_frame`), an
earlier one on a tie. Deck B's mix-in is a downbeat but, on this crate, an
8-bar line for only 34 of 105 tracks, so before this two thirds of blends ran
deck B's phrases out of step with deck A's for the whole blend: the off-phrase
mix DJs are told never to make ([research](dj_research.md), section 1). Drop
and hot-cue entries keep their own alignment.

**The start guard.** The supervisor refuses a blend that starts before 40% of
the outgoing track, so automatic placement cannot regress into cutting tracks
short. A drop-aligned blend may start from 25%. A human asking to go now is
exempt.

## What shape: generation

A transition is a set of envelopes the callback reads once per block: each
deck's gain, three EQ bands and filter, the echo and reverb sends, loops,
deck A's rate, and the noise riser. `transition.py` owns the shapes; the
engine owns the progress counter.

The shape is decided in this order, and every step down is logged with its
reason:

1. **Safety.** A pair whose grids or tempos cannot be trusted gets a cut. A
   grid a person corrected or imported counts as trusted, whatever the
   detector's confidence says.
2. **The operator**, if they named a style (`style <name>`).
3. **A model design**, if one arrived in time and passed validation. The
   model fills a small parameter schema (length, curve, bass swap bars,
   filter sweep, echo, and so on); the supervisor checks every field.
4. **A generated transition** (`transition.generate_transition`).
5. **The rule-based preset** for the pair.

Generation is the usual path. It draws 24 candidates from a family of shapes,
seeded so a run can be reproduced exactly, and scores them against
the pair: energy change, BPM gap, mix-point quality. Families come in two
modes:

| Mode | Families |
|---|---|
| invisible | blend, long_blend, filter_blend, lp_blend |
| showy | echo_out, filter_echo, riser, reverb_out, beat_repeat, backspin, brake, double_drop, loop_roll |

The mode comes from `transitions invisible|showy`, else from the persona,
else from context: showy at the peak, when the operator asked for more energy, or when the incoming track is at least 15% more energetic; invisible otherwise. A **diversity window**
stops a shape coming back within 4 transitions, and a repeated family is
penalised. The autopilot never designs a loop roll: the operator judged it did
not sound good. The named preset `loop_roll_out` is still there to ask for.

**Every transition has a reason.** Before generating, the pair is given one
reason, the first that applies in this order, and generation draws only from
the families that reason allows. Where those families include some of the
mode's, only those are used. Where none are in the mode, the reason wins: a
vocal_gap or key_shift pair plays an invisible shape even under
`transitions showy`.

| Reason | When | Families |
|---|---|---|
| key_clash | the keys clash and no key-shift fixes them | filter_blend, filter_echo, echo_out, reverb_out, brake |
| energy_lift | deck B is at least 15% more energetic, or both tracks have a real drop | double_drop, riser, beat_repeat, backspin, blend |
| energy_drop | deck B is at least 15% less energetic (7.5% when deck A is in a falling outro) | echo_out, reverb_out, filter_echo, brake, lp_blend |
| lyric_hook | deck B's hook comes within 16 bars of its mix-in | lp_blend, riser, beat_repeat |
| vocal_gap | neither deck sings in its 16 bars of the hand-over (deck A's last, deck B's first) | long_blend, blend, lp_blend |
| key_shift | deck B is shifted a semitone to agree | blend, long_blend, filter_blend |
| phrase | otherwise | blend, filter_blend, lp_blend, echo_out |

When the diversity window has used up every allowed shape, the least recent
one plays again. When the supervisor refuses every shape the reason allows,
generation falls back to all of the mode's families and logs the reason with
"(relaxed)". The reason is logged
on every `transition_armed` line, with an `override` field when anything other
than generation chose the shape: the operator, a model design, a named style,
the rule-based preset or a safety cut.

The 13 named styles (`bass_swap`, `cut`, `echo_out`, `filter_sweep`,
`loop_roll_out`, `drop_swap`, `beat_repeat_in`, `backspin`, `double_drop`,
`reverb_out`, `brake`, `noise_riser`, `filter_echo`) are fixed presets you can
force with `style` or render with `render --style`.

### The bass swap

Underneath most shapes is the bass swap. Two basslines at once is mud, so the
incoming deck enters with its low band cut and the low end changes hands at
one point. The EQ uses Linkwitz-Riley 4th-order crossovers: their bands are in
phase at the crossover and sum flat, so a bass kill removes the bass (-49 dB at
60 Hz). The cheaper design (one low-pass, subtract for the rest) passes a
flat-EQ test perfectly but leaves 62% of the bass amplitude when the low band
is "killed".

**The swap follows the music, not a fixed bar.** Each track carries its bass
stem's level per bar (`bass_bars`, written by `analyze` once stems exist).
The swap waits until deck B's bass has arrived (two bars running). If deck B
has no bass inside the blend, deck A keeps the low end to the last bar. The
swap never moves earlier than designed: moved up to where deck A's bass
dipped, deck B's fader was still nearly closed and the room lost its bass for
26 s. Deck A's high-pass sweep starts at the swap (at the latest 85% of the
way through), not before it. Double drops manage their basses apart and are
left alone.

**The swap lands on a 4-bar line.** Whatever set the swap (generator, model,
preview revision), `transition.phrase_swap` moves it up to the next 4-bar line
of the blend: bar 15 of 24 becomes 16, never earlier, and only in blends of 8
bars or more; double drops and the short gestures keep theirs. DJs swap "on a
phrase boundary, at the start of a new 8, 16 or 32-bar section"
([research](dj_research.md), section 4). Every envelope passes through
`build_envelope_from_params`, which applies it; the arm logs the move as
`bass_swap_on_phrase`.

When deck B's bass would arrive only after the swap that will actually play,
deck B enters that many bars later, and up to 4 bars more if that would start
it in the middle of a sung line. This applies to generated designs with a
managed swap, and only up to 8 bars: a pair that needs more keeps its entry.

### Effects

- **Echo and reverb** take each deck after its EQ and filter, before its
  fader, so an echo of a filtered deck echoes the filtered sound. Each send is
  capped at the headroom deck A's dry level leaves, so deck A plus its sends
  never exceed unity.
- **Echo repeats ring out.** The send only decides what goes into the delay
  line. Repeats return at a fixed level and decay by feedback, so they keep
  sounding past the hand-over until they are 60 dB down. CUT and STOP silence
  them at once.
- **Reverb** is an 8-line feedback delay network, run block-wise with
  preallocated buffers. **Brake** ramps deck A's rate to zero over 1-2 beats.
  The **noise riser** is rendered on a control thread when the transition is
  armed; the callback only plays it back.

## Keeping the energy up: the floor

A crossfade's middle dips to about half level; a cut-out shape can dip to
nothing. The **floor rule** (`transition.repair_floor`) keeps the sum of what
the room hears above a quarter of full level, counting gain times low band (a
high-passed deck counts as having its bass out). The rule counts EQ and gain,
not content, so an open low band over a kickless intro still counts as a
floor. Reading the bass stem here is deferred work
([BLOCKERS.md](../BLOCKERS.md)).

The floor alone missed a real case: an incoming intro with no kick. The
envelopes passed, but the room heard 13 quiet bars. So deck A is now **held
whole until deck B's music arrives**: deck A's envelope waits until deck B's
bar level reaches half of its own median (`deck_a_hold_bars`). That took the
quiet bars on that pair from 13 to 0.

The same rule works at the other end. When deck B goes quiet right where deck
A is due to leave, a phrase-placed blend runs on, up to 8 bars, until deck B's
level is back. It never runs past deck A's mix-out.

## Voices and stems

`python -m djai stems` separates every track into drums, bass, vocals and
other with HDemucs, offline on the GPU. A deck never mixes stems per block.
Instead a named mix (instrumental, acapella, no bass, and so on) is built on a
stem worker thread and swapped under the playhead on a bar line, with the same
crossfaded swap key lock uses. A mix is built as **the original minus the
removed stems**, which reconstructs the original to about -155 dB; summing the
stems instead loses 19-27 dB of residual and sounds thin. A mix is rendered at
the deck's own rate and pitch, so a key-locked deck stays in tune.

What the stems are used for:

- **Vocal clashes are refused.** The supervisor rejects any transition where
  both decks are audible with vocals for a bar or more while the incoming low
  band is open. A vocal-aware design first tries moving deck A earlier or deck
  B later by 8 or 16 bars. Failing that, a stem move takes one voice out, and
  failing that the mix cuts at the planned hand-off.
- **Vocal handoff.** When deck A's singer has to leave, they leave, in order
  of preference:
  - at a **breath**: two quiet beats in deck A's vocal stem;
  - at the **end of a sung line** (a pause of at least 0.3 s between
    transcribed words) in the 4 bars up to the fader crossover. A pause of
    2 s or more in the transcript counts only if the vocal stem is really
    quiet there (6 dB under its median): transcription misses chants and
    ad-libs;
  - with neither in reach, by a fade over a whole bar on the 4-bar line
    nearest the crossover.

  If deck A has a real drop in the blend's second half, the handover waits
  for it and looks for the line end or breath in the 4 bars before it.
  However the exit is chosen, it never ends inside a sung word. After a line
  end or a breath, a half-bar rest separates the two singers. Over a
  whole-bar fade, deck B's voice comes in at the fade's middle, so the room
  is never left without a voice.
- **Deck B's voice comes back between words.** If its planned return falls
  inside one of deck B's words, it moves to the nearest gap between two words
  (0.1 s or longer) within half a bar either way, 0.05 s before the word after
  the gap.
- **Short showy exits keep deck A whole.** Under a generated showy exit of 8
  bars or less, deck A plays unseparated (a separated remainder that short
  sounds watery). Deck B plays instrumental until deck A's fader is under
  half.
- **Short acapellas only.** A separated acapella on its own sounds watery, so
  a bare acapella is allowed for at most 4 bars.
- **The low end** changes hands through the EQ swap (see
  [the bass swap](#the-bass-swap)). The swap also moves to the incoming
  voice's first bar when that comes later, but never before the fader
  crossover. Deck A's bass and drums are not stripped out with stems: the
  separated remainders sounded watery in an A/B test, so that move was
  retired.
- **A held deck A keeps its voice**, and deck B plays instrumental until its
  drop. If the exit after the hold is under 4 bars, deck A's voice goes out
  before the hold instead.

Vocal bars come from the vocal stem (a bar is vocal when the stem is within
12 dB of the mix), which is far more accurate on real music than the spectral
detector it replaced.

Sung words come from a transcription of the vocal stem (faster-whisper,
re-timed by wav2vec2 forced alignment), stored per track as
`cache/stems/<track_id>/words.json`. A track whose words fail their own timing
check, such as a misread language or a vocal chop, is marked untrusted. That
track, like one with no transcript, falls back to the stem levels alone. So
does a track whose stems were separated again after it was transcribed
(`stems --force`): the words are tied to the stems they were timed against.
Transcription is a manual batch for now (`scratch/phase7b/transcribe.py`); see
[BLOCKERS.md](../BLOCKERS.md). Words decide timing only. The lyric text is
unreliable on chops and rap, and is used at most as a tie-break.

## Checking it: preview, critic and revise

A DJ listens to the next mix in headphones before letting it out. The program
cannot listen, so it renders the transition offline through the real signal
path (`preview.py`) on a worker thread, as soon as the transition is armed, and
reduces it to numbers an ear would care about: loudness and any sag in the
middle, both basslines at once, the midranges fighting, two vocals over each
other, the master peak, and whether the two grids agree.

`critic.py` compares those numbers with what real DJs do. `python -m djai
reference` measured 26 transitions in two recorded sets into
`reference_profile.json`: a median and an interquartile range per measure. A
blend inside that range is fine as it is; one outside it has a distance, and a
search (with a fast surrogate calibrated against the one real render) looks
for nearby parameters with a smaller distance.

`revise.py` then decides, in two passes:

1. **Rules**, deterministic and the only ones trusted for safety. Each maps
   one measurement over its limit onto one correction. A blend is unsafe only
   for a peak above `PREVIEW_MAX_PEAK_DBFS`, a vocal overlap or limiting.
2. **The model, optionally, once.** Off by default (D49). It gets the numbers and the rules' answer
   as text and may propose something better. Anything it returns goes through
   the supervisor, and anything that fails is dropped.

The transition fires on time whatever happens here. The whole loop has a
budget (`PREVIEW_BUDGET_MS`, 8 s); out of budget, the armed parameters stand.
New parameters are only swapped in while the hand-off is at least
`PREVIEW_COMMIT_MARGIN_S` away. Grids that do not agree are a grid fault, not a
transition fault, so they force a cut instead of a revision.

## Seeing one

`python -m djai render "Track A" "Track B" --keep-renders` runs a transition
through the same engine code offline and writes the mix plus two CSVs: what the
automation applied per block, and both decks' beats. If a render sounds wrong,
the live engine is wrong in the same way. See [how-to.md](how-to.md).
