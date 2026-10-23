# SPEC — an AI DJ that holds a room

Twelve sections. Each says what the system must do and how we will know it does
it. Nothing here is a design: the modules decide how, and the phase briefs
decide when.

**Provenance.** This file was reconstructed on 2026-09-22 from the phase briefs
(which name the sections each phase implements) and from the code as it stands.
Where a requirement appears below, it came from a phase brief or from an
invariant already being enforced in the codebase. Nothing was invented to fill
a gap; sections thinner than others are thinner because the briefs said less.

**Quality bar.** Club-grade: indistinguishable from a competent human DJ over a
60–90 minute set. Transition feel reference is David Guetta and James Hype.

## Invariants

These hold in every section and every phase.

* Nothing blocks the audio callback: no allocation, no locks, no I/O in the
  real-time thread.
* Every action is tempo-relative and phase-locked. No clicks, dropouts or hard
  cuts — including on error paths, aborts and interrupts.
* Stretch is applied exactly once per audio path. An already-stretched buffer
  is never stretched again.
* Human corrections are authoritative and survive re-analysis.
* Operator song requests are never silently dropped, substituted or reordered.
* Cache schema changes are versioned, backward compatible, and have a
  migration path.
* Claims are backed by measurement. A heuristic is labelled a heuristic; a
  proxy metric is labelled a proxy; no trained model is claimed that does not
  exist.

---

## §1 — Real-time perception and timing

*Phase 1.1, Phase 2.1.*

The substrate everything else reacts on.

* A feature bus carrying, as timestamped snapshots out of the callback: bar
  position, bars to phrase end, time to downbeat, energy, EQ/filter/loop state,
  per-deck tempo and phase, master tempo, and current stretch ratio.
* The bus is wait-free from the callback's side. A stalled or slow consumer
  never affects audio.
* A priority scheduler with three bands: Immediate (0–2 bars), Short (4–8
  bars), Medium/Long (16–32+ bars). Interruptible, with cancellation tokens.
* Glue primitives to mask an interrupt: short reverse, noise riser, filter
  swell, volume dip.
* Micro-timing offsets of ±10–40 ms with groove templates.
* A feel clock that re-locks phase within a tested bound.
* The master tempo glide (§10) is scheduled here, as a Medium-band action.

**Known when:** bus p99 latency under 50 ms; a stalled consumer provably cannot
affect audio; "go harder now" produces an audible correction within 8 bars,
averaged over 50 randomised runs; cancelling mid-transition is artifact-free by
null test against a reference render.

## §2 — Track understanding

*Phase 2.2.*

What a track is, beyond BPM and key.

* Section labels with confidence.
* Energy per bar, per phrase and whole-track.
* Vocal activity.
* Ranked mix-in and mix-out regions, each with an inspectable mix-point
  quality score.
* Embeddings, by a documented method.
* An uncertainty figure on every derived feature.
* Versioned sidecars. Manual structure corrections are never overwritten.

**Known when:** agreement with the operator's own annotations on 10+ tracks is
reported honestly, disagreements included; manual corrections survive
re-analysis; old caches still load.

## §3 — Action language and composition

*Phase 2.3.*

The vocabulary between the thinking layers and the decks.

* A strict JSON schema covering: cueing with a target mix point; fader, EQ and
  filter trajectories; loop, roll and beat-jump with in-phase exit; pitch and
  tempo rides; timed FX; dynamics; multi-deck coordination.
* Three layers: intent → strategy → execution.
* Tempo-relative trajectory generators.
* A supervisor that rejects or repairs dangerous combinations, including any
  action that would exceed the stretch cap (§10). Every existing validation
  rule is kept.
* The language layer is a local Ollama `llama3.1:8b`. Every model-facing
  interface assumes a small model: strict schemas, short prompts, aggressive
  validation, deterministic fallback when parsing fails.

**Known when:** a 1,000-payload fuzz test yields zero exceptions reaching the
scheduler and zero artifacts; `llama3.1:8b` schema-valid rate over 20+ intents
is reported honestly.

## §4 — Transition craft

*Phase 3.1.*

* Every transition template is parameterised.
* Transitions are generated contextually from the track pair, energy, BPM gap
  and mix-point quality — not chosen from a fixed list.
* Generation is seeded and deterministic.
* A diversity penalty stops shapes repeating.
* Two modes: invisible and showy.
* Every generated transition passes the supervisor.

**Known when:** no transition shape repeats past the diversity threshold over a
90-minute simulated set; 200 random track pairs render artifact-free; invisible
and showy are audibly distinct.

## §5 — Closed-loop feedback

*Phase 4.1.*

* Master-output proxies: energy variance, spectral flux, loudness dynamics.
  Labelled as proxies.
* An optional room mic, off by default.
* An "is this working?" model routing corrections through the Short band.
* Operator feedback ("that worked", "too early", "more like this") ingested as
  labelled events.
* Adaptation is bounded.

**Known when:** simulated energy drops and spikes are corrected within one
phrase, with no oscillation over 60 minutes; disabling the room mic changes
nothing but signal quality.

## §6 — Set planning and narrative

*Phase 3.3.*

* Crash-safe persistent set state, folding in the cue queue (§12).
* Planning at three horizons: 1–2 tracks, 15–30 minutes, full set.
* Soft plans, revised as the night moves.
* Cued tracks are hard constraints the plan routes around.
* Contrast, tension and release, thematic callbacks, controlled risk.
* A tempo arc planned so BPM gaps stay inside the stretch cap, or use a
  tempo-bridge transition.
* A narrative critic, with a non-LLM fallback.
* Persona conditioning.
* Plan fit is a ranking factor in suggestions.

**Known when:** a 90-minute plan is critic-scored and logged before playback,
with no planned transition exceeding the stretch cap; adding a cue mid-set
produces a revised plan within one track that honours it, and off-plan events
do the same; set state survives a process kill.

## §7 — Observability and evaluation

*Phase 1.2.*

* Every decision logged with its triggering snapshot, the action, the timing
  and the outcome window.
* The log is versioned, append-only and replayable offline.
* A scenario suite: clean two-track mix; multi-track set with differing BPMs;
  forced energy drop; forced analysis failure; rapid cueing.
* Per-version metrics with a baseline diff. Proxy metrics labelled as proxies.

**Known when:** a recorded session replays offline and reproduces the same
decision sequence; logging causes no measurable change in callback timing.

## §8 — Learning and style

*Phase 4.2.*

* Preference learning from the logs, including which suggestions the operator
  cued and which they ignored.
* Style conditioning.
* Incremental analysis for new tracks.
* Night-specific adaptation kept separate from stable knowledge.
* Versioned models with tested rollback.
* Where data is insufficient, the pipeline is built and the gap is stated.

**Known when:** a controlled replay shows preference updates changing
behaviour, including suggestion ranking, and rollback restores prior behaviour
exactly; adding one track triggers incremental analysis only.

## §9 — Live robustness

*Phase 5.1.*

* A failure-mode catalogue with an intentional-sounding recovery for each:
  analysis failure, corrupt file, sudden silence, device fault, MC
  interruption, crowd shift, model unavailable, tempo desync, cued file
  missing or unreadable.
* Co-pilot mode.
* An override path faster than the AI path, reaching the Immediate band
  directly.
* Bidirectional hand-off.

**Known when:** every catalogued failure mode has an adversarial test with
continuous, artifact-free audio; a missing cued file reports to the operator
and the queue continues; a full set runs on deterministic fallback alone with
the model unavailable; human takeover and hand-back each complete within one
bar.

## §10 — Audio engine robustness and performance

*Phase 0B, Phase 1.3.*

* Streaming or chunked stretch.
* Graceful handling of sample-rate change, device hot-plug, extreme tempo
  ratios, corrupted analysis and pathological files.
* Master tempo follows the set: when a transition completes, the clock glides
  from the outgoing tempo to the incoming track's **native** BPM over a
  configurable number of bars (default 16), with no audible jump. During a
  blend the incoming track is matched to the current master; the glide starts
  once the outgoing track is out.
* The glide runs through the scheduler as tempo-relative automation, never as
  a per-sample tempo change inside the callback.
* Stretch deviation from a track's native BPM is capped (configurable, default
  ±8%). Beyond it, half/double-time equivalence is used if that lands inside
  the cap; otherwise the planner chooses a different transition or a different
  track. The cap is never exceeded silently.
* A manual "lock master BPM" option, off by default.
* No non-Python rewrite. If Python cannot hit the targets, the numbers are
  reported and work stops there.

**Known when:** master BPM converges to each incoming track's native BPM within
the configured glide, logged and asserted; a track solo at native tempo renders
at stretch ratio 1.0 and matches its source by null or spectral comparison;
logged stretch ratio never exceeds the cap across a 20-track randomised set;
stretch is applied exactly once per path; zero samples reach full scale before
the limiter; sample rate is identical at every stage; a 4-hour soak and a
10-minute rapid-cue test complete with zero dropouts; device unplug/replug
recovers without a crash; latency and jitter are reported as numbers.

## §11 — Data, cache and provenance

*Foundation; Phase 0A.*

Who said what about a track, and whether it can be trusted.

* Per-track `.json` + `.npz` sidecars: BPM, beat and downbeat grid, grid
  confidence, key/Camelot, per-beat RMS.
* Schema changes are versioned and backward compatible, with a migration path.
* `grid_manually_corrected` marks a human's grid fix. It is authoritative and
  survives re-analysis.
* No confidence value is ever written that was not genuinely computed.
* A grid below the preflight confidence bar that no person has vouched for is
  **quarantined**: excluded from autonomous selection, still playable and
  cueable by hand, reported by preflight as a warning, and cleared the moment
  the grid is corrected.
* Preflight names every failing track with its path. No truncation.

**Known when:** preflight passes with every remaining low-confidence track
quarantined; re-analysis leaves previously passing tracks bit-identical; a
regression test exists for each root-cause class found.

## §12 — Control surface

*Phase 5.2.*

No decision logic lives here. It shows what the system is doing and lets the
operator take over.

* Live set state, energy history, master BPM, per-deck stretch ratio.
* The upcoming plan.
* A suggestions panel showing, per candidate: BPM gap and stretch needed (or
  half/double-time match), Camelot relation, energy delta, similarity score
  and mix-point quality. Already-played and quarantined tracks excluded.
* A cue queue with reorder and remove. Cue modes: play next, play after N
  tracks, play now. Cued tracks override autonomous selection, in queue order.
* Track lookup by deterministic fuzzy matching on title and artist, tolerating
  typos, missing "feat." credits and remix tags. The model extracts only the
  intent and the search text; it never picks the track. Multiple close matches
  return candidates; no match says so. It never guesses.
* Confidence, and which tracks are quarantined.
* An autonomous/assisted mode switch.
* On-demand explanations built from logged inputs, never post-hoc.
* One-action overrides. Chat parse failures are visible.
* `suggest` and `cue <query>` work from the REPL with the model unavailable.
* The cue queue is persisted and survives a process kill.

**Known when:** `suggest` returns ranked candidates with every reason field
populated; fuzzy lookup resolves a test list of misspelled and partial queries,
returns candidates when ambiguous and reports no match when there is none;
"play now" is audible within 8 bars and artifact-free; a cue exceeding the
stretch cap prompts with bridge options and stays queued until resolved; a UI
override lands within one bar; UI polling has no timing impact.
