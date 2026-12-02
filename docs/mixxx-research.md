# Mixxx research

What djai can learn from Mixxx, the open-source DJ application, for the
2026-10-24 to-do run (`docs/todo-progress.md`).

- Source: https://github.com/mixxxdj/mixxx, commit
  `2f4234b03fe481e8971b6c6c9458abe6b0bdffc3` (2026-10-24), shallow clone kept
  outside this repo.
- Mixxx is GPL. Nothing here is copied, translated or closely paraphrased from
  its code. Findings describe approaches in our own words, with the Mixxx file
  that shows them. djai code that takes an idea from here cites that file.
- Only what the code shows is stated. Anything that could not be confirmed
  from the source is marked [uncertain]. Figures marked "simulation" come from
  running the recurrence offline, not from Mixxx itself.
- Each finding names the djai to-do item it affects ("→ djai 4.4"). Paths are
  relative to the Mixxx repository root.

## Summary: what djai should adopt

- Echo tails: close the **send** on a bar line and let the delay line keep
  ringing. Never stop or clear the delay while repeats are still audible.
  Mixxx cuts tails when an effect is switched off, and lets them ring only
  when the send is turned down. Delay time comes from the beat length; a
  feedback of about 0.65 gives a 4-bar tail at a one-beat delay (→ 4.4).
- Brakes and spins: a short curve that starts slowly and falls sharply,
  0.6–0.9 s for a fast stop, not a linear ramp over a bar (→ 4.5).
- Beat-gated events start at the exact beat offset inside a buffer, as the
  metronome does (→ 4.6).
- CDJ cue: playing → back to the cue and stop; paused off the cue → set the
  cue; paused on the cue → preview while held (→ 1.4; djai has the first two).
- Loading onto a playing deck: Mixxx refuses by default. djai keeps its
  inline Replace/Keep ask and says what Replace does to playback (→ 5.2).
- Key text: one parser for Camelot/Lancelot, OpenKey and letter names, with a
  "+cents" suffix stripped. Tags come from ID3 `TKEY`, MP4
  `initialkey`/`KEY` and Vorbis `INITIALKEY`/`KEY` (→ 3.1).
- BPM scoring: Mixxx does no automatic octave folding; it offers ×½, ×⅔, ×¾,
  ×4/3, ×3/2 and ×2 buttons. Score those ratios as their own error classes
  (→ 3.2).
- Real-time safety matches djai's rules: atomics for control values,
  preallocated buffers, SPSC FIFOs, frees off the audio thread (→ hard
  constraints).

## Summary: what djai should not adopt

- Mixxx's Auto DJ: a linear crossfader driven by play position, with no EQ,
  no filter and no phrase snapping. djai's designed transitions already go
  further (→ 4.x).
- An additive crossfader as the default curve. djai's limiter measurements
  were made with its equal-power law (→ 1.2).
- Mixxx's two known RT gaps: the stem buffer grows inside the callback, and
  Rubber Band with 8 channels waits on a semaphore (→ hard constraints).
- A CDJ cue preview while the button is held. It needs a press-and-hold
  message and a second transport state in the engine, which is out of scope
  for 1.4.

## a. Mixer: EQ, filter, gain, crossfader, meters

- The default EQ is "Biquad Full Kill Equalizer" (BQ EQ/ISO), chosen in code rather than by a setting. (src/effects/presets/effectchainpresetmanager.cpp::getDefaultEqEffect) → djai 1.2
- That EQ chains two designs. For each band, a peaking biquad gives the boost (Q 0.3) and a separate cut biquad gives the cut (low shelf at Q 0.4, mid peak at Q 0.9, high shelf at Q 0.4). A Bessel-4 low-pass isolator then follows: it splits low, mid and high by adding and subtracting delay-compensated low-passed copies of the input. (src/effects/backends/builtin/biquadfullkilleqeffect.cpp::processChannel, src/effects/backends/builtin/lvmixeqbase.h::LVMixEQEffectGroupState::processChannel) → djai 1.2
- Crossovers start at 246 Hz and 2484 Hz in the engine. "Reset to defaults" in Preferences > Mixer sets 250 / 2500 Hz. The band centres are the geometric (log) midpoints of 10 Hz–low, low–high and high–Nyquist. (src/effects/backends/builtin/lvmixeqbase.h::LVMixEQEffectGroupStateConstants, src/preferences/dialog/dlgprefmixer.cpp::slotResetToDefaults region, biquadfullkilleqeffect.cpp::getCenterFrequency) → djai 2.2
- The EQ knob values run 0 to 4 on a log scale, with unity (1.0) at the centre, so the top is about +12 dB. Above a ratio of 0.25 the gain is plain dB. Below 0.25 the biquad cut moves linearly toward -23 dB, and the isolator band gain fades linearly to 0. A knob at its minimum is therefore already a full kill. (src/effects/backends/builtin/equalizer_util.h::createCommonParameters, biquadfullkilleqeffect.cpp::knobValueToBiquadGainDb / knobValueToBesselRatio) → djai 1.2
- Kill Low, Kill Mid and Kill High are separate toggle parameters. A kill does not move the knob. It forces the biquad to -23 dB and the isolator band gain to 0, and the band returns to the knob's value when the kill is released. Band gain changes are ramped across one buffer. When a band turns back on, the ramp waits for the filter's group delay to pass so the change does not click. (biquadfullkilleqeffect.cpp::processChannel, lvmixeqbase.h::processChannel) → djai 1.2
- The per-channel filter knob is the Quick Effect "Filter": a biquad high-pass in series with a biquad low-pass, corners from 13 Hz to 22050 Hz on a log scale. Each filter is skipped (with a ramp-out) once it is fully open. (src/effects/backends/builtin/filtereffect.cpp::processChannel, src/effects/presets/effectchainpresetmanager.cpp::getDefaultQuickEffectPreset) → djai 1.2
- One knob sweeps both filters. Its default is 0.5. The LPF is linked "left": the lower half of the knob sweeps the LPF and the upper half leaves it fully open. The HPF is linked "right", the mirror image. Exactly 0.5 is flat, but the code has no dead-zone band around the centre [uncertain: a controller mapping may add one; none was found in src/]. (filtereffect.cpp::getManifest, src/effects/effectknobparameterslot.cpp::onEffectMetaParameterChanged) → djai 1.2
- Resonance Q runs from 0.4 to 4, default 0.707 (Butterworth). When the HPF and LPF corners come close together, Q is clamped down so the overlap cannot ring. (filtereffect.cpp::processChannel) → djai 1.2
- Order of the deck signal chain: engine buffer, then pregain, then the pre-fader effects (EQ and Quick Effect), then the VU meter. The channel volume fader and the crossfader are applied later, in the mixer. So the deck meter is pre-fader. (src/engine/channels/enginedeck.cpp::process, src/engine/enginemixer.cpp::process) → djai 1.3, 1.6
- Gain is the "pregain" control, an audio-taper pot from -12 to +12 dB with unity at the centre. It is multiplied by ReplayGain, which is clamped to 0–10 and fades over about 1 s when the analysis finishes mid-play. Every gain change is ramped across the buffer to avoid a click. (src/engine/enginepregain.cpp::EnginePregain / process) → djai 1.3
- The channel fader is an audio-taper pot from -20 dB to 0 dB with its default at the top. Below unity it is dB-linear, with a linear overlay so the bottom reaches true silence. (src/engine/enginemixer.cpp::addChannel, src/control/controlbehavior.cpp::ControlAudioTaperPotBehavior) → djai 1.2
- Crossfader, additive mode (the default). The near side stays at 1.0. The far side's gain is 1 - |x|^curve, where curve runs from 0.6 to 1000 and defaults to 1. At the centre both sides are at full gain. (src/engine/enginexfader.cpp::getXfadeGains, src/preferences/dialog/dlgprefmixer.cpp::slotResetToDefaults) → djai 1.2
- Crossfader, constant-power mode. The position is first scaled by a calibration value, 0.5^(1/curve), computed from the curve and not saved. The two gains are made complementary, then normalised so their squares sum to 1. The source comments justify this with listening tests on uncorrelated music, about -3 dB each at the centre. Reverse swaps the two gains at the end. (enginexfader.cpp::getPowerCalibration / getXfadeGains, dlgprefmixer.cpp) → djai 1.2
- The VU meter is not true RMS. It averages the absolute sample value, compresses it with a log10 curve to 0–1, and updates at about 30 Hz. Attack is instant (factor 1.0) and decay is a one-pole step of 0.1 per update. There are separate L, R and mean values, and a value is only written when it changes by more than 1e-4. (src/engine/enginevumeter.cpp::process / doSmooth) → djai 1.6
- The clip indicator turns on when any sample exceeds full scale (|x| > 1.0). It holds for 500 ms, counted in buffers, separately for L and R, plus a combined indicator. (enginevumeter.cpp::process, src/util/sample.cpp::sumAbsPerChannel) → djai 1.6

Adopt:
- Feed contract for the booth: a separate kill flag per band beside the knob value. The kill should not move the knob, so releasing it restores the knob's value.
- One filter value of 0..1, flat at 0.5: the lower half is LPF, the upper half is HPF. Add a small dead zone around 0.5 on the page side so a resting hand reads as flat. That dead zone is our own choice; Mixxx has none.
- Gain stays on the engine side as a ramped pregain, -12 to +12 dB, unity at the centre. Until the engine has one, keep the Gain control `disabled`, per CLAUDE.md.
- Meter: drive it from the engine at about 30 Hz with instant attack and slow decay, plus a 500 ms clip hold. Pick one point (pre- or post-fader) and label it.

Do not adopt:
- Building EQ, filter or crossfader DSP in the page (CLAUDE.md forbids it). Mixxx's biquad-plus-Bessel EQ belongs to the engine, if anywhere.
- The crossfader curve, calibration and reverse preference UI. That is a Preferences feature, outside the booth's scope.
- Calling an absolute-mean log value "RMS" on screen.

## b. Deck transport: Play and Cue

- There are six cue modes: Mixxx (the default, CueDefault=0), Mixxx without blinking, Pioneer, Denon, Numark and CUP. The cue_default control picks the handler. Pioneer, Mixxx and Mixxx without blinking all use the same CDJ logic and differ only in their indicator lights. Denon and Numark share a second handler, and CUP has its own. (src/engine/controls/cuecontrol.h::CueMode, src/engine/controls/cuecontrol.cpp::cueDefault, src/preferences/dialog/dlgprefdeck.cpp::DlgPrefDeck) → djai 1.4
- "At cue" means the play position is within half a frame of the main cue. "At end" means it is at or past the end of the track. Anything else is "elsewhere". (cuecontrol.cpp::getTrackAt) → djai 1.4
- CDJ Cue press. While playing freely (not scratching), or at the end of the track: stop and jump to the cue. While paused at the cue: start a preview, which plays while the button is held. While paused anywhere else: set a new cue at the current position (quantised if quantise is on) and seek to it. When the button is released during a preview: stop and seek back to the cue exactly. While a hotcue preview is running: move the preview to the main cue. (cuecontrol.cpp::cueCDJ) → djai 1.4
- Pressing Play during a preview latches it. The play toggle arrives as a "stop" request, and it is turned into a latched play: the preview ends and the deck keeps playing when the Cue button is let go. (cuecontrol.cpp::updateIndicatorsAndModifyPlay) → djai 1.4
- Denon and Numark Cue press. While paused at the cue: preview while held. In every other case: stop and seek to the cue. In Denon and Numark modes, every play started from pause also moves the cue to the current position (except during a preview, or when started by cue_gotoandplay). (cuecontrol.cpp::cueDenon / updateIndicatorsAndModifyPlay) → djai 1.4
- CUP (Cue-and-Play) Cue press. While playing: stop at the cue. While paused elsewhere: set the cue there. On release while at the cue: start playing. (cuecontrol.cpp::cuePlay) → djai 1.4
- Other explicit actions exist beside cue_default. cue_preview always previews while held, then returns. cue_gotoandstop and cue_gotoandplay do what their names say. cue_goto seeks to the cue and leaves play unchanged. (cuecontrol.cpp::cuePreview / cueGotoAndStop / cueGotoAndPlay / cueGoto) → djai 1.4
- The engine turns a play request into a stop when no track is loaded, when the position is at the end, or in passthrough mode. The widget is always confirmed with the value the engine verified, so the button cannot show a state the engine refused. (src/engine/enginebuffer.cpp::updateIndicatorsAndModifyPlay / slotControlPlayRequest) → djai 1.4, matches the CLAUDE.md working-control rule
- Indicator lights in CDJ modes. Cue blinks fast (250 ms) when a press would move the cue, or slow (500 ms) in Mixxx mode, and is lit solid at the cue. The play light blinks while paused in Pioneer and CUP modes. (cuecontrol.cpp::updateIndicators) → djai 1.4

Adopt:
- CDJ (Pioneer) Cue as the one behaviour: playing goes to cue and stops; paused elsewhere sets the cue; at the cue, hold to preview and return on release; Play while holding latches play. All of it decided on the server from play state and position, using a half-frame "at cue" test.
- Send the verified play state back to the page. The page shows the feed's play value, never its own.
- Show a light when a press will move the cue (Mixxx's fast blink), so a press on a paused deck is not a surprise.

Do not adopt:
- A cue-mode preference with six variants. One CDJ behaviour is enough for an AI-led booth.
- Denon's "every play from pause moves the cue", which moves cue points without the user meaning to.

## c. Loading a track onto a playing deck

- The "LoadWhenDeckPlaying" preference has three values: Reject (the default), "Allow, but stop deck", and "Allow, play from load point". It replaces an older boolean, AllowTrackLoadToPlayingDeck, which still upgrades to Allow. (src/preferences/dialog/dlgprefdeck.h::kDefaultLoadWhenDeckPlaying, dlgprefdeck.cpp::DlgPrefDeck, src/preferences/interface.h::LoadWhenDeckPlaying) → djai 5.2
- The lock is enforced in the UI, at each entry point, not in the player. A drag-enter on a playing deck is ignored, so it gets no drop highlight, and the drop is refused. The "Load to deck" menu item for a playing deck is disabled. Loading from the track table checks again. Preview decks are always allowed. [uncertain: whether controller-script loads bypass it; not traced] (src/util/dnd.cpp::allowLoadToPlayer / handleTrackDragEnterEvent / handleTrackDropEvent, src/widget/wtrackmenu.cpp, src/widget/wtracktableview.cpp::loadSelectedTrackToGroup) → djai 1.7, 5.2
- Mixxx has no confirmation dialog: the choice is a fixed preference (reject, stop, or keep playing). (same files) → djai 5.2
- What a load does to playback. While the new track loads, the engine pauses buffer processing and sets play to the requested after-load value. With Reject or "Allow, but stop deck", that value is false, so the deck stops. With "Allow, play from load point", a drop onto a playing deck passes play=true, and the new track starts at its load point: the setting is main cue, intro, first sound or the beginning, with intro start the default. On load, slip mode resets and the new track's ReplayGain is applied. (src/mixer/playermanager.cpp::slotLoadLocationToPlayerMaybePlay, src/engine/enginebuffer.cpp::loadTrack / slotTrackLoading / slotTrackLoaded, dlgprefdeck.cpp CueRecall) → djai 1.7, 5.2
- "Load into next available deck" only picks a stopped deck, and does nothing if none is free. (playermanager.cpp::slotLoadTrackIntoNextAvailableDeck) → djai 1.7

Adopt:
- Keep the gate at the drop target. A playing deck asks inline (Replace / Keep), as CLAUDE.md already requires. That inline ask is what we use in place of Mixxx's preference. Keep Mixxx's safe default: no silent replace.
- Say on screen what Replace does to playback. Mixxx's two "Allow" options show it is a real choice: stop the deck, or play the new track from its load point. Default to stopping, and decide it on the server.
- An "auto-load" (AI or next free deck) should only target a stopped deck.

Do not adopt:
- A global preference that turns the guard off silently.
- Blocking only at the UI. Also validate on the server (`load` on a playing deck without the confirm flag gets rejected), because Mixxx's check at each UI entry point is easy to leave out of one path.

## d. Effects: echo, reverb, filter, enable/disable tails, loop roll, brake/spinback

**Echo**
- Delay time is set in beats when the deck has a beat grid: the knob value (0 to 2, default 0.5) is multiplied by the rate-adjusted beat length that the deck's BpmControl publishes each buffer (`beat_length.seconds` = beat frames / sample rate / rate ratio). With no grid, the knob reads as seconds. (src/effects/backends/builtin/echoeffect.cpp::EchoEffect::processChannel; src/engine/controls/bpmcontrol.cpp::BpmControl::collectFeatures) → djai 4.4
- Quantisation is of the delay *length*, not the repeat *phase*: with Quantize on, the period is rounded to the nearest 1/4 beat (floor 1/8 beat), and Triplets divides that by 3. Nothing aligns the first repeat to the grid: repeats land on beats only because the input was on a beat and delay = n beats. (echoeffect.cpp::EchoEffect::processChannel) → djai 4.4
- Feedback: one ring buffer (max 3 s, `kMaxDelaySeconds`); each sample written = input×send + delayed×feedback, hard-clamped (saturation stands in for analogue). Default feedback and default send are both db2ratio(-3 dB) ≈ 0.708, so each repeat is −3 dB and reaches −60 dB after ~20 repeats (~5 bars at a 1-beat delay). (echoeffect.cpp::EchoEffect::getManifest, ::processChannel) → djai 4.4
- Send and feedback ramp linearly across one buffer (RampingValue). A change in delay time crossfades the old and new read heads over one buffer, so there is no pitch glide or click. (echoeffect.cpp::EchoEffect::processChannel) → djai 4.4
- Ping-pong: a counter flips sides every half delay period; the amount (0..1, default 0) moves part of one channel into the other and attenuates the far side. The counter is not tied to the beat grid. (echoeffect.cpp::EchoEffect::processChannel) → djai 4.4
- Glitch is the effect closest to beat repeat: every period (1/8 to 2 beats, Quantize rounds to 1/8 beat) it grabs one buffer of input and repeats it. Repeats are one buffer long (buffer-size dependent), and at maximum delay it freezes. (src/effects/backends/builtin/glitcheffect.cpp::GlitchEffect::processChannel) → djai 4.4 (do not use as a model)

**Enable/disable state machine and tails (the key finding)**
- Four states: Disabled, Enabling, Enabled, Disabling. Enabling and Disabling each last exactly one buffer, then become Enabled/Disabled. The effect's own per-channel state and the chain's state are combined; Disabling wins when both are in transit. (src/effects/defs.h::EffectEnableState; src/engine/effects/engineeffect.cpp::EngineEffect::process; src/engine/effects/engineeffectchain.cpp::EngineEffectChain::process) → djai 4.4
- Mixxx does **not** let a tail ring out after an effect is switched off. On the Disabling buffer, Echo ramps its output to 0 over that one buffer and clears its delay buffer. Reverb does the same ramp and re-initialises its state on the next Enabling. Effects that do not ramp themselves get a one-buffer linear crossfade to dry from the engine. (echoeffect.cpp::processChannel; src/effects/backends/builtin/reverbeffect.cpp::ReverbEffect::processChannel; engineeffect.cpp::EngineEffect::process) → djai 4.4
- The chain also sends Disabling when its mix knob reaches fully dry, when input routing is switched off, and when the channel fades out because it becomes inactive (track unloaded, not paused: a paused deck with a track loaded stays active). The chain mix knob ramps linearly per buffer. (engineeffectchain.cpp::EngineEffectChain::process; src/engine/channelmixer.cpp::applyEffectsAndMixChannels; src/engine/channels/enginedeck.cpp::EngineDeck::updateActiveState) → djai 4.4, 4.7
- The way Mixxx lets a tail decay naturally is to leave Echo on and turn **Send** down; Send is the parameter linked to the meta knob by default. Feedback then decays the buffer on its own. Deck effect units sit post-fader (gain is applied before the chain), so an echo tail outlives a fader or crossfader pull as long as the track stays loaded. (echoeffect.cpp::getManifest send LinkType::Linked; src/effects/chains/standardeffectchain.cpp; src/engine/effects/engineeffectsmanager.cpp::processInner) → djai 4.4, 4.7
- Reverb is a bundled plate-style library (lib `Reverb.h`) with decay (default 0.5), bandwidth, damping and send; it has no tempo sync. (reverbeffect.cpp::getManifest) → djai 4.4 [uncertain about the algorithm's origin]

**Filter and beat-gated generators**
- The Filter effect is a first-order biquad LPF in series with an HPF, corners 13 Hz to 22050 Hz on a log scale, Q 0.4..4 (default 0.707). The meta knob drives LPF on its left half and HPF on its right half (LinkedLeft/LinkedRight), with neutral at the centre. When both corners come close, Q is clamped by an empirical curve to avoid a resonant spike. Disabling ramps the corners to fully open, and a filter that leaves its range is "paused" with a fade. (src/effects/backends/builtin/filtereffect.cpp::FilterEffect::getManifest, ::processChannel) → djai 4.2
- Beat-gating example: Metronome uses `beat_fraction_buffer_end` and the beat length to compute the sample offset of the next beat inside the current buffer and starts its click exactly there (it also handles reverse play). On Enabling with sync, it skips the first click to lock phase. White Noise is only a ramped dry/wet with no gating or filtering. (src/effects/backends/builtin/metronomeeffect.cpp::syncedClickOutput, MetronomeEffect::processChannel; whitenoiseeffect.cpp::processChannel) → djai 4.6

**Loop roll, brake, spinback, soft start**
- Loop roll = slip mode on + a beat loop, with a stack of the roll sizes held down. When the last roll is released, slip is turned off, the earlier loop is restored, and playback returns to where it would have been. The loop start snaps to the closest beat when quantize is on (this can be ahead of the playhead, a "catching" loop). (src/engine/controls/loopingcontrol.cpp::slotBeatLoopActivateRoll, ::slotBeatLoopDeactivateRoll, ::slotBeatLoop) → djai 4.4/4.5
- Brake and spinback run on a 1 ms timer that drives `scratch2` through an alpha-beta filter (alpha 1/512, beta (1/512)/1024 × factor, where factors above 1 are compressed to 1+(f−1)/10). The filter is fed a near-zero observation, so velocity decays smoothly; the deck stops when the rate crosses 0.01. (src/controllers/scripting/legacy/controllerscriptinterfacelegacy.cpp::brake, ::scratchProcess; src/util/alphabetafilter.h::AlphaBetaFilter) → djai 4.5
- My offline simulation of that recurrence, brake from rate 1.0, gives a slow start then a sharp fall: factor 1 → 0.83 at 0.5 s, 0.52 at 1 s, stop at ~2.4 s. Factor 20 → ~0.93 s; factor 50 → ~0.58 s. (same files; numbers are my simulation, not Mixxx output) → djai 4.5
- Spinback starts at rate −10 (reverse at 10×, the default in `script.spinback`) and targets −0.01. The engine negates the factor before calling brake; in my simulation that makes beta negative and the rate diverges instead of decaying, so I could not confirm its real curve or duration [uncertain]. Soft start reuses the filter to ramp up to the deck rate. (controllerscriptinterfacelegacy.cpp::spinback, ::softStart; res/controllers/common-controller-scripts.js::script.spinback) → djai 4.5

Adopt:
- Echo-out = keep echo on and ramp **send** to 0 on a bar line; feedback ~0.65 (−3.75 dB) gives −60 dB in ~16 repeats = 4 bars at a 1-beat delay. Clear the buffer only after the tail is under the noise floor. → 4.4
- Derive delay from the live, rate-adjusted beat length every block; round to 1/4 beat; crossfade read heads when it changes. → 4.4
- Gate noise-riser onsets with a "samples until next beat in this block" offset, as Metronome does. → 4.6
- Brake curve shape: a second-order (alpha-beta-style) decay that is slow then steep. Pick the factor that stops in under 1 s, or simply use a cosine or quadratic ramp to 0.01 over 0.6 to 0.9 s. → 4.5
- Combined LP/HP sweep on one knob with a Q clamp near overlap. → 4.2

Do not adopt:
- One-buffer hard ramp plus buffer clear on disable: it kills tails, the opposite of 4.4.
- Glitch-style one-buffer repeats (buffer-size dependent); repeat whole beat fractions instead.
- Spinback's negated-factor path, which is unverified and possibly unstable.
- The unclamped 3 s ring size if djai needs 4-beat delays at slow tempos (4 beats at 80 BPM = 3 s, right at the edge).

## e. Auto DJ: transition timing and shape

- Transition time is a single preference (default 10 s, `kTransitionPreferenceDefault`). A negative value means a gap: no fade, and the next track starts offset by that time. Fade-now uses its absolute value. (src/library/autodj/autodjprocessor.cpp::AutoDJProcessor ctor, ::useFixedFadeTime, ::fadeNow) → djai 4.7
- Cue fallbacks: intro start → first sound (−60 dB N60dBSound cue) or introEnd − transition time; intro end → intro start; outro start → outro end; outro end → last sound, or outroStart + transition time if the user removed it. Times are in seconds divided by the deck's rate ratio. (autodjprocessor.cpp::getIntroStartSecond, ::getIntroEndSecond, ::getOutroStartSecond, ::getOutroEndSecond, ::framePositionToSeconds) → djai 4.7/4.8
- **FullIntroOutro**: the length is min(intro, outro), or whichever is marked. The fade **ends at outro end**, so the full outro and the full intro both play. The length is also capped so the intro finishes before the next track's own outro begins. **FadeAtOutroStart**: the fade **starts at outro start** and lasts min(outro, intro), so the outro's tail may be cut. With neither marked, both modes fall back to the fixed fade time. (autodjprocessor.cpp::calculateTransition) → djai 4.7
- Fixed modes: FullTrack fades over the last N s before the track end; SkipSilence uses last sound / first sound; StartCenterSkipSilence also snaps the crossfader to centre at fade start. The fixed time is shrunk if the next track is too short (to half its remaining time). (autodjprocessor.cpp::calculateTransition, ::useFixedFadeTime) → djai 4.7
- Shape: the crossfader moves **linearly with the outgoing deck's play position** between fadeBegin and fadeEnd. Each position update moves it by the remaining distance × (step / remaining progress), so seeks speed the fade up or pause it. The incoming deck is started (play) at fadeBegin, not before. The outgoing deck is stopped when the crossfader hits the end stop. (autodjprocessor.cpp::playerPositionChanged) → djai 4.7
- Perceived loudness comes from the mixer's crossfader curve, not from Auto DJ: gain = 1 − x^transform (transform 0.6..1000), with an optional constant-power calibration. (src/engine/enginexfader.cpp::EngineXfader::getXfadeGains) → djai 4.8
- Auto DJ never touches EQ, filter, effects or sync, and does not align the fade to beats or phrases. The fade points are raw cue seconds. A manual crossfader move to the far side forces the next track. (autodjprocessor.cpp, whole file: no EQ/sync controls referenced; ::crossfaderChanged) → djai 4.2/4.8

Adopt:
- The two timing modes as explicit options: "end at outro end" (full outro) vs "start at outro start" (cut outro). Length = min(intro, outro). Cap it so the intro ends before the next outro. → 4.7
- Drive transition progress from the outgoing deck's position, not wall-clock, so pauses, seeks and tempo changes stay consistent. → 4.7
- Start the incoming deck only at fadeBegin, and stop the outgoing deck only once its gesture is complete. → 4.7

Do not adopt:
- A linear crossfader as the only shape, with no bass swap: it overlaps basslines (against 4.2/4.8). Put the low-EQ swap on a phrase line.
- Unquantised fade points: snap fadeBegin and fadeEnd and the swap to bar/phrase lines.
- Tying effect reset to deck stop. Mixxx keeps a paused deck "active" (only unloading resets its effects), so a post-fader echo tail survives the stop. Any djai stop or eject during a tail must wait until the tail is silent (4.4/4.7).

## f. Key and BPM detection

- The beat plugins are Queen Mary (the default, first in the list) and SoundTouch. A missing or unknown configured ID falls back to the default. QM uses the complex-spectral-difference onset function with a ~11.6 ms hop, then the TempoTrackV2 beat-period and beat tracker. SoundTouch only returns one BPM and no beat positions, so a constant grid is built from that BPM (`src/analyzer/analyzerbeats.cpp::AnalyzerBeats::availablePlugins/storeResults`, `src/analyzer/plugins/analyzerqueenmarybeats.cpp::finalize`) → djai 3.2
- The "fixed tempo" assumption defaults to true. When true, the beats become a single-BPM grid (BeatGrid-2) with an anchor. When false, they become a BeatMap of "ironed" beat positions (`src/preferences/beatdetectionsettings.h::FixedTempoAssumption`, `src/track/beatfactory.cpp::BeatFactory::makePreferredBeats`) → djai 3.2
- Constant regions: neighbouring detected beats are grouped into a region while each beat stays within 25 ms of the region's projected grid. The accumulated drift is capped at 100 ms and one outlier is allowed. A region needs at least 16 beats to count as long. The tempo is then taken from the longest region in the middle of the track and widened outward across regions that agree (`src/track/beatutils.cpp::retrieveConstRegions/makeConstBpm`) → djai 3.2
- BPM snapping, not octave folding: the analyzer works out a min/max BPM window from the phase tolerance over the region length. It then snaps to the first "nice" value inside that window, in this order: an integer; a half BPM if under 85; a 2/3 multiple if over 127; a 1/3 BPM; a 1/12 BPM. If none fits, it keeps the raw value. The analysis step does not clamp BPM to a range or apply ×2/÷2 (`src/track/beatutils.cpp::roundBpmWithinRange/trySnap`) → djai 3.2
- Octave errors are fixed by hand: each deck has buttons that rescale the BPM by halve, 2/3, 3/4, 4/3, 3/2 and double (`src/engine/controls/bpmcontrol.cpp::BpmControl` beats_set_halve/…/double, `src/track/beats.h::Beats::BpmScale`). Any tempo prior inside the QM TempoTrackV2 library lives in the external lib, not in Mixxx src [uncertain] → djai 3.2
- After a snap, the grid anchor is moved to the beat nearest the track start, by taking it modulo the rounded beat length. Its phase is then shifted by the mean offset of the detected beats that fall within 25 ms of the grid (outliers ignored) (`src/track/beatutils.cpp::makeConstBpm/adjustPhase`) → djai 3.2
- Fast analysis looks only at the first 60 s. A BPM-locked track is never re-analysed. Re-analysis on settings change is off by default (`src/analyzer/constants.h::kFastAnalysisSecondsToAnalyze`, `src/analyzer/analyzerbeats.cpp::shouldAnalyze`) → djai 3.2
- Beat detection on NI stems: the analyzer mixes all stems to stereo, or under the "Enforced" strategy uses only stem 0 (drums by convention). The analyzer comment states the intent as "everything except the drum stem", which does not match what the code does [uncertain] (`src/analyzer/analyzerbeats.cpp::processSamples`, `src/preferences/beatdetectionsettings.h::StemStrategy`) → djai 3.2 / 6.1
- The key plugins are Queen Mary GetKeyMode (the default; tuning 440 Hz, decimation 8) and KeyFinder, which exists only when built with `__KEYFINDER__`. The global key is the key that covers the most frames across the key-change list, a duration-weighted histogram (`src/analyzer/analyzerkey.cpp::availablePlugins`, `src/analyzer/plugins/analyzerqueenmarykey.cpp`, `src/track/keyutils.cpp::KeyUtils::calculateGlobalKey`) → djai 3.2
- Storage: a key is a ChromaticKey enum (24 keys plus INVALID) in a protobuf KeyMap. It carries a source (ANALYZER, FILE_METADATA or USER), the original text and a version/subversion. The analyzer skips any key whose version is current, and also skips old keys unless re-analysis is on (`src/proto/keys.proto::Source`, `src/track/keyfactory.cpp`, `src/analyzer/analyzerkey.cpp::shouldAnalyze`) → djai 3.1
- Notations: Custom, OpenKey, Lancelot, Traditional, the two combined forms, and ID3v2. The default display is Traditional. Tags are written in ID3v2 form. OpenKey 1d is C major and 1m is A minor, stepping round the circle of fifths. Lancelot (numbered like Camelot) is OpenKey rotated by 5 (Lancelot = OpenKey − 5, wrapping at 12) (`src/track/keyutils.h::KeyNotation`, `src/track/keyutils.cpp::s_openKeyToKeys/openKeyNumberToLancelotNumber`, `src/preferences/keydetectionsettings.h`) → djai 3.1
- The text parser tries each form in turn:
  - It first strips a "+/-cents" suffix (Rapid Evolution), then tries the user's custom map.
  - OpenKey: 1-12 followed by d or m.
  - Lancelot: zeros may lead; then 1-12 and a letter. A is minor and B is major. I/L/M count as major modes; D/P/C count as minor.
  - Letter names: an uppercase letter means major and lowercase means minor, unless a suffix ("m", "min", "maj", mode names) overrides it. Sharps and flats, including ♯ and ♭, shift by semitones.

  (`src/track/keyutils.cpp::KeyUtils::guessKeyFromText`) → djai 3.1
- Tag reading: ID3v2 reads TKEY. MP4 reads `----:com.apple.iTunes:initialkey`, falling back to `…:KEY`. Xiph reads INITIALKEY, then KEY. APE writes INITIALKEY. The raw text is kept, and the parsed key replaces the current one only when it is valid and the text changed (`src/track/taglib/trackmetadata_id3v2.cpp`, `trackmetadata_mp4.cpp::kAtomKeyInitialKey`, `trackmetadata_xiph.cpp`, `src/track/track.cpp::Track::replaceMetadataFromSource`, `src/track/keyfactory.cpp::makeBasicKeysKeepText`) → djai 3.1
- Rekordbox: the key name comes from the PDB key table, joined by key_id. The text is normalised through the same parser and stored with source USER, so the analyzer will not overwrite it. The code comment says rekordbox ≥5.4.3 exports "Classic" (Abm, F#…) or "Alphanumeric/Camelot" (1A…12B), and that "1m" and "01A" are not recognised from rekordbox. The regex does accept leading zeros, so the "01A" claim may be outdated [uncertain] (`src/library/rekordbox/rekordboxfeature.cpp::RekordboxFeature` keysMap/readAnalyze area) → djai 3.1
- Serato library import reads the `tkey` field (UTF-16BE) from the database V2 records as plain key text (`src/library/serato/seratofeature.cpp::FieldId::Key`). The Serato file tags (src/track/serato/) carry markers and beatgrid, not a key. Serato's key reaches Mixxx through the normal TKEY/initialkey tags → djai 3.1

Adopt:
- One parser for all key text, in this order: strip cents → OpenKey → Lancelot/Camelot (allow leading zeros, A=minor, B=major) → letter+accidental+mode. Store it as an index from 0 to 23 and keep the raw text. Keep a source tag (analyzer/file/user), and never let the analyzer overwrite a user or imported key.
- Read TKEY, MP4 `initialkey` then `KEY`, and Vorbis INITIALKEY then KEY.
- For 3.2 scoring, report the error after snapping to "nice" BPMs inside a phase-tolerance window, and count halve/double/2:3/3:4 confusions as their own classes rather than as plain misses.
- For constant-region grids: 25 ms phase tolerance, 16-beat minimum region, and the anchor taken from the longest middle region.

Do not adopt:
- Mixxx's rule that a bare lowercase letter means minor. Taggers write "a" loosely, so treat a bare letter as ambiguous.
- Silent snapping that turns a measurement error into a "clean" number. Keep the raw BPM next to the snapped one for scoring.
- QM/SoundTouch as the BPM source. djai already uses Beat This!.

## g. Key lock / Rubber Band

- Keylock engines: SoundTouch, RubberBand "Faster" (R2), "Finer" (R3) and "R3 short window". When the build has Rubber Band, the default is RubberBandFaster. Finer falls back to R2 when the Rubber Band library is older than 2.7/3 (`src/engine/enginebuffer.h::KeylockEngine/defaultKeylockEngine`, `src/engine/enginebuffer.cpp::slotKeylockEngineChanged`) → djai 6b glides
- Options: the stretcher always runs in real-time process mode. R3 adds the Finer engine, ChannelsTogether ("otherwise not mono-compatible", issue #11361) and, optionally, the short window. Changing the option rebuilds the stretcher (`src/engine/bufferscalers/enginebufferscalerubberband.cpp::onSignalChanged/useEngineFiner`) → djai 6b
- Preallocation trick: after setup, the time ratio is set to 2.0 and then back to 1.0. This makes Rubber Band size its internal buffers for slow playback ahead of time. Per-channel deinterleave buffers of MAX_BUFFER_LEN (160000) are allocated once and only ever grow (`enginebufferscalerubberband.cpp::onSignalChanged`, `src/util/defs.h::MAX_BUFFER_LEN`) → djai audio-thread invariants
- Changing the rate in real time: every callback sets the pitch scale and time ratio again, and Rubber Band treats an unchanged value as a no-op. The new rate becomes "effective" for position accounting only from the next input block, so the input consumed is counted at the old rate first. R2 has a minimum speed of 1/128, and there is a loop that steps the ratio away from an inputIncrement of 0 (a SIGFPE guard for old Rubber Band) (`enginebufferscalerubberband.cpp::setScaleParameters/scaleBuffer`) → djai 6b
- Speed limits: keylock is bypassed (pitch follows speed) while scratching, above 1.9× speed, and below 0.1× speed. The stated reason for the low limit is that buffers were preallocated only down to 0.1×, and slower speeds would reallocate (`src/engine/enginebuffer.cpp` pitch/tempo block ~L955-980) → djai 6b
- Latency compensation happens only at reset. After every reset (seek or scaler change), "preferred start pad" frames of silence are pushed in, and "start delay" frames are dropped from the first output, so transients survive. Steady-state latency (`getLatency`) is not fed into the play position anywhere else in src [uncertain whether it is accounted for elsewhere] (`enginebufferscalerubberband.cpp::reset/retrieveAndDeinterleave`) → djai 6b
- The pull loop retrieves what is available, then asks for `getSamplesRequired` more input from the read-ahead manager, and repeats. A second zero-sample read in a row pads with silence to flush. Any remaining shortfall is zero-filled and counted as an underflow (`enginebufferscalerubberband.cpp::scaleBuffer`) → djai 6b
- Threading: for stems (8 channels) the work is split across several RubberBandStretcher instances (stereo pairs, or mono if `keylock_multithreading` is on). A high-priority QThreadPool runs the tasks, and its threads are reserved in advance. The engine thread runs one task itself and waits on each task's semaphore. This is a bounded block on the audio thread, not lock-free (`src/engine/bufferscalers/rubberbandwrapper.cpp::process/setup`, `rubberbandworkerpool.cpp`, `rubberbandtask.cpp::run/waitReady`) → djai 6.1 stems + invariants
- Switching scalers (keylock on/off, or a seek) renders one buffer with the old scaler into a preallocated crossfade buffer, then crossfades linearly into the new one (`src/engine/enginebuffer.cpp::readToCrossfadeBuffer/processTrackLocked` ~L1157) → djai 6b
- `setSignal` is called on all three scalers each callback with the current rate and channel count, so that switching to keylock mid-play does not allocate (`src/engine/enginebuffer.cpp` process ~L1235) → djai invariants

Adopt:
- In pylibrb, run the 2.0→1.0 time-ratio warm-up after construction. Prime with get_preferred_start_pad zeros and drop get_start_delay output after every reset.
- Set the ratio every block, and count consumed input at the old rate until the next input block.
- Bypass the stretch outside roughly 0.1-1.9×. Crossfade one block whenever the stretcher is swapped or reset.
- Use R3 with ChannelsTogether for mono-safe output.

Do not adopt:
- The thread-pool split with a semaphore wait on the callback. In Python it adds GIL contention; use one stretcher per deck.
- Ignoring steady-state latency in beat position. djai's beat clock must follow the mix, so subtract the stretcher latency there.

## h. Audio-thread RT-safety

- Control values: ControlValueAtomic uses a plain `std::atomic<T>` when T is lock-free, which is the case for doubles. Other types get a lock-free ring of 8 slots: the writer advances a write index, and the reader goes back a slot when it sees a write in progress (`src/control/controlvalue.h::ControlValueAtomic/ControlValueAtomicBase/ControlRingValue`) → djai invariants
- GUI to engine: `ControlDoublePrivate::set` runs the behaviour filter, stores the value atomically and emits a Qt `valueChanged` signal. If a confirm handler is connected, it emits `valueChangeRequest` instead, and the owner confirms the value with `setAndConfirm`. Engine code mostly reads values by polling a proxy with a non-blocking get (`src/control/control.cpp::set/setInner`, `src/control/pollingcontrolproxy.h::get`) → djai invariants
- Compound requests (seek, sync mode, slip adopt) are posted from the GUI as atomics (QAtomicInt flags, ControlValueAtomic<QueuedSeek>), and the engine consumes them at the start of its callback (`src/engine/enginebuffer.h` m_queuedSeek/m_iSyncModeQueued/m_slipQuitAndAdopt) → djai invariants
- Track load/unload takes the `m_pause` mutex on the loader thread. The callback only try-locks it: if the lock is busy or no track is loaded, it outputs silence instead of waiting. The code admits that a load while playing clicks (`src/engine/enginebuffer.cpp::process` ~L1243, `loadTrack/ejectTrack`) → djai invariants
- Disk reader: CachingReader allocates 80 chunks of 8192 frames up front from one SampleBuffer, with an LRU list and a free list. The callback sends chunk requests to a reader worker thread through PortAudio-ringbuffer SPSC FIFOs, and gets status updates back the same way. A chunk that is not cached reads as silence, partly available. Hints prefetch about 1024 frames ahead (`src/engine/cachingreader/cachingreader.cpp/.h`, `cachingreaderchunk.h::kFrames`, `src/util/fifo.h`) → djai invariants
- Waking workers: the callback only sets an atomic flag. A scheduler thread sees it and wakes the workers through a wait condition, so the callback never touches a mutex (`src/engine/engineworkerscheduler.cpp::workerReady/runWorkers`) → djai invariants
- Effects: the GUI side owns requests and sends their pointers over a two-way rigtorp SPSC MessagePipe. The engine applies them at callback start and replies, and the GUI deletes them later (garbage collection off the RT thread) (`src/util/messagepipe.h`, `src/engine/effects/engineeffectsmanager.cpp::onCallbackStart`, `src/effects/effectsmessenger.cpp`) → djai invariants
- Fixed maximums: 8192 frames per callback and 160000 for MAX_BUFFER_LEN. Scratch buffers are sized to these maximums at construction, and effect lists reserve 256 entries (`src/util/defs.h`, `src/engine/enginemixer.cpp` ~L878, `engineeffectsmanager.cpp` ctor) → djai invariants
- Known gaps the code itself admits: the stem buffer grows inside the callback if it is too small, a sample-rate change reallocates Rubber Band (TODO comment), and an effects path "might allocate" (`src/engine/channels/enginedeck.cpp::processStem`, `enginebufferscalerubberband.cpp::onSignalChanged`, `engineeffectsmanager.cpp` ~L243) → djai invariants

Adopt:
- One atomic slot per scalar control, written by the server and read once per block by the callback. Post compound commands (seek, load, swap) as one message the callback drains at block start.
- Try-lock or flag checks only on the callback, never blocking. Output silence or the previous buffer when data is not ready.
- Size every buffer for the worst-case block at startup. Treat a cache miss as silence plus a prefetch hint, and count underflows.

Do not adopt:
- Mixxx's lazy "grow when too small" inside the callback. Size stem buffers when the track loads.
- The Qt signal fan-out from set(). djai's feed frame plus `busy()` already covers this.

## i. Stem files (NI STEMS)

- Detection and format: an MP4 is treated as a stem file if it has a `moov/udta/stem` atom, with a fallback on the `.stem.mp4`/`.stem.m4a` extension. The manifest is JSON with a version and a stems array of name and colour, plus default colours and names. Exactly 4 stems are expected, up to kMaxSupportedStems = 4 (`src/track/steminfoimporter.cpp`, `src/engine/engine.h::kMaxSupportedStems`) → djai 6.1
- Decoding: FFmpeg 5.1 or later. Stream 0 (the pre-mastered mix) is skipped, and every stem stream must be stereo with the same codec and sample rate as the first. A stem mask can open only some stems. With stem channels requested, the source interleaves them into 8 channels; in stereo mode it sums them (`src/sources/soundsourcestem.cpp`) → djai 6.1
- The engine carries 8 channels through the read-ahead and keylock path. Rubber Band processes all 8, and each stereo pair can run on its own worker (`src/engine/bufferscalers/rubberbandwrapper.cpp`) → djai 6.1
- Mixing and control, per deck:
  - Each of up to 4 stems has a `[ChannelN_StemM]` volume potmeter (default 1), a mute button and a VU meter. A read-only `stem_count` reports how many stems the loaded track has.
  - The engine pulls each stem out to stereo and runs that stem's own post-fader effect chain (quick FX). It applies a gain ramped from the cached previous gain, to avoid crackle, writes the stem back and then sums all stems.
  - Gains reset on load when `[Mixer Profile] stem_auto_reset` is on, which is the default.

  (`src/engine/channels/enginedeck.cpp::EngineDeck ctor/processStem/onTrackLoaded/cloneStemState`) → djai 6.1
- No separation: Mixxx plays stems that already exist and does not run any source separation model (no such code found under src/) → djai 6.1

Adopt:
- Read NI `.stem.mp4` directly, skip stream 0, and use the manifest names and colours. That gives free studio stems where they exist, so the HDemucs cache is only needed as the fallback.
- Ramp each stem's gain from its previous value across the block.
- Treat stem 0 as drums for beat/grid analysis when the manifest follows the convention.

Do not adopt:
- Running the stretcher on every stem channel all the time. djai's bar-line buffer swaps on cached stems are cheaper.
- Summing stems for analysis when the original mix is available. Mixxx discards the mastered mix; djai should keep it for loudness and analysis.
