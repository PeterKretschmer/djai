"""Runtime configuration, all overridable by environment variable.

THREADING CONTEXT: read at import time on the main thread. Nothing here is
mutated after startup, so any thread may read these values.

Every setting is a module-level constant so the audio and intent layers can
import them without passing a config object around.
"""

from __future__ import annotations

import os

__all__ = [
    "EVAL_LOW_BAND_HZ",
    "EVAL_LOW_DIP_DB",
    "EVAL_LOW_DIP_MIN_S",
    "EVAL_WINDOW_S",
    "EVAL_VOCAL_AUDIBLE_GAIN",
    "EVAL_CUT_WINDOW_S",
    "EVAL_WORD_HOLD_S",
    "EVAL_PHRASE_BARS",
    "EVAL_VOCAL_OVERLAP_MS",
    "ANNOTATION_TOLERANCE_BEATS",
    "STRUCTURE_DROPS",
    "STRUCTURE_PHRASES",
    "STRUCTURE_BASS_RETURN_DB",
    "DROP_MIN_CONFIDENCE",
    "DROP_ADD_CONFIDENCE",
    "SHOWY_MIN_CONFIDENCE",
    "NARRATIVE_ENABLED",
    "NARRATIVE_SEGMENTS",
    "AGGRESSION_SPAN",
    "SHOWY_AGGRESSION_SLACK",
    "KEY_SHIFT_TIER2",
    "KEY_SHIFT_ENABLED",
    "STEMS_ENABLED",
    "STEMS_OWN_INSTRUMENTAL",
    "KEYSHIFT_LSD_MARGIN_DB",
    "TRANSITION_MEMORY_PATH",
    "MEMORY_STEP",
    "MEMORY_DECAY",
    "MEMORY_BOUND",
    "MEMORY_TYPE_SCALE",
    "SHOWY_SETUP_BARS",
    "VOCAL_CLASH_LOW_CUT_EXCEPTION",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "OLLAMA_WARMUP_TIMEOUT_S",
    "OLLAMA_KEEP_ALIVE",
    "AUDIO_BLOCKSIZE",
    "TRANSITION_BARS",
    "ECHO_MAX_SECONDS",
    "TRANSITION_MIN_GRID_CONFIDENCE",
    "TRANSITION_DESIGN_WAIT_S",
    "LIMITER_KNEE",
    "LIMITER_RELEASE_MS",
    "LIMITER_SUBBLOCK",
    "LIMITER_LOG_REDUCTION_DB",
    "LOUDNESS_TARGET_LUFS",
    "LOUDNESS_MAX_TRUE_PEAK_DBTP",
    "TEMPO_AMBIGUITY_RATIO",
    "TIME_STRETCH_ENABLED",
    "MAX_STRETCH_RATIO",
    "STRETCH_DEADBAND",
    "WINDOW_RATE_TOLERANCE",
    "STRETCH_CACHE_SIZE",
    "FEATURE_BUS_CAPACITY",
    "MASTER_GLIDE_BARS",
    "MASTER_TEMPO_LOCKED",
    "CLOSED_LOOP_ENABLED",
    "ROOM_MIC_ENABLED",
    "KEY_LOCK_DEFAULT",
    "FILTER_KNOB_RESONANCE",
    "CUE_RING_BLOCKS",
    "RECORD_ENABLED",
    "RECORD_DIR",
    "RECORD_RETENTION",
    "RECORD_RING_SECONDS",
    "FALLBACK_ENABLED",
    "FALLBACK_STALL_MS",
    "FALLBACK_UNDERRUN_BURST",
    "FALLBACK_WATCHDOG_HZ",
    "PREFLIGHT_MIN_GRID_CONFIDENCE",
    "PREFLIGHT_MIN_DISK_MB",
    "PREFLIGHT_MIN_FREE_MEMORY_MB",
    "PREFLIGHT_MAX_DECODE_CHECKS",
    "PREFLIGHT_MIN_BITRATE_KBPS",
    "CROWD_FRESH_MINUTES",
    "TRANSITION_ZONE_BARS",
    "PREVIEW_ENABLED",
    "PREVIEW_BUDGET_MS",
    "PREVIEW_MS_PER_AUDIO_S",
    "PREVIEW_PRE_ROLL_S",
    "PREVIEW_COMMIT_MARGIN_S",
    "PREVIEW_MAX_ROUNDS",
    "PREVIEW_CONTEXT_BARS",
    "PREVIEW_LLM_REVISION",
    "PREVIEW_LLM_TIMEOUT_S",
    "PREVIEW_MAX_LOUDNESS_DIP_DB",
    "PREVIEW_MAX_LOW_OVERLAP_BARS",
    "PREVIEW_MAX_SPECTRAL_CLASH",
    "PREVIEW_MAX_PEAK_DBFS",
    "PREVIEW_MIN_PHASE_COHERENCE",
    "PREVIEW_BAND_PRESENT_FRAC",
    "RENDER_ALIGN_DROPS",
    "TRANSITION_FILTER_SWEEP_BASS_HOLD",
    "TRANSITION_DOUBLE_DROP_LOUDER",
    "TRANSITION_ECHO_OUT_TAIL",
    "TRANSITION_BACKSPIN_FAST",
    "TRANSITION_RISER_GATED",
    "TRANSITION_HOLD_INCOMING",
    "TRANSITION_BASS_SWAP_ON_PHRASE",
    "TRANSITION_FLOOR_READS_BASS",
    "TRANSITION_FLOOR_HOLDS_A",
    "TRANSITION_HP_AFTER_SWAP",
    "BASS_PRESENT_UNDER_LOUD_DB",
    "DROP_NEEDS_LEVEL",
    "TRANSITION_VOICE_WAITS_FOR_DROP",
    "STEMS_OVERLAP",
    "STEMS_SHIFTS",
    "STEMS_STRIP_DOWN",
    "REKORDBOX_MP3_OFFSET_MS",
    "TRANSITION_DROP_AT_HANDOVER",
    "TRANSITION_DOUBLE_DROP_WHOLE",
    "TRANSITION_ECHO_OUT_LONG",
    "TRANSITION_LOOP_ROLL_SHORT",
    "TRANSITION_CUT_INTO_DROP",
    "TRANSITION_SWAP_NEAR_LINE",
    "TRANSITION_EXIT_ON_PAUSE",
    "TRANSITION_VOICE_AT_LINE_START",
    "HANDOFF_CLOSE_GAP",
    "HANDOFF_MAX_GAP_S",
    "HANDOFF_BACK_BARS",
    "HANDOFF_SPARSE_FRACTION",
    "TRANSITION_PHRASE_MATCH",
    "TRANSITION_B_CARRIES_A_BREAK",
    "TRANSITION_END_BEFORE_BREAK",
    "TRANSITION_HAND_OVER_TRIM",
    "TRANSITION_COOL_DOWN",
    "TRANSITION_HOOK_ENTRY",
    "TRANSITION_MID_DIP",
    "SELECTOR_TEXTURE_MEMORY",
]


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


#: Where the local Ollama server is listening. Override with OLLAMA_BASE_URL.
#: Not "localhost": Windows tries IPv6 first, where Ollama does not listen, and
#: every new connection then takes 2 s (D48).
OLLAMA_BASE_URL: str = _env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

#: The local model used for intent parsing. Override with OLLAMA_MODEL.
OLLAMA_MODEL: str = _env_str("OLLAMA_MODEL", "llama3.1:8b")

#: Hard ceiling on one inference request. Past this the fallback chain takes
#: over -- a slow answer is worth less than a responsive prompt.
OLLAMA_TIMEOUT_S: float = _env_float("OLLAMA_TIMEOUT_S", 8.0)

#: The startup warmup gets far longer: a cold load of an 8B model off disk into
#: VRAM is a multi-second stall, and it happens once. It runs in the background,
#: and giving up cancels the load, so the next call starts it over: at 60 s that
#: was every set with a cold model (49-148 s to load, then up to 15 s for its first
#: schema).
OLLAMA_WARMUP_TIMEOUT_S: float = _env_float("OLLAMA_WARMUP_TIMEOUT_S", 300.0)


def _keep_alive(raw: str) -> int | str:
    """Ollama's keep_alive: a number of seconds (-1 forever, 0 unload now) or
    a duration string such as "30m"."""
    try:
        return int(raw)
    except ValueError:
        return raw


#: How long Ollama keeps the model in VRAM after a request (Phase 7a step 10).
#: -1 is for good: a cold load of the 8B model costs about 49 s, and with a
#: 30-minute timeout a quiet half hour mid-set paid it on the next command. Every
#: request sends this; the model is unloaded explicitly instead -- when `play`
#: ends and before the GPU batch jobs (`stems`, `analyze`). Override with
#: OLLAMA_KEEP_ALIVE (e.g. "30m").
OLLAMA_KEEP_ALIVE: int | str = _keep_alive(_env_str("OLLAMA_KEEP_ALIVE", "-1"))

#: Frames per audio callback. 2048 at 44.1 kHz is ~46 ms of headroom per block,
#: which is what lets the stream ride out the CPU and GPU spikes that local
#: inference causes on the same machine. It is still well inside the 100 ms
#: budget for a panic `cut`. Override with AUDIO_BLOCKSIZE.
AUDIO_BLOCKSIZE: int = _env_int("AUDIO_BLOCKSIZE", 2048)

#: Length of a transition, in bars. 24 bars is ~45 s at 128 BPM.
#:
#: Measured, not chosen: across 26 marked transitions in two professional sets,
#: every single one ran longer than the 16 bars this used to be, the shortest
#: being 22.4. The reference that transfers is the Peak Hour Tech House set --
#: 128.0 BPM against this crate's 127 median, same dance/pop family -- whose
#: blends measure 25.68 bars (IQR 25.6-26.8). 24 is the nearest musical length.
#:
#: The other set (Four Tet, long-form instrumental electronica) measures 37
#: bars; that one is real but does not transfer to vocal pop, where a longer
#: blend means more of two vocals over each other. See docs/tuning.md.
#: Override with TRANSITION_BARS.
TRANSITION_BARS: float = _env_float("TRANSITION_BARS", 24.0)

#: Below this grid confidence a blend is not attempted and the switch is made
#: instant instead. Deliberately separate from the preflight floor: preflight
#: asks "is this track analysable at all" and fails the whole run, while this
#: asks "can a 24-bar blend hold phase against this grid" for one transition.
#: On the v5 scale, tracks that detect cleanly score 0.42-0.64 and the ones
#: whose tempo is doubtful score 0.17-0.24, so this sits between them.
TRANSITION_MIN_GRID_CONFIDENCE: float = _env_float(
    "TRANSITION_MIN_GRID_CONFIDENCE", 0.25
)

#: How long the autopilot will hold off arming a transition while a design is
#: still being written, in seconds.
#:
#: Measured: llama3.1:8b answers in 1.1-3.7 s on this machine, and the
#: autopilot ticks every 0.5 s -- so without a deliberate wait the design was
#: never ready and every transition silently fell back to a preset. The lead
#: window is around 105 s, so waiting a few seconds costs nothing; the wait is
#: additionally cut short if the outgoing track is running out.
TRANSITION_DESIGN_WAIT_S: float = _env_float("TRANSITION_DESIGN_WAIT_S", 12.0)

#: Master limiter. Gain reduction begins here and approaches the ceiling
#: asymptotically, so the onset is gradual rather than a corner. Measured
#: need: a beatmatched blend of two loudness-war masters peaks at 1.48, and
#: the sources alone already exceed 1.0, so something has to give and it
#: should not be a hard clip.
#:
#: RAISED from 0.70 to 0.90 in Phase 1. With every track normalised to
#: LOUDNESS_TARGET_LUFS the limiter is true-peak safety only. Measured before
#: the change: a 30-minute offline set had it reducing gain on 38,071 of 38,759
#: blocks, 23,038 of them by more than 1 dB -- gain-riding, not protection.
LIMITER_KNEE: float = _env_float("LIMITER_KNEE", 0.90)

#: How fast the limiter lets go after a loud passage, in milliseconds. Long
#: enough not to pump on every kick, short enough not to duck a whole phrase.
LIMITER_RELEASE_MS: float = _env_float("LIMITER_RELEASE_MS", 150.0)

#: Gain is recomputed every this many frames. 64 is ~1.5 ms: short enough that
#: the gain envelope is smooth to the ear, long enough that the per-block cost
#: stays trivial. Attack is instantaneous within a sub-block, which is what
#: makes the ceiling a guarantee rather than a hope -- no lookahead, and so no
#: added latency on a monitor path a DJ is cueing against.
LIMITER_SUBBLOCK: int = _env_int("LIMITER_SUBBLOCK", 64)

#: Longest echo the `echo_out` delay line has to hold, in seconds. The ring is
#: allocated once at this size so no tempo ever needs a bigger one mid-set: a
#: dotted eighth at 60 BPM is 0.75 s, and 2 s leaves room for the tail.
ECHO_MAX_SECONDS: float = _env_float("ECHO_MAX_SECONDS", 2.0)

#: Limiter gain reduction beyond this many dB is logged. With loudness
#: normalisation in place, it indicates a bug rather than a hot master.
LIMITER_LOG_REDUCTION_DB: float = _env_float("LIMITER_LOG_REDUCTION_DB", 1.0)

#: Integrated loudness (BS.1770, LUFS) every track is normalised to at load.
LOUDNESS_TARGET_LUFS: float = _env_float("LOUDNESS_TARGET_LUFS", -14.0)

#: No track is played so loud that its true peak passes this, in dBTP. Measured
#: on the 96-track library: every track needs cutting to reach the target
#: (median -6 dB), yet 14 would still peak above -1 dBTP there -- decoded MP3s
#: overshoot -- so those are cut further and land somewhat under the target.
#:
#: The peak capped is the higher of the file's true peak and its true peak as a
#: deck plays it, through the three-band EQ at unity. That EQ is flat in level
#: but rotates phase: a 20-minute run measured a track reaching 1.025 into the
#: limiter while its file's true peak, after gain, was -2.6 dBTP. The
#: crossovers had raised it 3.1 dB, and capping on the file alone let it through.
LOUDNESS_MAX_TRUE_PEAK_DBTP: float = _env_float("LOUDNESS_MAX_TRUE_PEAK_DBTP", -1.0)

#: A track is flagged for review when the grid at twice its detected tempo
#: scores at least this fraction of the detected grid's onset agreement -- and
#: twice the tempo is itself a tempo the detector searches. See
#: :func:`djai.analysis.tempo_ambiguity` for why the second condition exists.
TEMPO_AMBIGUITY_RATIO: float = _env_float("TEMPO_AMBIGUITY_RATIO", 0.85)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


#: Match tempo by pitch-preserving time-stretch rather than by resampling.
#: Resampling a track 6% moves it a measured 100 cents -- a full semitone --
#: which is fine in a prototype and not fine in a club. Set to 0 to fall back to
#: resampling everywhere.
TIME_STRETCH_ENABLED: bool = _env_bool("TIME_STRETCH_ENABLED", True)

#: Widest tempo change we will ask for, as a fraction. Beyond this the selector
#: should never have offered the track, and the stretch is refused.
MAX_STRETCH_RATIO: float = _env_float("MAX_STRETCH_RATIO", 0.08)

#: Below this much tempo difference, stretching is not worth the CPU: 0.2% is
#: under 4 cents, which is inaudible.
STRETCH_DEADBAND: float = _env_float("STRETCH_DEADBAND", 0.002)

#: How far a deck's rate may sit from a one-rate window render (a stem mix
#: rendered at the deck's tempo) before it leaves it. The supervisor bends the
#: rate up to 0.5% to correct drift; the deck steps at rate/stretch, so a nudge
#: plays as a nudge -- which a glide ramp cannot allow, but a flat window can.
WINDOW_RATE_TOLERANCE: float = _env_float("WINDOW_RATE_TOLERANCE", 0.006)

#: How many stretched copies to keep. Each is a full decoded track -- measured
#: at 72 MB for 3.6 minutes and 81 MB for four, at 44.1 kHz stereo float32 --
#: so this is a memory ceiling, not a hit-rate tuning knob: only the cued track
#: and the live one are ever needed. Two, not four, since Phase 2: four could
#: hold 323 MB of copies for no gain, on a 16 GB machine that also runs an 8B
#: model and has had the OS kill processes for low memory.
STRETCH_CACHE_SIZE: int = _env_int("STRETCH_CACHE_SIZE", 2)

#: Rows of callback telemetry the feature bus keeps (SPEC §1). At a 512-frame
#: block, 512 rows is about six seconds of history -- more than any consumer
#: looks back, and preallocated once at construction.
FEATURE_BUS_CAPACITY: int = _env_int("FEATURE_BUS_CAPACITY", 512)

#: Bars the master beat clock takes to glide from the tempo a transition ended
#: on to the incoming track's own BPM. The glide is scheduled as one pitch step
#: per bar line, never a per-sample tempo change in the callback.
#:
#: Without it the clock is pinned to whatever the night opened at: the incoming
#: deck is matched to master before the hand-over, so the hand-over adopts
#: `native * (master/native)` -- master again -- and every later track stays
#: stretched back to the opener's tempo for the rest of the set.
MASTER_GLIDE_BARS: int = _env_int("MASTER_GLIDE_BARS", 16)

#: Hold the master clock wherever it is instead of gliding to each incoming
#: track's tempo. Off by default: it is the fixed-tempo set some operators
#: want, and it is the behaviour the glide exists to end.
MASTER_TEMPO_LOCKED: bool = _env_bool("MASTER_TEMPO_LOCKED", False)

#: The closed loop (SPEC §5): measure the master output and correct energy
#: drops and spikes the playing track does not explain, through the Short
#: band. See djai.room.
CLOSED_LOOP_ENABLED: bool = _env_bool("CLOSED_LOOP_ENABLED", True)

#: How long the operator's word on the floor (`floor full|thinning|empty`, or
#: the booth's Floor buttons) steers the picks before it expires, in minutes.
#: A floor changes; an old reading is worse than none. See djai.crowd.
CROWD_FRESH_MINUTES: float = _env_float("CROWD_FRESH_MINUTES", 10.0)

#: The longest generated blend in each tempo zone, as "below_bpm:max_bars"
#: pairs, slowest first. Hip-hop, R&B and reggaeton are mixed short (a quick
#: blend on a hook, or a cut on the one); long blends belong to house and EDM.
#: The set's playing tempo picks the zone; above the last one nothing is
#: capped. Only generated shapes are capped: a style the operator names, or a
#: design, keeps its own length. Empty turns zones off.
TRANSITION_ZONE_BARS: str = _env_str("TRANSITION_ZONE_BARS", "100:8,118:16")

#: An optional room microphone, off by default. It only ever adds a second,
#: noisier reading of the room beside the master proxies; the closed loop never
#: acts on it. No input device is opened by this program yet.
ROOM_MIC_ENABLED: bool = _env_bool("ROOM_MIC_ENABLED", False)

#: Key lock: a deck plays at its original pitch whatever its tempo, using the
#: stretched copy. Per deck, and ON when a deck starts; turning it off on one
#: deck reverts that deck to resampling. Override the starting state with
#: KEY_LOCK_DEFAULT.
KEY_LOCK_DEFAULT: bool = _env_bool("KEY_LOCK_DEFAULT", True)

#: Resonance of each deck's filter knob when an operator turns it, 0.0-1.0. A
#: designed transition carries its own `filter_resonance`.
FILTER_KNOB_RESONANCE: float = _env_float("FILTER_KNOB_RESONANCE", 0.3)


# --- Phase 5: club hardening -------------------------------------------------

#: Blocks of slack in the cue ring, when cue runs on its own device. The two
#: streams have independent clocks, so the ring absorbs their drift; 8 blocks is
#: ~371 ms at 2048 frames, far more than two sound cards diverge over a set,
#: and pre-listen latency is set by how full the ring runs, not by its size.
CUE_RING_BLOCKS: int = _env_int("CUE_RING_BLOCKS", 8)

#: Record the master output. OFF by default; opt in with `play --record`.
#: Measured: nine sessions had taken 1.35 GB as 16-bit WAV (~635 MB/hour).
#: Recordings are now FLAC -- lossless and smaller. A killed process leaves a
#: FLAC recoverable up to its last fraction of a second (see SessionRecorder).
RECORD_ENABLED: bool = _env_bool("RECORD_ENABLED", False)

#: Where session recordings land. One file per run, named for its start time.
RECORD_DIR: str = _env_str("RECORD_DIR", "recordings")

#: How many FLAC session recordings to keep. Starting a new one deletes the
#: oldest beyond this. Only ``set_*.flac`` files count, so WAV recordings made
#: before recordings were FLAC are never removed automatically: `python -m djai
#: clean` lists them and deletes them only when the operator confirms.
RECORD_RETENTION: int = _env_int("RECORD_RETENTION", 5)

#: Seconds of audio the recording ring holds. The writer thread only has to keep
#: up on average; this is how long it may stall (a disk hiccup, a virus scanner)
#: before frames are dropped from the FILE. Audio itself is never affected --
#: the callback overwrites the ring and moves on.
RECORD_RING_SECONDS: float = _env_float("RECORD_RING_SECONDS", 8.0)

#: Arm the fallback player. It exists for one job: never let the room hear
#: silence because a Python-side thread died.
FALLBACK_ENABLED: bool = _env_bool("FALLBACK_ENABLED", True)

#: How long the callback may go without completing a block before the watchdog
#: calls the engine dead. Must clear a normal block period with room for an OS
#: scheduling hiccup: 46 ms per block at 2048, so 400 ms is ~9 blocks.
FALLBACK_STALL_MS: float = _env_float("FALLBACK_STALL_MS", 400.0)

#: Underruns inside one watchdog tick that count as "missing deadlines
#: repeatedly". A single underrun is system noise; a burst is a dying stream.
FALLBACK_UNDERRUN_BURST: int = _env_int("FALLBACK_UNDERRUN_BURST", 8)

#: Watchdog polls per second. The acceptance bar is audible fallback within
#: 500 ms, and the stall threshold already spends 400 ms of that, so the poll
#: interval has to be small next to what is left.
FALLBACK_WATCHDOG_HZ: float = _env_float("FALLBACK_WATCHDOG_HZ", 20.0)

#: Grid confidence below which preflight refuses a cached track. A weak grid
#: means the beat positions are guesses, and every transition is placed on them.
#: RECALIBRATED for analysis schema v5, where grid_confidence changed meaning.
#: It used to measure how uniform the detected beat intervals were, which a
#: grid laid down at a made-up tempo scores near 1.0 on. It now measures how
#: much of the track's onset energy actually lands on the grid, which real
#: music -- full of syncopation and off-beat hats -- scores far lower on by
#: construction. Measured across 96 tracks: v4 ran 0.53-1.00 with a median of
#: 0.82; v5 runs 0.17-0.64 with a median of 0.36.
#:
#: This one is a floor for "the analysis is broken", not a quality bar, because
#: preflight fails the whole run if any track is below it.
PREFLIGHT_MIN_GRID_CONFIDENCE: float = _env_float(
    "PREFLIGHT_MIN_GRID_CONFIDENCE", 0.15
)

#: Free disk preflight insists on, in MB. A session log is tiny; a recording is
#: ~635 MB/hour, so this is roughly a four-hour night with room to spare.
PREFLIGHT_MIN_DISK_MB: int = _env_int("PREFLIGHT_MIN_DISK_MB", 3000)

#: Free memory, in MB, below which preflight and `djai play` warn. Never a
#: failure. The set of 2026-12-20 froze repeatedly after starting with about
#: 7,200 MB free on a 16 GB machine; that memory was the cause is suspected, not
#: proven. A calibration knob: the `process_frozen` log lines will place it.
PREFLIGHT_MIN_FREE_MEMORY_MB: int = _env_int("PREFLIGHT_MIN_FREE_MEMORY_MB", 8000)

#: How many cached tracks preflight fully decodes. Decoding a whole crate takes
#: minutes; 0 means every track, which is the thorough pre-gig run.
PREFLIGHT_MAX_DECODE_CHECKS: int = _env_int("PREFLIGHT_MAX_DECODE_CHECKS", 0)

#: Lossy files below this bitrate, in kbps, are named by preflight. A warning,
#: never a failure: 128 kbps MP3 smears cymbals and hats on a club system, and
#: stem separation and key-lock stretching make codec damage louder, but a set
#: can still be played from it. Lossless files (WAV, FLAC, AIFF) are never named.
PREFLIGHT_MIN_BITRATE_KBPS: int = _env_int("PREFLIGHT_MIN_BITRATE_KBPS", 256)

# --- the transition preview loop ----------------------------------------------
#
# Render the planned transition in the pre-roll window, measure the result, and
# revise the parameters before it runs -- a DJ cueing in headphones. Every
# setting here is a safety valve: the transition fires on time whatever the
# preview does or fails to do.

#: `filter_sweep` holds the incoming deck's bass out until the outgoing
#: deck's high-pass has cleared the bass range, then swaps the bass on that
#: bar line. Off: the incoming deck enters full-range on the first bar, as
#: before 2026-10-24.
TRANSITION_FILTER_SWEEP_BASS_HOLD: bool = _env_bool("TRANSITION_FILTER_SWEEP_BASS_HOLD", True)

#: `double_drop` plays both drops at 0.69 each (about 3.2 dB down), the most
#: the limiter leaves alone. Off: 0.62 (about 4.2 dB down), as before
#: 2026-10-24.
TRANSITION_DOUBLE_DROP_LOUDER: bool = _env_bool("TRANSITION_DOUBLE_DROP_LOUDER", True)

#: `echo_out` throws deck A's last bar into a one-beat echo with a longer
#: feedback and lets the repeats ring out over the incoming track, about four
#: bars of echo. Off: the dotted-eighth echo that fades with the window, as
#: before 2026-10-24.
TRANSITION_ECHO_OUT_TAIL: bool = _env_bool("TRANSITION_ECHO_OUT_TAIL", True)

#: `backspin` is a fast spin-back over the last 1.5 beats (0.7 s at 128 BPM),
#: yanked into reverse within its first third. Off: the linear ramp to -1.4x
#: across a whole bar, as before 2026-10-24.
TRANSITION_BACKSPIN_FAST: bool = _env_bool("TRANSITION_BACKSPIN_FAST", True)

#: The noise riser is gated to the beat: a pulse per beat, then per eighth,
#: then per sixteenth as it builds into the hand-over. Off: a continuous
#: noise swell, as before 2026-10-24.
TRANSITION_RISER_GATED: bool = _env_bool("TRANSITION_RISER_GATED", True)

#: `drop_swap`, `beat_repeat_in` and `loop_roll_out` keep the incoming deck
#: silent, then low-passed, until the outgoing deck's gesture has run its
#: course. Off: the incoming deck rises across the whole window, as before
#: 2026-10-24.
TRANSITION_HOLD_INCOMING: bool = _env_bool("TRANSITION_HOLD_INCOMING", True)

#: The default `bass_swap` hands the low end over on the phrase line nearest
#: the blend's midpoint (bar 16 of the default 24). Off: exactly at the
#: midpoint (bar 12), as before 2026-10-24.
TRANSITION_BASS_SWAP_ON_PHRASE: bool = _env_bool("TRANSITION_BASS_SWAP_ON_PHRASE", True)

#: The energy floor under a blend counts a deck only where its music carries
#: bass (analysis.bass_present), in both its live callers. Off: faders and EQ
#: alone, as before 2026-10-24.
TRANSITION_FLOOR_READS_BASS: bool = _env_bool("TRANSITION_FLOOR_READS_BASS", True)

#: Where only deck A's music has bass and its fader has already faded under
#: the floor, the floor repair keeps deck A up longer (the slow_in curve) when
#: that leaves fewer bars with no bass. Off: deck B's levers only, as before
#: 2026-10-31.
TRANSITION_FLOOR_HOLDS_A: bool = _env_bool("TRANSITION_FLOOR_HOLDS_A", True)

#: A blend's high-pass on deck A (hp_out) starts when the bass swap has
#: finished ramping, not when it starts. Off: from the swap's first bar, as
#: before 2026-10-31.
TRANSITION_HP_AFTER_SWAP: bool = _env_bool("TRANSITION_HP_AFTER_SWAP", True)

#: A bar "carries bass" (analysis.bass_present) only within this many dB of
#: the track's loud bass (its 90th-percentile bar), as well as over its
#: median. 0: the median test alone, as before 2026-10-31.
BASS_PRESENT_UNDER_LOUD_DB: float = _env_float("BASS_PRESENT_UNDER_LOUD_DB", 18.0)

#: A drop-aligned entry passes over a "drop" the track is quieter after (its
#: next four bars under its median beat) while another drop qualifies. Off:
#: the biggest rise wins whatever follows it, as before 2026-11-02.
DROP_NEEDS_LEVEL: bool = _env_bool("DROP_NEEDS_LEVEL", True)

#: When deck A's voice holds to a real drop late in a blend and deck B's
#: intro is too short for that wait, the blend starts up to 8 bars later so
#: deck B's singer is not let in mid-line (ear check #11). Off by default
#: since round 2: the operator still heard #11 start halfway through a line.
TRANSITION_VOICE_WAITS_FOR_DROP: bool = _env_bool("TRANSITION_VOICE_WAITS_FOR_DROP", False)

#: Stem separation crossfades this fraction of each 10 s segment with the
#: next. 0.25 since round 2 (the to-do 6.1 A/B: #3 "crisper, better", the
#: rest unchanged; the crate was re-separated with it on 2026-10-26); 0 is
#: the 0.1 s crossfade of the stems before that.
STEMS_OVERLAP: float = _env_float("STEMS_OVERLAP", 0.25)
#: Average this many separation passes, each over the input shifted by a
#: random offset up to 0.5 s; 0 is one pass. 2 since round 2, with the above.
STEMS_SHIFTS: int = _env_int("STEMS_SHIFTS", 2)
#: Experiment (to-do 6.1), off by default. Bring back the progressive bass and
#: drum strip-down on the outgoing deck (full -> no_bass -> vocals_and_other),
#: retired in Phase 7a for sounding watery, to judge it on better stems.
STEMS_STRIP_DOWN: bool = _env_bool("STEMS_STRIP_DOWN", False)

#: Experiment (to-do 6.2), off by default. In blends of 16 bars or more the
#: outgoing deck's mid band dips gently (about -3 dB at the middle).
TRANSITION_MID_DIP: bool = _env_bool("TRANSITION_MID_DIP", False)

#: Experiment (to-do 6.3), off by default. The selector's similarity term
#: compares a candidate with the last four tracks, not only the one playing.
SELECTOR_TEXTURE_MEMORY: bool = _env_bool("SELECTOR_TEXTURE_MEMORY", False)

#: A deck B that would enter on one of its own drops enters 8 or 16 bars
#: earlier instead, so the drop lands at the hand-over or on a phrase line
#: inside the blend, not under deck A (round 2). Off: as before.
TRANSITION_DROP_AT_HANDOVER: bool = _env_bool("TRANSITION_DROP_AT_HANDOVER", True)
#: `double_drop` runs 16 bars at 0.8 each, deck A playing its whole drop and
#: leaving over the last bar (round 2). Off: 12 bars, deck A fading over the
#: last quarter, at the TRANSITION_DOUBLE_DROP_LOUDER level.
TRANSITION_DOUBLE_DROP_WHOLE: bool = _env_bool("TRANSITION_DOUBLE_DROP_WHOLE", True)

#: `echo_out` runs 4 bars and its repeats come back at full level (round 2).
#: Off: the 2-bar window and the shared 0.8 return.
TRANSITION_ECHO_OUT_LONG: bool = _env_bool("TRANSITION_ECHO_OUT_LONG", True)

#: `loop_roll_out` rolls 1 bar, 1/2, 1/4, 1/8, so each loop is heard repeating
#: at once (round 2). Off: 4, 2, 1, 1/2 bars.
TRANSITION_LOOP_ROLL_SHORT: bool = _env_bool("TRANSITION_LOOP_ROLL_SHORT", True)

#: `loop_roll_out` and `backspin` are heard on their own, deck B silent, and
#: then cut straight into deck B's strongest drop (round 3). Off: deck B
#: rises under the gesture, as in round 2.
TRANSITION_CUT_INTO_DROP: bool = _env_bool("TRANSITION_CUT_INTO_DROP", True)

#: A bass swap three bars short of the next 4-bar line stays where it is
#: (round 3, #8's quiet space). Off: always the 4-bar line.
TRANSITION_SWAP_NEAR_LINE: bool = _env_bool("TRANSITION_SWAP_NEAR_LINE", True)

#: A short exit gesture whose cut-out lands inside one of deck A's sung words
#: slides up to 3 bars later, to the first bar where it falls between words
#: (round 3, #9: "3 bars later fits best"). Off: as placed.
TRANSITION_EXIT_ON_PAUSE: bool = _env_bool("TRANSITION_EXIT_ON_PAUSE", True)

#: Deck B's voice, let back in mid-line, comes back at the start of that sung
#: line instead, after the singer's breath (round 4, #11). Off: between two words.
TRANSITION_VOICE_AT_LINE_START: bool = _env_bool("TRANSITION_VOICE_AT_LINE_START", True)

#: D40: deck B's voice comes in where deck A's ends. Waiting for deck B's
#: next line after a fixed bar left 3-7 s with no one singing ("the vocals
#: seem to be missing in between", 2026-11-02). Over HANDOFF_MAX_GAP_S, deck
#: B comes in at its own line start nearest deck A's exit -- from
#: HANDOFF_BACK_BARS before it -- and deck A's voice ends in its last pause
#: before that. Off: as before.
HANDOFF_CLOSE_GAP: bool = _env_bool("HANDOFF_CLOSE_GAP", True)
HANDOFF_MAX_GAP_S: float = _env_float("HANDOFF_MAX_GAP_S", 1.0)
HANDOFF_BACK_BARS: float = _env_float("HANDOFF_BACK_BARS", 2.0)

#: D40: deck A keeps its voice while deck B barely sings. Under this share
#: of deck B's time sung, between the planned hand-over and deck A's fader
#: falling under Session.VOICE_BACK_UNDER, the hand-over moves there: More
#: Than Friends lost its singer for 26 s under The Groovy Cat's few vocal
#: chops. 0: off.
HANDOFF_SPARSE_FRACTION: float = _env_float("HANDOFF_SPARSE_FRACTION", 0.25)

#: The two decks' phrases line up unless a placement rule broke them on
#: purpose (round 4). Off: as each rule placed it.
TRANSITION_PHRASE_MATCH: bool = _env_bool("TRANSITION_PHRASE_MATCH", True)

#: Deck B arrives early and unfiltered where deck A's music loses its bass
#: for 4 bars or more by the blend's middle (round 7, #11). Off: as designed.
TRANSITION_B_CARRIES_A_BREAK: bool = _env_bool("TRANSITION_B_CARRIES_A_BREAK", True)

#: A blend that would run into deck A losing its bass for 4 bars or more hands
#: over on the 4-bar line where that starts, overlapping 4 bars, as a drop swap
#: into deck B's drop where it can (rounds 8-9, #11). Off: as placed.
TRANSITION_END_BEFORE_BREAK: bool = _env_bool("TRANSITION_END_BEFORE_BREAK", True)

#: At a hand-over deck B is lifted, up to 3 dB, to meet deck A's level, then eases
#: back to its own over 16 bars (round 11, #11). Off: whole-track loudness only.
TRANSITION_HAND_OVER_TRIM: bool = _env_bool("TRANSITION_HAND_OVER_TRIM", True)

#: A quick drop hand-over into a track at least 0.1 calmer (intensity) is a
#: cool-down instead: deck A echoed out over deck B's own entry, untrimmed (round 12). Off: drop swap.
TRANSITION_COOL_DOWN: bool = _env_bool("TRANSITION_COOL_DOWN", True)

#: Deck B whose entry brings no voice and no drop enters so its hook is the
#: hand-over, skipping up to 32 bars of intro (Phase 7c). Off: entry as placed.
TRANSITION_HOOK_ENTRY: bool = _env_bool("TRANSITION_HOOK_ENTRY", True)

#: Milliseconds added to every time rekordbox gives for an MP3 (grid and cues)
#: on import and scoring. rekordbox and djai's decoder disagree about an
#: MP3's start by the encoder delay: on 87 crate tracks (rekordbox 7.2.19,
#: 2026-10-26) rekordbox's downbeats sat a median 30.8 ms after djai's, and in
#: djai's own audio the kicks land on djai's grid (+6 ms onset lag), not on
#: rekordbox's. A calibration knob: measure again with `djai score` after a
#: rekordbox or decoder update.
REKORDBOX_MP3_OFFSET_MS: float = _env_float("REKORDBOX_MP3_OFFSET_MS", -31.0)

#: Offline renders (`djai render`) place `drop_swap` and `double_drop` so both
#: tracks' drops coincide, as the live session does. Off places them on a
#: phrase like every other style (the behaviour before 2026-10-24).
RENDER_ALIGN_DROPS: bool = _env_bool("RENDER_ALIGN_DROPS", True)

#: Whether to preview at all. Off makes every other setting here inert.
PREVIEW_ENABLED: bool = _env_bool("PREVIEW_ENABLED", True)

#: Total wall-clock budget for one preview, in milliseconds, covering every
#: render, measurement and revision. Exceeded means: stop, commit whatever
#: parameters are current, and log a budget-exceeded event.
#:
#: 4000 ms buys one measured round on this machine. A render costs roughly
#: 1.0-1.6 s per pass at the live blocksize (measured: 24 bars of audio, both
#: decks, 28x realtime at blocksize 2048) and a round is two passes -- the mix,
#: and deck B alone so the two can be told apart.
#:
#: 8000 ms buys the second round, which is what *verifies* a revision helped:
#: a critic round measures 3.9-5.0 s, so at 4000 most previews ended in
#: "budget" and kept the armed parameters, because an unverified search result
#: is never committed. Measured over a 20-minute soak at 8000: 3 revised, 3
#: reverted, none out of budget, and the committed round's loudness dip fell
#: from a median 4.80 dB to 2.86 dB. The preview runs on a worker thread off
#: the pre-roll hook, so the cost is CPU during the lead, not audio-path time:
#: two 25-minute soaks at this budget held 0 underruns and 0 dead air with a
#: worst callback of 24-26 ms.
PREVIEW_BUDGET_MS: float = _env_float("PREVIEW_BUDGET_MS", 8000.0)

#: What a preview round costs per second of audio in its window, in ms, before
#: one has been measured: render plus measurement. The loop will not start a
#: first render that this says cannot finish inside the budget. Measured on
#: this machine at blocksize 2048: 0.8-1.2 s render and 0.55-0.85 s measurement
#: for a 16-bar window plus 8 bars of context (~45 s), i.e. ~30-45 ms per second.
PREVIEW_MS_PER_AUDIO_S: float = _env_float("PREVIEW_MS_PER_AUDIO_S", 40.0)

#: How far ahead of a transition's hand-off the preview is started, in seconds.
#: The autopilot usually arms well before this, so in practice the preview
#: starts as soon as the transition is armed; the horizon only matters for a
#: transition armed with less lead than this.
PREVIEW_PRE_ROLL_S: float = _env_float("PREVIEW_PRE_ROLL_S", 30.0)

#: The preview's parameters are only swapped in while the hand-off is at least
#: this far away. Closer than that, the armed transition stands untouched: a
#: late change is a race with the scheduler, and losing it is worse than not
#: making the change.
PREVIEW_COMMIT_MARGIN_S: float = _env_float("PREVIEW_COMMIT_MARGIN_S", 1.0)

#: Hard cap on revision rounds, per the brief. Not overridable upward: two is
#: the limit the design allows, and a third round would be a change of design
#: rather than a change of setting.
PREVIEW_MAX_ROUNDS: int = min(2, _env_int("PREVIEW_MAX_ROUNDS", 2))

#: Bars rendered either side of the transition window, so the preview can see
#: what the blend left behind as well as what it did.
PREVIEW_CONTEXT_BARS: float = _env_float("PREVIEW_CONTEXT_BARS", 4.0)

#: Whether the optional single LLM revision pass runs. The rule-based pass is
#: always authoritative and runs first; this only ever proposes. Off: in 215
#: asks it never answered in time, and given the time it did not help (D49).
PREVIEW_LLM_REVISION: bool = _env_bool("PREVIEW_LLM_REVISION", False)

#: How long the LLM revision pass may take. It is given whatever is left of the
#: budget, capped here, and a timeout simply means the rules' answer stands.
PREVIEW_LLM_TIMEOUT_S: float = _env_float("PREVIEW_LLM_TIMEOUT_S", 2.0)

# --- revision thresholds ------------------------------------------------------
# What counts as wrong. Each is the trigger for one deterministic correction in
# revise.py; see the table there.

#: Short-term loudness may sag this far below the two sources' average before
#: the crossfade curve is judged wrong. 3 dB is the point a dip stops reading as
#: dynamics and starts reading as a mistake.
PREVIEW_MAX_LOUDNESS_DIP_DB: float = _env_float("PREVIEW_MAX_LOUDNESS_DIP_DB", 3.0)

#: Bars in which both decks carry significant sub-200 Hz energy. Above this the
#: bass swap is not doing its job.
PREVIEW_MAX_LOW_OVERLAP_BARS: float = _env_float("PREVIEW_MAX_LOW_OVERLAP_BARS", 2.0)

#: Correlation of the two decks' 200 Hz - 2 kHz spectra during the overlap,
#: above which the midrange is muddy.
PREVIEW_MAX_SPECTRAL_CLASH: float = _env_float("PREVIEW_MAX_SPECTRAL_CLASH", 0.6)

#: Master peak ceiling for the rendered window, in dBFS.
PREVIEW_MAX_PEAK_DBFS: float = _env_float("PREVIEW_MAX_PEAK_DBFS", -1.0)

#: Cross-correlation of the two decks' beat positions, below which the grids do
#: not agree. That is a grid fault, not a transition fault, so it forces a cut
#: rather than a revision.
PREVIEW_MIN_PHASE_COHERENCE: float = _env_float("PREVIEW_MIN_PHASE_COHERENCE", 0.5)

#: A deck's band energy counts as "present" above this fraction of its own peak
#: in the window. Relative, so a quiet breakdown is not read as silence.
PREVIEW_BAND_PRESENT_FRAC: float = _env_float("PREVIEW_BAND_PRESENT_FRAC", 0.18)



# --- eval harness (`djai eval`) -----------------------------------------------
# Measurement only: none of these change what a set does.

#: The low band the eval's continuity check measures, in Hz.
EVAL_LOW_BAND_HZ: float = _env_float("EVAL_LOW_BAND_HZ", 120.0)

#: A rolling low-band level this far under the mean of the two tracks' own
#: low band counts as a dip, in dB.
EVAL_LOW_DIP_DB: float = _env_float("EVAL_LOW_DIP_DB", 10.0)

#: Only a dip lasting at least this long is flagged, in seconds. Half a second
#: windows: 1 s bins hid 2 s holes (listening rounds 8-9).
EVAL_LOW_DIP_MIN_S: float = _env_float("EVAL_LOW_DIP_MIN_S", 1.0)

#: Rolling window of the low-band measurement, in seconds.
EVAL_WINDOW_S: float = _env_float("EVAL_WINDOW_S", 0.5)

#: A deck's voice path (fader x trim x mid EQ, vocals in the playing mix) at or
#: above this linear gain is audible.
EVAL_VOCAL_AUDIBLE_GAIN: float = _env_float("EVAL_VOCAL_AUDIBLE_GAIN", 0.3)

#: A voice path that falls 12 dB or more inside this window is a cut, not a
#: fade, in seconds.
EVAL_CUT_WINDOW_S: float = _env_float("EVAL_CUT_WINDOW_S", 0.25)

#: A voice still sounding this long after (deck A) or before (deck B) a cut is
#: inside a word or line, in seconds.
EVAL_WORD_HOLD_S: float = _env_float("EVAL_WORD_HOLD_S", 0.15)

#: The phrase grid alignment is judged against, in bars.
EVAL_PHRASE_BARS: int = _env_int("EVAL_PHRASE_BARS", 8)

#: Vocal overlap allowed on a vocal pair, in milliseconds (brief, Phase 1.2).
EVAL_VOCAL_OVERLAP_MS: float = _env_float("EVAL_VOCAL_OVERLAP_MS", 200.0)

#: An annotated drop, breakdown, phrase line or sung-line start is hit when a
#: detector puts one within this many beats (`djai annotations compare`).
ANNOTATION_TOLERANCE_BEATS: float = _env_float("ANNOTATION_TOLERANCE_BEATS", 1.0)

# --- structure detection (djai-perform Phase 2) --------------------------------

#: djai.structure scores every drop marker and bass return (rise, level after,
#: bass return, phrase grid) and adds the confident ones the loudness markers
#: missed. 0: the loudness markers alone.
STRUCTURE_DROPS: bool = _env_bool("STRUCTURE_DROPS", True)

#: Phrase lines follow the 8-bar grid offset the track's change points agree
#: on. 0: the grid counted from the first downbeat.
STRUCTURE_PHRASES: bool = _env_bool("STRUCTURE_PHRASES", True)

#: The bass stem coming back by this much (4 bars over the 4 before) is a
#: drop candidate and a change point, in dB.
STRUCTURE_BASS_RETURN_DB: float = _env_float("STRUCTURE_BASS_RETURN_DB", 8.0)

#: A drop counts at this confidence or more, 0..1.
DROP_MIN_CONFIDENCE: float = _env_float("DROP_MIN_CONFIDENCE", 0.5)

#: A drop the loudness rule missed is added -- and a marker it refused is
#: kept -- at this confidence or more, 0..1.
DROP_ADD_CONFIDENCE: float = _env_float("DROP_ADD_CONFIDENCE", 0.75)

#: A generated showy move needs deck B's strongest drop at this confidence or
#: more to land on (djai-perform 4.2); under it the transition blends.
SHOWY_MIN_CONFIDENCE: float = _env_float("SHOWY_MIN_CONFIDENCE", 0.7)

# --- narrative (djai-perform Phase 5) -------------------------------------------

#: Score picks against the set's segment and let it nudge aggression.
NARRATIVE_ENABLED: bool = _env_bool("NARRATIVE_ENABLED", True)

#: The set's segments and their lengths in minutes, in order.
NARRATIVE_SEGMENTS: str = _env_str("NARRATIVE_SEGMENTS", "warmup:15,rise:15,peak:20,cooldown:10")

#: How far the segment and the operator may move a persona's aggression.
AGGRESSION_SPAN: float = _env_float("AGGRESSION_SPAN", 0.25)

#: Key shifts of +-2 semitones for tracks whose vocals passed the round-trip
#: check (eval/keyshift_check.py writes cache/keyshift/two_ok.json).
KEY_SHIFT_TIER2: bool = _env_bool("KEY_SHIFT_TIER2", True)

#: Off: no automatic +-1 semitone key shift on the incoming deck (an
#: operator's `key` request still applies). A/B switch for the "watery"
#: hunt (2026-11-02).
KEY_SHIFT_ENABLED: bool = _env_bool("KEY_SHIFT_ENABLED", True)

#: Off: no stem moves; transitions run on EQ alone, as before stems existed.
STEMS_ENABLED: bool = _env_bool("STEMS_ENABLED", True)

#: D40: a deck "without vocals" plays the instrumental a MelBand-RoFormer
#: instrumental model wrote (cache/stems/<id>/instrumental.flac, from
#: `python -m djai.inst_sep`), where there is one. Off: original minus the
#: vocals stem, as before -- "watery" to the operator with either separator.
STEMS_OWN_INSTRUMENTAL: bool = _env_bool("STEMS_OWN_INSTRUMENTAL", True)

#: +-2 passes when its round trip's log-spectral distance is at most this
#: much over the track's own +-1, dB.
KEYSHIFT_LSD_MARGIN_DB: float = _env_float("KEYSHIFT_LSD_MARGIN_DB", 1.0)

#: At aggression 1.0 a showy move needs this much less landing confidence
#: than SHOWY_MIN_CONFIDENCE (the slack grows from aggression 0.5).
SHOWY_AGGRESSION_SLACK: float = _env_float("SHOWY_AGGRESSION_SLACK", 0.2)

# --- long-term transition memory (djai-perform Phase 6) --------------------------

#: Where the memory lives when no session cache says otherwise. In a
#: subfolder: cache/*.json are track sidecars to the crate loader.
TRANSITION_MEMORY_PATH: str = _env_str("TRANSITION_MEMORY_PATH", "cache/memory/transition_memory.json")

#: One verdict moves a weight by at most this (w <- (1-decay) w + step s).
MEMORY_STEP: float = _env_float("MEMORY_STEP", 0.05)

#: Each verdict on a key first shrinks its weight by this share: old
#: verdicts fade as new ones arrive.
MEMORY_DECAY: float = _env_float("MEMORY_DECAY", 0.01)

#: Weights stay within +-this.
MEMORY_BOUND: float = _env_float("MEMORY_BOUND", 1.0)

#: A type's weight at the bound is worth this many doublings of its family
#: weight in generation.
MEMORY_TYPE_SCALE: float = _env_float("MEMORY_TYPE_SCALE", 1.0)
#: The vocal-clash check used to let two singers overlap while deck B's low
#: band was still cut ("the incoming vocal is not yet carrying the mix").
#: Off (djai-perform P1.2): a voice is a voice whatever the low EQ does, so
#: an overlap goes to the stem hand-over instead. 1 restores the exception.
VOCAL_CLASH_LOW_CUT_EXCEPTION: bool = _env_bool("VOCAL_CLASH_LOW_CUT_EXCEPTION", False)

#: Bars of riser that build into a generated spin, brake or echo out before
#: its gesture (the window grows by as much). 0: the bare 4-bar move.
SHOWY_SETUP_BARS: int = _env_int("SHOWY_SETUP_BARS", 4)
