"""The terminal REPL and the session that runs behind it.

THREADING CONTEXT: this module owns the **main thread** (argument parsing, the
input loop) and starts the three background threads that make up the control
layer:

* the **scheduler thread** (:mod:`djai.scheduler`) releases queued commands
* the **monitor thread** (:mod:`djai.supervisor`) watches drift and logs
* the **autopilot thread** (below) decodes the next track and arms transitions

Typed text goes to :mod:`djai.intent`, which blocks for 1-3 s on the LLM. That
is why it runs on the REPL thread and not on any of the above: a slow model must
never delay a queued command or a drift correction, and it can never delay
audio, which runs on a thread none of this code touches.

The literal words ``cut``, ``killbass`` and ``stop`` never reach the LLM. They
are matched before anything else and dispatched straight to the engine queue.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import re
import queue
import json
import sys
import threading
from collections import Counter

import numpy as np
import time
from pathlib import Path
from typing import Any

from djai import analysis as an
from djai import actions as actions_mod
from djai import config, glue, phrase, transition, understanding
from djai import preview as preview_mod
from djai import stems as stems_mod
from djai import revise as revise_mod
from djai.analysis import (
    DEFAULT_CACHE_DIR,
    TrackAnalysis,
    analyze_folder,
    load_crate,
)
from djai.commands import (
    IMMEDIATE,
    BeatJump,
    CancelToken,
    CancelTransition,
    Cut,
    ExitLoop,
    KillBass,
    LoadTrack,
    SetEQ,
    SetFilter,
    SetLoop,
    SetMasterGain,
    SetMasterLevel,
    SetPitch,
    SetStems,
    StartTransition,
    Stop,
    SetTrim,
    SwapStems,
    SyncDeck,
)
from djai.deck import SAMPLE_RATE, LoadedTrack, TransportState, load_track
from djai.engine import (
    DEFAULT_BLOCKSIZE,
    Engine,
    SessionRecorder,
    list_output_devices,
)
from djai.fallback import FallbackPlayer, Watchdog
from djai.preflight import check_memory, run_preflight
from djai.intent import Intent, IntentEngine
from djai.scheduler import Scheduler
from djai.selector import nearest_tempo as select_nearest_tempo
from djai import narrative
from djai.selector import plan_journey, rank_candidates, select_next
from djai.selector import RIDE_MARGIN_BARS
from djai import selector as selector_mod
from djai import planner, room, songs
from djai import crowd as crowd_mod
from djai import energy as energy_mod
from djai import gig as gig_mod
from djai import sections as sections_mod
from djai.setstate import SetState
from djai.selector import tempo_path as selector_tempo_path
from djai.supervisor import DEFAULT_LOG_DIR, SessionLog, Supervisor

#: Safety margin on top of the computed autopilot lead, for decode time.
AUTOPILOT_MARGIN_SECONDS: float = 15.0

#: The lead has to cover *two* transitions' worth of time, not one: the
#: autopilot arms at the next 32-bar boundary, which can itself be a full
#: phrase away, and only then does the 32-bar transition start. A fixed 90 s
#: lead lets a 63 s transition begin with 27 s of the outgoing track left,
#: which runs the outgoing deck off its end mid-swap.
AUTOPILOT_LEAD_PHRASES: float = 2.0

#: Autopilot poll interval.
AUTOPILOT_TICK: float = 0.5

#: One unresolved "no next track is cued" condition is reported again at most
#: this often. The tick runs twice a second, and a warning that floods the log
#: is one nobody reads mid-set.
NO_CUE_REPEAT_S: float = 30.0

#: How long `go` waits for a track it has just cued to land on the deck
#: before arming. The engine loads on its next block, ~50-70 ms.
GO_LOAD_WAIT_S: float = 0.5

#: A transition armed with nothing queued and nothing running must stay that
#: way this long before it is reported. Shorter would catch the few blocks
#: between the scheduler releasing the swap and the engine starting it.
STUCK_ARM_S: float = 2.0

log = logging.getLogger(__name__)

#: A tap more than this many seconds after the previous one starts a new tap
#: tempo, rather than dragging a stale sequence into the average.
TAP_RESET_S: float = 2.5

PANIC_WORDS = {"cut", "killbass", "kill bass", "stop", "quit", "exit"}

#: A model-designed shape's most audible move first: what a DJ would call it.
_MOVES = (
    ("double_drop_bars", "Double drop"), ("backspin_bars", "Backspin"),
    ("brake_beats", "Brake"), ("beat_repeat_division", "Beat repeat"),
    ("loop_out_bars", "Loop roll out"), ("riser_bars", "Noise riser"),
    ("reverb_bars", "Reverb out"), ("echo_bars", "Echo out"),
)


def technique_name(params) -> str:
    """An armed blend's technique: its preset or family name, or for a shape
    the model designed (named "llm"), the move it makes. The autopilot's
    notice and the web UI's timeline both name it with this."""
    name = params.name[4:] if params.name.startswith("gen_") else params.name
    if name != "llm":
        return name
    for field, label in _MOVES:
        if getattr(params, field, 0):
            return label
    return "Filter sweep" if params.filter_sweep != "none" else "EQ swap"

BANNER = """\
djai - type plain English to steer the mix.
  cut / killbass / stop   panic commands, immediate, never sent to the LLM
  state                   print the current state without calling the LLM
  help                    this message

Manual override - matched before the model, so these work when it is down:
  freeze / resume         take over from the autopilot / hand it back
  go                      blend into the cued track at the next phrase
  mode assisted|autonomous  co-pilot: I propose, you say `go` (or I blend
                          at the last call); autonomous: I blend on my own
  mc on|off               dip the music 12 dB for the mic, hold the blend
  explain                 why: the last decisions, read back from the log
  force <track>           pin the next track, overriding the selector
  hotcue <n>              jump to a stored marker (set / clear also work)
  style <name|auto>       pick the transition style for the next blend
  phase <name|auto>       set arc: warmup, build, peak or cooldown
                          (`phase build for 20` lasts 20 minutes, then reverts)
  harmonic <mode>         key rules: strict (keep it in key), boost (one key
                          lift), free (ignore key), auto
  key <+-n>|reset         key shift for the next incoming track, +-2 semitones
  volume <dB>|up|down     master level; 0 dB (full) is the ceiling
  loop [a|b] in|out|exit|halve|double|<beats>    loops (slip: exit keeps phase)
  roll [a|b] <1/8..4>|off loop roll, in bars
  jump [a|b] <+-1|4|8|16> beat jump, in bars
  pitch [a|b] <+-pct>|reset   pitch fader, +-8%
  sync [a|b]              match tempo and phase to the master
  quantize on|off         snap loops and jumps to the beat grid (default on)
  (every manual control holds the automation; `resume` hands it back)
  cue a | cue b | cue off route a deck to the pre-listen output
  keylock [a|b] on|off    original pitch at any tempo (on), or resample (off)
  filter [a|b] <-1..1>    filter knob: -1 low-pass, 0 off, 1 high-pass;
                          add `res <0..1>` for resonance, or say `filter off`

Anything else is interpreted by the local model and queued to the next 32-bar
phrase. If the model is slow or down, keyword matching takes over.
"""


class Session:
    """Everything that is running: engine, scheduler, supervisor, autopilot."""

    def __init__(
        self,
        crate: list[TrackAnalysis],
        device: int | None = None,
        blocksize: int = DEFAULT_BLOCKSIZE,
        log_dir: Path = DEFAULT_LOG_DIR,
        cue_device: int | None = None,
        cue_channels: tuple[int, int] | None = None,
        record_path: Path | None = None,
        fallback_enabled: bool | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.crate = crate
        #: Where sidecars live, so an edited hot cue can be written back.
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.played: set[str] = set()
        #: Tracks cued this session, oldest first. The selector's repetition
        #: penalties (artist, key, back-to-back vocals) look back through it.
        self.history: list[TrackAnalysis] = []
        self._notices: queue.Queue[str] = queue.Queue()
        self._notice_listeners: list[Any] = []
        #: Tap tempo timestamps per deck, from time.monotonic().
        self._taps: dict[str, list[float]] = {}

        self.recorder = (
            SessionRecorder(Path(record_path)) if record_path is not None else None
        )
        self.engine = Engine(
            device=device,
            blocksize=blocksize,
            cue_device=cue_device,
            cue_channels=cue_channels,
            recorder=self.recorder,
        )
        # The pre-roll hook is what previews a transition before it plays. It
        # runs on the scheduler's own worker thread, never on the tick; when the
        # preview is disabled no hook is passed and no worker thread exists.
        self.scheduler = Scheduler(
            self.engine,
            on_dropped=self._on_dropped,
            on_pre_roll=self._on_pre_roll if config.PREVIEW_ENABLED else None,
            pre_roll_frames=int(config.PREVIEW_PRE_ROLL_S * SAMPLE_RATE),
        )
        #: What the preview needs about the transition arm_transition last
        #: queued: its two commands, the shape, and where it was placed. Replaced
        #: wholesale on every arm, so a preview of a superseded transition can
        #: tell it is stale by identity and leave the new one alone.
        self._armed_preview: dict | None = None
        #: Serialises the preview's check-cancel-resubmit of the queued commands.
        self._preview_lock = threading.Lock()
        #: One decision about the set at a time. The autopilot's tick, the
        #: REPL's commands and the web UI's requests each decide and cue
        #: on their own thread; without this, a Skip from the booth and the
        #: autopilot's own cue landed in the same instant and the second
        #: silently replaced the first. Re-entrant, because an override can
        #: call into the same cue path. PANIC never takes it.
        self.control_lock = threading.RLock()
        self._preview_listeners: list[Any] = []
        #: The most recent preview outcome, for the REPL's `state`.
        self.last_preview: Any = None
        self.session_log = SessionLog(log_dir)
        self.supervisor = Supervisor(
            self.engine,
            self.scheduler,
            crate,
            session_log=self.session_log,
            notify=self.notify,
        )

        #: The closed loop (SPEC §5): the master output measured bar by bar,
        #: the optional room mic, and the energy loop. None when disabled.
        self.room: room.RoomMonitor | None = (
            room.RoomMonitor(self.engine) if config.CLOSED_LOOP_ENABLED else None
        )
        #: Bars since the last room_reading line, so the log gets one per
        #: :data:`ROOM_LOG_BARS` rather than one per bar.
        self._room_bars: int = 0
        #: Whether the loop last reported a deviation past its reach, so that
        #: is logged once per episode rather than once per bar.
        self._room_saturated: bool = False
        self._room_deferred: bool = False

        #: Which deck is currently the one the audience hears.
        self.live_deck: str = "a"
        #: The decoded track waiting on the idle deck. Held here rather than
        #: read back from the deck because a LoadTrack is applied by the audio
        #: thread on its next callback -- code that cues and then immediately
        #: reads ``deck.track`` sees None and silently does nothing.
        self._cued: LoadedTrack | None = None
        #: The opening track, kept so the fallback can be armed from it.
        self._first_track: LoadedTrack | None = None
        #: Set while the autopilot has already armed a transition.
        self._transition_armed: bool = False
        #: How the last cue's tempo gets from the playing track to it.
        self.tempo_plan: Any = None
        #: Ride steps queued but not yet landed, as (engine frame, rate). The
        #: beat clock follows them -- see _follow_ride.
        #: Tracks whose audio would not decode this session. A file can rot,
        #: move onto a disconnected drive or be re-encoded between analysis and
        #: the gig, and the failure only shows at load. Remembering them is
        #: what stops the selector reaching for the same broken file every
        #: tick: without it one unreadable track stalls the whole set, because
        #: a track that never cues is never marked played.
        self._unplayable: set[str] = set()
        #: What the audio cannot say about a track (djai.gig): hit, anthem,
        #: explicit, era, genre block, rating. By track id.
        self.tags: dict[str, gig_mod.Tags] = gig_mod.load_tags(self.cache_dir)
        #: Tonight's gig (djai.gig.Gig), or None: the whole crate, no lists.
        self.gig: gig_mod.Gig | None = None
        #: The operator's last word on the floor (djai.crowd) and when it was
        #: given, in engine minutes. "" when nothing has been said.
        self.crowd: str = ""
        self.crowd_at_min: float = 0.0
        #: The cue decision whose outcome window is still open. Closed when
        #: the transition it led to finishes, which is the first moment there
        #: is anything to say about how it went.
        self._cue_decision: str | None = None
        self._ride_steps: list[tuple[int, float]] = []
        self._ride_deck: str = "a"
        #: Every ride and glide step carries this token, so dropping the ride
        #: withdraws all of them, whatever their origin. Replaced once used.
        self._ride_token = CancelToken("tempo")
        #: The energy correction in flight; a new request replaces it.
        self._energy_token = CancelToken("energy")
        #: The action language's plan in flight (djai.actions); superseded by
        #: the next plan.
        self._action_token: CancelToken | None = None
        #: One-shot: bring the next cued track in at this ranked mix-in region
        #: (1 = best) instead of its default mix-in. Set by a `cue` action.
        self.cue_mix_point: int | None = None
        #: Hold the beat clock where it is instead of gliding to each
        #: incoming track's own tempo. Off by default; `lock bpm` turns
        #: it on for operators who want a fixed-tempo set.
        self.master_tempo_locked: bool = bool(config.MASTER_TEMPO_LOCKED)
        self._clock_at_arm: float = 0.0
        #: Where the set is taking the tempo, in BPM, or None to stay where it
        #: is. The journey rides toward it a track at a time; nothing jumps.
        self.tempo_target: float | None = None
        #: Phase 7c: a planned tempo move, ``(from_bpm, to_bpm, start_frame,
        #: frames)`` on the engine's clock; the target walks along it.
        self.tempo_curve: tuple[float, float, int, int] | None = None
        #: How strictly key steers the next pick: one of
        #: selector.HARMONIC_MODES. "boost" lasts one cue, then the mode it
        #: replaced comes back (an energy boost "in moderation").
        self.harmonic: str = "auto"
        self._harmonic_after_boost: str = "auto"
        #: The operator's master level, linear, never above unity (`volume`).
        self.master_level: float = 1.0
        #: A set phase with a time limit ("build for 20 minutes"):
        #: (time.monotonic() deadline, phase to return to), or None.
        self._phase_until: tuple[float, str] | None = None
        #: The operator's key shift for the next incoming track, in semitones,
        #: or None to let the clash rule decide (`key +1`, `key reset`).
        self.key_shift_request: int | None = None
        #: The plan the last cue made: its first step is what was cued, the
        #: rest is where the set was heading. Shown in the UI, re-made at
        #: every cue.
        self.journey: Any = None
        #: Selector and critic weights, learned from the feedback log. Empty
        #: until :mod:`djai.feedback` has something to say.
        self.selector_weights: dict[str, float] = {}
        self.critic_weights: dict[str, float] = {}
        #: Learned per-family weights for generated transitions (to-do 5.3).
        self.family_weights: dict[str, float] = {}
        #: What the logs said when the weights were last learned, for the UI.
        self.feedback_summary: dict[str, Any] = {}
        #: Bars added to (or taken off) every blend's planned length, learned
        #: from "too early" / "too late" (djai.feedback). 0 until taught.
        self.timing_bias_bars: int = 0
        #: The stable model in use (djai.feedback), loaded once at start and
        #: changed only by `model learn` or `model rollback`.
        self._stable_model: dict | None = None
        #: Where tonight's layer starts reading this session's log: after
        #: whatever a mid-set `model learn` already folded into the stable one.
        self._night_from: int = 0
        self._model_checked: bool = False
        #: The suggestion rows last written to the log, so a UI polling the
        #: panel writes one line per change rather than one per poll.
        self._shown_ids: tuple[str, ...] = ()
        #: Stem moves the armed transition will make: one dict per move, for
        #: the log and the UI. See :meth:`_start_stem_moves`.
        self.stem_moves: list[dict] = []
        #: A stem move decided while the transition was still being planned,
        #: carried until the commands are queued.
        self._pending_stem_moves: list[dict] = []
        #: Stems are an improvement to reach for, never a dependency: with no
        #: separated stems, or with this off, transitions run on EQ alone.
        self.stems_enabled: bool = config.STEMS_ENABLED
        #: Each deck's own audio before a stem move, so it can be put back --
        #: the original, not a sum of stems, which is ~19 dB off the master.
        self._stem_origin: dict[str, LoadedTrack] = {}
        #: Stem moves that only make sense together (an outgoing acapella over
        #: the incoming instrumental): each half waits here for the other, and
        #: a pair with a half skipped is dropped whole (Phase 7a step 4a).
        self._stem_pairs: dict[int, dict] = {}
        self._stem_pair_lock = threading.Lock()
        self._stem_pair_seq = 0
        #: When each no-cue warning was last reported, keyed by (reason, live
        #: track title). See :meth:`_report_no_cue`.
        self._no_cue_reported: dict[tuple[str, str | None], float] = {}
        #: The latest reason a cue failed, so `go` can say why, not guess.
        self._last_no_cue: str | None = None
        #: Monotonic time a transition was first seen armed with nothing queued
        #: and nothing running, or None.
        self._stuck_arm_since: float | None = None
        #: Extra bars the user asked to hold the blend for.
        self.hold_extra_bars: int = 0

        #: Manual override. While frozen the autopilot cues and arms nothing;
        #: the current track plays and the operator decides what happens next.
        #: Deliberately does NOT stop the supervisor -- drift correction is not
        #: automation the DJ is overriding, it is the mix staying beat-matched --
        #: and does not stop recovery from silence, because the whole point of
        #: this program is that the room never hears nothing.
        self.frozen: bool = False
        #: "autonomous": the autopilot cues and blends on its own. "assisted"
        #: (co-pilot): it cues and proposes, and blends on the operator's `go`
        #: -- or at the last call, because the room never hears nothing.
        self.mode: str = "autonomous"
        #: The MC has the mic: the master is dipped, arming waits for the last
        #: call, and the closed loop does not read the dip as a fault.
        self.mc: bool = False
        self._mc_token = CancelToken("mc")
        #: The cued track a hold (co-pilot or MC) was last announced for, so
        #: the proposal and the last call are each said once.
        self._held_for: tuple[str, str] | None = None
        #: A track the operator has forced to be next, overriding the selector.
        self._forced_next: TrackAnalysis | None = None
        #: Operator's transition-style preference: a name from
        #: :data:`djai.transition.STYLES`, or "auto" to let the rules decide.
        #: The model may set this; it never computes timing or curves.
        self.transition_style: str = "auto"
        #: One line each on why the last transition and pick were chosen,
        #: for the booth (djai-perform P0.2).
        self.transition_why: str = ""
        #: The operator's nudge to aggression (energy requests), bounded by
        #: narrative.aggression (djai-perform 5.2).
        self.aggression_nudge: float = 0.0
        from djai import memory as memory_mod

        #: Long-term transition memory, across sets (djai-perform Phase 6).
        self.memory = memory_mod.Memory(self.cache_dir / "memory" / "transition_memory.json")
        #: An early cut the narrative asked for, with its reason, and the bar
        #: of deck A it hands over on (5.4).
        self._early_cut: str | None = None
        self._early_cut_bar: float | None = None
        #: Tension moves already made on the live track (5.4).
        self._tension_used: tuple[str, set] = ("", set())
        self._style_refusal: str | None = None
        #: The track the operator cued (forced or from the cue queue): the
        #: narrative leaves that hand-over alone (5.4).
        self._operator_cued_id: str | None = None
        #: Engine frame of the last pending section-extension jump (P3).
        self._extending_until: int = 0
        self.pick_why: str = ""
        self._transition_candidates: list[dict] = []
        #: Where the set is: one of selector.SET_PHASES, or "auto" for no
        #: intensity target at all.
        self.set_phase: str = "auto"
        #: Snap manual loops, rolls and jumps to the beat grid.
        self.quantize: bool = True
        #: A manual performance control is in charge. Shown as HELD; `resume`
        #: (or RESUME in the UI) clears it along with the freeze.
        self.manual_held: bool = False
        #: Pending loop-in point per deck, in original track frames.
        self._loop_in: dict[str, float] = {}
        #: What the rules picked last time, and why. Shown in the UI so the
        #: operator can see the reasoning rather than guess at it.
        self.last_transition_choice: tuple[str, str] = ("", "")
        #: Energy direction the operator last asked for, in -1..1. Passed to
        #: the transition designer as context.
        self.energy_direction: float = 0.0
        #: Each track's 1-10 energy (djai.energy.load), read once here from
        #: the sidecar cache; empty until `analyze-energy` has run.
        try:
            self.energies: dict[str, dict] = energy_mod.load(self.cache_dir)
        except Exception as exc:  # sqlite3.Error, a corrupt row: play without it
            logging.getLogger(__name__).warning("energy cache unreadable: %s", exc)
            self.energies = {}
        #: The operator's energy target over time, ``[(epoch_s, 1-10), ...]``
        #: (djai.energy plans), or None for no target.
        self.energy_plan: list[tuple[float, float]] | None = None
        #: The operator asked to go straight there: the 2-point jump limit is
        #: off until the set reaches the target.
        self.energy_jump: bool = False
        #: An in-flight transition design: {"thread", "track_id", "raw",
        #: "reason"}. Filled during the pre-roll window by a worker thread and
        #: read without blocking when the transition is armed.
        self._design: dict | None = None
        #: The intent engine, when one is wired up. Only ever used off the
        #: scheduler and audio paths.
        self.intent_engine = None
        #: Per-session tally: where each transition's shape came from, and
        #: which style ran. A silent fallback looks exactly like a model with
        #: no imagination, so the counts are on screen rather than in a log
        #: nobody reads mid-set.
        self.design_counts: Counter = Counter()
        self.style_counts: Counter = Counter()
        #: Transition mode for generated shapes (SPEC §4): "invisible",
        #: "showy", or "auto" to decide per pair from energy and set phase.
        self.transition_mode: str = "auto"
        #: Shape signatures of the transitions armed so far, oldest first. The
        #: generator's diversity penalty looks back through it.
        self.shape_history: list[str] = []
        #: Phase 7b: the reason the last generated shape was built for.
        self._generated_reason: str | None = None
        #: Seed for generation. With the track pair and the transition's index
        #: it fixes every generated transition, so a set replays exactly.
        self.set_seed: int = 0
        #: Persisted set state: the cue queue, history and plan. In memory
        #: only unless given a path (cmd_play gives it one). See djai.setstate.
        self.set_state: SetState = SetState()
        #: Track id -> why the next transition into it must be conservative
        #: (an echo out into its mix-in, no long beatmatched blend): a
        #: quarantined grid, or a tempo bridge the operator chose.
        self._conservative: dict[str, str] = {}
        #: Track id cued by "play now", waiting for the next tick to arm it.
        self._play_now: str | None = None
        #: The set plan (SPEC §6), or None: with none, selection is the journey
        #: planner alone, exactly as before Phase 3. `plan` or cmd_play makes one.
        self.set_plan: "planner.Plan | None" = None
        self.persona: str = "default"
        self.set_minutes: float = planner.SET_MINUTES

        self.fallback_enabled = (
            config.FALLBACK_ENABLED if fallback_enabled is None else fallback_enabled
        )
        self.watchdog: Watchdog | None = None
        #: Let the autopilot arm the fallback the first time a deck reaches
        #: PLAYING. Only an idle start needs this -- there is nothing decoded
        #: at launch to hand the safety net -- and it stays off by default so
        #: that constructing a Session never starts a watchdog thread on its
        #: own. `cmd_play` turns it on for the idle path.
        self.autoarm_fallback: bool = False

        self._autopilot: threading.Thread | None = None
        self._stop = threading.Event()

    # --- notices -------------------------------------------------------------

    def add_notice_listener(self, fn: Any) -> None:
        """Also hand notices to ``fn``. Used by the web UI.

        A fan-out rather than a second consumer of the queue: if the UI drained
        the same queue the REPL does, each line would go to whichever happened
        to ask first and the other would never see it.
        """
        self._notice_listeners.append(fn)

    def notify(self, message: str) -> None:
        """Queue a line for the REPL to print. Called from background threads."""
        self._notices.put(message)
        for fn in self._notice_listeners:
            try:
                fn(message)
            except Exception:
                pass  # a broken listener must not silence the REPL

    def add_preview_listener(self, fn: Any) -> None:
        """Call ``fn(kind, payload)`` as previews start and finish.

        ``kind`` is "started" (payload: the style being previewed) or
        "finished" (payload: the :class:`djai.revise.PreviewOutcome`). Called
        from the pre-roll worker thread.
        """
        self._preview_listeners.append(fn)

    def _preview_event(self, kind: str, payload: Any) -> None:
        for fn in self._preview_listeners:
            try:
                fn(kind, payload)
            except Exception:
                pass  # a broken listener must not stop a transition

    def drain_notices(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self._notices.get_nowait())
            except queue.Empty:
                return out

    def _on_dropped(self, cmd: Any) -> None:
        self.notify(f"[engine] command queue full, dropped {cmd.describe()}")

    # --- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        # What the logs already taught, before a note is played: weights for
        # the critic's measures and the selector's similarities.
        try:
            self.reload_feedback()
        except Exception as exc:  # noqa: BLE001 - a set starts without it
            log.warning("could not load feedback weights: %s", exc)
        if self.recorder is not None:
            self.recorder.start()
        self.engine.start()
        self.scheduler.start()
        self.supervisor.start()
        self._autopilot = threading.Thread(
            target=self._autopilot_loop, name="djai-autopilot", daemon=True
        )
        self._autopilot.start()
        self.session_log.write(
            "session_start",
            device=str(self.engine.device),
            blocksize=self.engine.blocksize,
            crate_size=len(self.crate),
            cue=self.engine.cue_mode,
            recording=str(self.recorder.path) if self.recorder else None,
        )

    def arm_fallback(self, track: LoadedTrack | None = None) -> bool:
        """Load the safety net and start watching. Call once, after start().

        Defaults to the opening track, which is already decoded and in memory --
        so the safety net needs no disk access at the moment it is needed. It
        is what plays only when no deck is playing at the takeover; otherwise
        the player switches to the live song at its playhead
        (FallbackPlayer.cue).

        The watchdog watches the scheduler and autopilot threads because those
        are what stop the music being replaced: with either dead, the current
        track plays out and then the room hears nothing.
        """
        if not self.fallback_enabled:
            return False
        if track is None:
            track = self._first_track
        if track is None:
            self.notify("[fallback] nothing decoded yet - safety net NOT armed")
            return False
        player = FallbackPlayer.from_track(track)
        # The player holds the audio array it needs, so the session's reference
        # to the opening track has done its job. Keeping it pinned a whole
        # decoded track for the length of the night.
        if track is self._first_track:
            self._first_track = None
        self.watchdog = Watchdog(
            self.engine,
            player,
            threads={
                "scheduler": self.scheduler.thread,
                "autopilot": self._autopilot,
            },
            on_takeover=self._on_fallback,
            on_release=self._on_fallback_released,
            on_stream=self._on_stream,
            on_freeze=self._on_freeze,
        )
        self.watchdog.start()
        return True

    def _on_freeze(self, facts: dict) -> None:
        """The whole process was held up, audio included. Watchdog thread.
        The log says for how long, and whether it was short of memory."""
        self.session_log.write(
            "process_frozen",
            trigger=f"every thread held up for {facts['frozen_s']:.1f}s",
            action="none (reported)",
            **facts,
        )

    def _stall_facts(self) -> dict:
        return self.watchdog.stall_facts() if self.watchdog else {}

    def _on_stream(self, detail: str) -> None:
        """The watchdog reopened an output stream, or could not. Watchdog thread."""
        self.notify(f"[audio] {detail}")
        try:
            self.session_log.write("audio_stream", trigger="stream not running",
                                   action=detail, **self._stall_facts())
        except Exception:
            pass

    def _on_fallback_released(self, detail: str) -> None:
        """The watchdog handed the output back to the engine. Watchdog thread.

        Worth a line of its own: the room hears the mix again. The engine ran
        on unheard under the fallback, so the decks and any blend are where
        they would have been.
        """
        self.notify(f"[FALLBACK] released - {detail}")
        try:
            self.session_log.write(
                "fallback_released",
                trigger=detail,
                action="master output handed back to the engine; cueing resumes",
                track=(
                    self.engine.deck(self.live_deck).track.analysis.title
                    if self.engine.deck(self.live_deck).track is not None
                    else None
                ),
            )
        except Exception:
            pass

    def _on_fallback(self, reason: str) -> None:
        # What the takeover actually got, when it needed a stream of its own:
        # this line once said "handed to the fallback player" over silence.
        note = self.watchdog.output_note if self.watchdog else None
        self.notify(f"[FALLBACK] {reason} - playing the safety track"
                    + (f" ({note})" if note else ""))
        try:
            self.session_log.write(
                "fallback_engaged",
                trigger=reason,
                action="master output handed to the fallback player"
                       + (f": {note}" if note else ""),
                track=self.watchdog.player.title if self.watchdog else None,
                output=note,
                **self._stall_facts(),
            )
        except Exception:
            pass

    def attach_set_state(self, path: Path) -> str:
        """Persist the set to ``path``, resuming it if the last run was killed.

        A file marked ``ended`` belongs to a set that finished cleanly, and a
        fresh set starts over it. Anything else is a set that was killed
        mid-flight: its cue queue, what had played, its seed and its plan come
        back, so a restart carries on rather than starting the night again.
        """
        import random

        state = SetState.load(Path(path))
        if Path(path).exists() and not state.ended:
            by_id = {t.track_id: t for t in self.crate}
            for tid in state.history:
                if tid in by_id and tid not in self.played:
                    self.played.add(tid)
                    self.history.append(by_id[tid])
            self.set_state = state
            self.set_seed = state.set_seed
            self.persona = state.persona
            self.session_log.write(
                "set_resumed", trigger=str(path),
                action=f"{len(state.cue_queue)} cue(s), {len(state.history)} played",
            )
            return (f"Resumed the set: {len(state.cue_queue)} cue(s) queued, "
                    f"{len(state.history)} track(s) already played.")
        self.set_seed = random.randrange(1 << 31)
        self.set_state = SetState(
            path=Path(path), set_seed=self.set_seed,
            cue_queue=self.set_state.cue_queue,
            history=[t.track_id for t in self.history],
        )
        self.set_state.save()
        return "New set."

    def shutdown(self) -> None:
        if self.set_state.path is not None:
            self.set_state.ended = True
            self.set_state.save()
        self._stop.set()
        if self.watchdog is not None:
            self.watchdog.stop()
        if self._autopilot is not None:
            self._autopilot.join(timeout=2.0)
        self.scheduler.stop()
        try:
            self.session_log.write(
                "session_end",
                frames_played=self.engine.frames_played,
                underruns=self.engine.underruns,
                interventions=self.supervisor.interventions,
                recorded_s=(
                    round(self.recorder.seconds_written, 1) if self.recorder else None
                ),
            )
        except ValueError:
            pass  # log already closed
        self.supervisor.stop()
        self.engine.stop()  # also stops the recorder, flushing its ring

    # --- manual override -----------------------------------------------------

    def freeze(self, frozen: bool = True) -> str:
        """Stop or resume the autopilot. The current track keeps playing."""
        self.frozen = frozen
        if not frozen:
            self.manual_held = False
        elif self._transition_armed and not self.engine.transition_active:
            # Taking over means the automation makes no further move: a blend
            # armed 16 bars out would otherwise fire into the operator's hands.
            # The cued track stays cued (an operator's own cue is never
            # dropped), so `resume` re-arms the same track. A blend already
            # running is the fader's and `cancel`'s to take.
            cued = self._cued
            self.abort_armed_transition(trigger="operator took over")
            self._drop_unlanded_ride()
            self._cued = cued
        self.session_log.write(
            "automation_frozen" if frozen else "automation_resumed",
            trigger="manual override",
            action="autopilot will not cue or arm" if frozen else "autopilot resumed",
        )
        if frozen:
            return (
                "Automation frozen. The current track plays on; nothing will be "
                "cued or blended until you say `resume`."
            )
        return "Automation resumed."

    def force_next(self, needle: str) -> str:
        """Pin the next track, overriding the selector. Re-cues if idle."""
        track = _resolve_track(self.crate, needle)
        if track is None:
            return f"No track in the crate matches {needle!r}."
        reason = self._set_aside(track)
        if reason is not None:
            return f"Cannot play {track.title}: {reason}. Re-analyse it first."
        self._forced_next = track
        self.session_log.write(
            "forced_next",
            track=track.title,
            trigger=f"manual override: {needle!r}",
            action="next cue will use this track instead of the selector's pick",
        )
        # If a track is already sitting cued, replace it now rather than at the
        # next tick -- the operator asked for this one, not the one after.
        if self.has_cued_track() and not self.engine.transition_active:
            self._cued = None
            self.engine.deck(self.cued_deck()).set_gain(0.0)
            if self.cue_next(origin="manual"):
                return f"Next up: {track.title} (cued now)."
        return f"Next up: {track.title}."

    MODES: tuple[str, ...] = ("autonomous", "assisted")

    def set_mode(self, name: str) -> str:
        """Autonomous, or assisted (co-pilot): the AI proposes, you say `go`."""
        name = {"auto": "autonomous", "copilot": "assisted", "co-pilot": "assisted"}.get(name, name)
        if name not in self.MODES:
            return f"Mode is {self.mode}. Say `mode autonomous` or `mode assisted`."
        self.mode = name
        self._held_for = None
        self.session_log.write("mode_changed", trigger="operator", action=name)
        if name == "assisted":
            return ("Co-pilot: I cue and propose the next track; say `go` to blend. "
                    "With no answer by the last call I blend anyway.")
        return "Autonomous: I cue and blend on my own."

    #: The MC's dip: -12 dB, in over a beat, back out over a bar.
    MC_DUCK: float = 0.25
    MC_STEPS: int = 8

    def set_mc(self, on: bool) -> str:
        """Dip the master under the MC, or bring it back. On the next beat."""
        if on == self.mc:
            return "The MC already has the mic." if on else "No MC on the mic."
        self.mc = on
        self._held_for = None
        # A new dip supersedes one still ramping; start from where it got to.
        self.scheduler.cancel(self._mc_token)
        token = self._mc_token = CancelToken("mc")
        start, beat = glue.beat_grid(self.engine)
        span = beat if on else 4.0 * beat
        cur = float(self.engine._master_gain)
        to = self.MC_DUCK if on else 1.0
        for i in range(1, self.MC_STEPS + 1):
            self.scheduler.submit(SetMasterGain(
                gain=cur + (to - cur) * i / self.MC_STEPS,
                execute_at=int(start + span * (i - 1) / (self.MC_STEPS - 1)),
                origin="mc", token=token,
            ))
        self.session_log.write(
            "mc_on" if on else "mc_off", trigger="operator",
            action=(f"master to {20 * math.log10(to):+.0f} dB over "
                    f"{'a beat' if on else 'a bar'}; arming "
                    f"{'waits for the last call' if on else 'free'}"),
        )
        if on:
            return "Mic's yours: music dipped 12 dB, nothing blends until `mc off` or the last call."
        return "Music back up over a bar."

    def set_harmonic(self, mode: str) -> str:
        """How strictly key steers the next pick (selector.HARMONIC_MODES).

        ``strict`` is "keep it in key"; ``boost`` is one energy-boost key move
        (+2 or +7 on the Camelot wheel, same letter) for the next track, then
        the previous mode again; ``free`` ignores key for a while; ``auto`` is
        the tiers as before. docs/dj_research.md section 3.
        """
        mode = {"in key": "strict", "key": "strict", "on": "strict", "lift": "boost",
                "off": "free", "ignore": "free"}.get((mode or "").strip().lower(),
                                                     (mode or "").strip().lower())
        if mode not in selector_mod.HARMONIC_MODES:
            return (f"Harmonic mode is {self.harmonic}. Say `harmonic "
                    f"{'|'.join(selector_mod.HARMONIC_MODES)}`.")
        if mode == "boost":
            if self.harmonic != "boost":
                self._harmonic_after_boost = self.harmonic
        self.harmonic = mode
        self.session_log.write("harmonic_mode", trigger="operator", action=mode)
        recued = ""
        if self.has_cued_track() and not self._transition_armed:
            # The cued choice was made under the old mode: re-cue under the
            # new one, as a change of energy direction does. A boost spends
            # itself on this cue.
            self.scheduler.cancel_matching(lambda c: isinstance(c, LoadTrack))
            if self.cue_next(self.energy_direction, origin="user") and self._cued is not None:
                recued = f" Cued: {self._cued.title}."
        return {
            "strict": "Keeping it in key: only compatible keys (or a one-semitone "
                      "key-shift) unless nothing else fits.",
            "boost": "Energy boost: the next track moves the key up (+2 or +7 on the "
                     "Camelot wheel) if one is in tempo, then back to normal.",
            "free": "Key ignored for now: tracks ranked on everything else.",
            "auto": "Key back to normal: compatible keys preferred, never required.",
        }[mode] + recued

    # --- the floor, tags and the gig (djai.crowd, djai.gig) -------------------

    def set_crowd(self, reading: str, origin: str = "operator") -> str:
        """The operator's word on the floor: ``full``, ``thinning``, ``empty``,
        or "" to clear it. Steers the picks while fresh (djai.crowd)."""
        reading = (reading or "").strip().lower()
        if reading not in crowd_mod.READINGS + ("",):
            return ("Say `floor full`, `floor thinning`, `floor empty` or `floor clear`."
                    + (f" The floor reads {self.crowd_reading()}." if self.crowd_reading() else ""))
        self.crowd = reading
        self.crowd_at_min = self.played_minutes()
        effect = crowd_mod.effect(reading)
        self.session_log.write("crowd", trigger=origin, action=reading or "cleared",
                               familiar=effect.familiar, block=effect.block,
                               energy=effect.energy)
        for _ in range(effect.bolder):
            self.nudge_aggression(+1.0)
        note = ""
        if effect.recue and self.has_cued_track() and not self._transition_armed:
            # The cued pick was made for a floor that is not there any more.
            self.scheduler.cancel_matching(lambda c: isinstance(c, LoadTrack))
            if self.cue_next(origin="crowd") and self._cued is not None:
                note = f" Re-cued: {self._cued.title}."
        if self.set_plan is not None:
            self.replan("crowd")
        if not reading:
            return "Floor reading cleared."
        fresh = config.CROWD_FRESH_MINUTES
        return {
            "full": f"Floor full: staying in the groove (for {fresh:.0f} min).",
            "thinning": f"Floor thinning: reaching for songs they know, a step up (for {fresh:.0f} min).",
            "empty": f"Floor empty: switching it up with familiar songs and bolder mixes (for {fresh:.0f} min).",
        }[reading] + note

    def tag_song(self, query: str, words: list[str]) -> str:
        """Set tags on one song (djai.gig.parse_changes) and save them."""
        found = songs.lookup(self.crate, query)
        if found.status != "match":
            if found.status == "ambiguous":
                names = ", ".join(t.title for t in found.tracks)
                return f"{query!r} could be any of: {names}. Say the one you mean."
            return f"No track matches {query!r}."
        try:
            changes = gig_mod.parse_changes(words)
        except ValueError as exc:
            return f"Not tagged: {exc}."
        track = found.track
        if not changes:
            return f"{track.title}: {self.tags.get(track.track_id, gig_mod.Tags()).describe()}."
        tags = gig_mod.apply_changes(self.tags, track.track_id, changes)
        gig_mod.save_tags(self.cache_dir, self.tags)
        self.session_log.write("tagged", trigger="operator", track=track.title,
                               track_id=track.track_id, action=tags.describe())
        return f"{track.title}: {tags.describe()}."

    def tags_text(self) -> str:
        by_id = {t.track_id: t for t in self.crate}
        rows = [f"  {by_id[tid].title}: {t.describe()}"
                for tid, t in sorted(self.tags.items(), key=lambda kv: by_id[kv[0]].title
                                     if kv[0] in by_id else kv[0])
                if tid in by_id and not t.empty]
        if not rows:
            return ("No tracks are tagged. Say `tag <song> hit|anthem|explicit "
                    "era=<era> block=<genre> rating=<0-5>`.")
        return f"{len(rows)} tagged track(s):\n" + "\n".join(rows)

    def load_gig(self, path: str | Path | None) -> str:
        """Load tonight's gig file, or clear it with None."""
        if path is None:
            self.gig = None
            self.session_log.write("gig", trigger="operator", action="cleared")
            if self.set_plan is not None:
                self.replan("gig")
            return "Gig cleared: the whole crate, no lists."
        try:
            gig = gig_mod.load_gig(path, self.crate, self.cache_dir)
        except ValueError as exc:
            return f"Gig not loaded: {exc}"
        self.gig = gig
        self.session_log.write("gig", trigger="operator", action=f"loaded {path}",
                               name=gig.name, must=len(gig.must), never=len(gig.never),
                               crate=None if gig.crate_ids is None else len(gig.crate_ids),
                               clean=gig.clean, unresolved=gig.unresolved)
        if self.set_plan is not None:
            self.replan("gig")
        text = gig.describe(self.played, len(self.crate)) + "."
        if gig.unresolved:
            text += "\nNot found in the crate:\n" + "\n".join(f"  - {u}" for u in gig.unresolved)
        return text

    def gig_edit(self, which: str, query: str) -> str:
        """``must`` / ``never`` / ``allow`` one song tonight, without a file."""
        found = songs.lookup(self.crate, query)
        if found.status != "match":
            if found.status == "ambiguous":
                return f"{query!r} could be any of: {', '.join(t.title for t in found.tracks)}."
            return f"No track matches {query!r}."
        track = found.track
        gig = self.gig or gig_mod.Gig(name="tonight")
        tid = track.track_id
        must = tuple(m for m in gig.must if m != tid)
        never = set(gig.never) - {tid}
        crate_ids = gig.crate_ids
        if which == "must":
            must = must + (tid,)
            if crate_ids is not None:
                crate_ids = crate_ids | {tid}
        elif which == "never":
            never.add(tid)
        self.gig = dataclasses.replace(gig, must=must, never=frozenset(never),
                                       crate_ids=crate_ids)
        self.session_log.write("gig", trigger="operator", action=f"{which} {track.title}",
                               track_id=tid)
        if self.set_plan is not None:
            self.replan("gig")
        said = {"must": "must play tonight", "never": "will not be chosen tonight",
                "allow": "back to normal"}[which]
        return f"{track.title} {said}. {self.gig.describe(self.played, len(self.crate))}."

    #: "A bit louder / quieter", in dB.
    MASTER_STEP_DB: float = 3.0
    #: The quietest level `volume` sets, in dB. Quieter is a `stop`, not a level.
    MASTER_FLOOR_DB: float = -24.0

    def set_master_level(self, db: float | None = None, step_db: float = 0.0) -> str:
        """The operator's master level, in dB under full, on the next beat.

        Full (0 dB, unity) is the ceiling, and asking past it is refused with
        the reason. Every track is already loudness-normalised and the limiter
        is a safety net, not a loudness control: "keep out of the red"; "not
        enough volume calls for more amps and speakers, not more gain"; "pick
        a level early and resist the urge to continue to increase it"
        (docs/dj_research.md section 6, B4-B6). The level multiplies the
        master gain, so the MC dip and glue gestures return to it.
        """
        now_db = 20.0 * math.log10(max(self.master_level, 1e-6))
        target = now_db + step_db if db is None else float(db)
        if target > 1e-9:
            if now_db >= -1e-9:
                return ("The master is already at full. djai never pushes past it: "
                        "louder is the venue's amp, not more gain into the limiter.")
            target = 0.0
        target = max(self.MASTER_FLOOR_DB, target)
        self.master_level = 10.0 ** (target / 20.0)
        start, _beat = glue.beat_grid(self.engine)
        self.scheduler.submit(SetMasterLevel(
            level=self.master_level, execute_at=start, origin="operator"))
        self.session_log.write("master_level", trigger="operator",
                               action=f"master {target:+.1f} dB")
        if target >= -1e-9:
            return "Master at full (0 dB)."
        return f"Master at {target:+.0f} dB. `volume 0` puts it back to full."

    def _expire_phase(self) -> None:
        """End a timed set phase when its time is up (autopilot tick)."""
        until = self._phase_until
        if until is not None and time.monotonic() >= until[0]:
            self._phase_until = None
            reply = self.set_set_phase(until[1])
            self.notify(f"[autopilot] timed phase over. {reply}")

    def last_call_seconds(self) -> float:
        """The latest a held blend can wait: one phrase and the margin."""
        phrase_s = (self.autopilot_lead_seconds() - AUTOPILOT_MARGIN_SECONDS) / AUTOPILOT_LEAD_PHRASES
        return phrase_s + AUTOPILOT_MARGIN_SECONDS

    def _arm_held(self, live) -> bool:
        """Whether arming waits: co-pilot for `go`, or the MC. Until the last call."""
        why = ("the MC has the mic" if self.mc
               else "co-pilot: waiting for `go`" if self.mode == "assisted" else None)
        if why is None or self._cued is None:
            return False
        title = self._cued.analysis.title
        waiting = self._seconds_to_mix_out(live) > self.last_call_seconds()
        said = (title, "wait" if waiting else "last call")
        if self._held_for != said:
            self._held_for = said
            if waiting:
                self.session_log.write("arm_held", track=title, trigger=why,
                                       action="proposed; waiting")
                self.notify(f"[copilot] next up: {title}. Say `go` to blend, or cue "
                            "something else." if not self.mc else
                            f"[mc] holding the blend into {title} while the mic is live")
            else:
                self.session_log.write("arm_last_call", track=title, trigger=why,
                                       action="no answer by the last call; blending")
                self.notify(f"[autopilot] last call: blending into {title} now")
        return waiting

    def explain(self) -> str:
        """Why the set is doing what it is doing, read back from the log.

        Only fields as they were logged when each decision was taken -- never
        recomputed now, so the answer cannot be a story told after the fact.
        """
        wanted = ("track_cued", "transition_armed", "closed_loop", "arm_held",
                  "run_dry", "track_unplayable", "cue_missing")
        last: dict[str, dict] = {}
        try:
            lines = self.session_log.path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            return f"The session log cannot be read: {exc}"
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") in wanted:
                last[row["event"]] = row
        if not last:
            return "Nothing decided yet: the log has no cue, blend or correction."
        out = []
        for event in wanted:
            row = last.get(event)
            if row is None:
                continue
            when = str(row.get("ts", ""))[11:19]
            did = f" {row['decision_id']}" if row.get("decision_id") else ""
            head = f"[{when}{did}] {event}"
            if row.get("track"):
                head += f" {row['track']}"
            out.append(f"{head}: {row.get('action')} (because: {row.get('trigger')})")
            if event == "transition_armed":
                out.append(f"    rule: {row.get('style_rule')}; placement: "
                           f"{row.get('plan_reason')}; design: {row.get('design_source')}")
            snap = row.get("snapshot")
            if snap:
                out.append(f"    seen: master {snap.get('master_bpm')} BPM, "
                           f"peak {snap.get('master_peak')}, blend "
                           f"{'running' if snap.get('transition_active') else 'idle'}")
        return "\n".join(out)

    # --- song suggest and cue (Phase 3.2) -------------------------------------

    #: Cue modes. "after" waits for N more tracks first.
    CUE_MODES: tuple[str, ...] = ("next", "after", "now")

    @property
    def cue_queue(self) -> list[dict]:
        return self.set_state.cue_queue

    def suggest(self, n: int = 5) -> list["songs.Suggestion"]:
        """Top ``n`` next tracks from the playing one, each with its reasons.

        A list that differs from the last one shown is logged with every row's
        reason terms: which of them the operator then cues, and which they pass
        over, is what the preference learner reads (djai.feedback.choices).
        """
        current = self._keyed(self.live_deck)
        live_bpm = self._playing_bpm()
        rows = songs.suggest(
            self.crate, current, self._selectable(), n=n,
            plan_fit=self.plan_fit,
            energy_direction=self.energy_direction, set_phase=self._phase_arg(),
            history=self.history, cache_dir=self.cache_dir,
            weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic, playing_bpm=live_bpm or None, gig=self._gig_ctx(),
            travel=self.tempo_target is not None,
        )
        ids = tuple(r.track.track_id for r in rows)
        if ids and ids != self._shown_ids:
            self._shown_ids = ids
            self.session_log.write(
                "suggestions_shown", trigger="suggest", persona=self.persona,
                action=f"{len(rows)} shown",
                rows=[{"track_id": r.track.track_id, "rank": r.rank,
                       "score": round(r.score, 4), "terms": r.terms} for r in rows],
            )
        return rows

    def plan_fit(self, track: TrackAnalysis) -> float:
        """How well a track fits the set plan, 0..1 (0 with no plan)."""
        return planner.plan_fit(self.set_plan, track, self.crate)

    def replan(self, reason: str) -> "planner.Plan | None":
        """Re-make the set plan from where the set is now. Control thread.

        Soft by design: called after every cue, on every change to the cue
        queue, and when the set goes off the plan. Only its first slot is ever
        acted on. Logged with its critic score and its three horizons.
        """
        if self.set_plan is None and reason != "planned":
            return None
        persona = planner.PERSONAS.get(self.persona, planner.PERSONAS["default"])
        # The opener is not on its deck until the next callback; planned from
        # an empty deck, the next slot ignored its tempo and key.
        current = (self._keyed(self.live_deck) or self.history[-1]) if self.history else None
        elapsed = self.engine.frames_played / SAMPLE_RATE / 60.0
        plan = planner.plan_set(
            self.crate, current, list(self.history), list(self.cue_queue), persona,
            elapsed_min=elapsed, minutes=self.set_minutes,
            playing_bpm=self._playing_bpm() or None, excluded=self._unplayable | self._gig_excluded(),
            weights=self.selector_weights, cache_dir=self.cache_dir, seed=self.set_seed, gig=self._gig_ctx(),
        )
        plan.reason = reason
        self.set_plan = plan
        self.set_state.plan = plan.as_dict()
        self.set_state.persona = self.persona
        self.set_state.save()
        c = plan.critique
        self.session_log.write(
            "set_plan", trigger=reason,
            action=(f"{len(plan.slots)} tracks over {plan.minutes:.0f} min, "
                    f"critic {c['score']:.1f}/10"),
            persona=self.persona, critic=c,
            near=[s.track.title for s in plan.near],
            mid=[s.track.title for s in plan.mid],
            full=[s.track.title for s in plan.slots],
            slots=[s.as_dict() for s in plan.slots],
        )
        self._ask_plan_note(plan)
        return plan

    def _ask_plan_note(self, plan: "planner.Plan") -> None:
        """An advisory LLM note on the plan, on its own thread. Never waited on.

        The rules-based critic's score is the one that is logged and used;
        the model only adds a sentence. With no model, nothing happens.
        """
        engine = self.intent_engine
        if engine is None or not getattr(engine, "available", False) \
                or not hasattr(engine, "critique_plan"):
            return
        summary = plan.summary()

        def work() -> None:
            note, why = engine.critique_plan(summary)
            self.session_log.write(
                "set_plan_note", trigger="llm narrative critic",
                action=(note or {}).get("note", "") if note else f"none ({why})",
                llm_score=(note or {}).get("score"),
            )

        threading.Thread(target=work, name="djai-plan-note", daemon=True).start()

    def set_persona(self, name: str) -> str:
        if name not in planner.PERSONAS:
            return f"Personas: {', '.join(planner.PERSONAS)}."
        self.persona = name
        self.set_state.persona = name
        self.set_state.save()
        # Preferences are learned per persona: the weights change with it.
        self.reload_feedback()
        self.replan(f"persona {name}")
        return f"Persona: {name}."

    def _cap_path(self, track: TrackAnalysis, from_bpm: float | None = None):
        """How the playing tempo meets ``track`` inside the stretch cap."""
        bpm = from_bpm if from_bpm else self._playing_bpm()
        if not bpm:
            return selector_mod.TempoPath("direct")
        return selector_mod.tempo_path(bpm, track.bpm, travel=True)

    def cue_song(self, query: str, mode: str = "next", after: int = 0) -> str:
        """Find a track by name and queue it. Never guesses, never drops.

        Deterministic: the lookup is djai.songs.lookup. Several close matches
        are returned to the operator and nothing is queued; no match says so.
        """
        mode = mode if mode in self.CUE_MODES else "next"
        found = songs.lookup(self.crate, query)
        if found.status == "none":
            self.session_log.write("cue_lookup", trigger=query, action="no match")
            return f"No track matches {query!r}. Nothing was queued."
        if found.status == "ambiguous":
            self.session_log.write(
                "cue_lookup", trigger=query, action="ambiguous",
                candidates=[t.title for t in found.tracks],
            )
            lines = "\n".join(f"  - {t.title}" for t in found.tracks)
            return (f"{query!r} matches more than one track:\n{lines}\n"
                    "Say `cue <title>` with the one you mean.")
        return self.cue_track(found.track, mode, after, query=query)

    def cue_track(self, track: TrackAnalysis, mode: str = "next", after: int = 0,
                  query: str = "") -> str:
        """Queue a known track. The one entry point for every surface."""
        reason = self._set_aside(track)
        if reason is not None:
            return f"Cannot cue {track.title}: {reason}. Re-analyse it first."
        if mode != "after" and self._decks_empty():
            # Nothing is playing for a queue to follow, so "next" and "now" mean
            # open the set on it. "after N" still waits in the queue.
            if not self.start_first_track(track=track):
                return f"Cannot play {track.title}: it will not decode. Nothing was queued."
            self.session_log.write(
                "cue_added", track=track.title, trigger=f"operator: {query or track.title}",
                action="opened the set on it", track_id=track.track_id,
                persona=self.persona,
                from_suggestion=(self._shown_ids.index(track.track_id) + 1
                                 if track.track_id in self._shown_ids else None),
            )
            return self._now_playing_text(track)
        warning = None
        if getattr(track, "quarantined", False):
            warning = (f"low grid confidence ({track.grid_confidence:.2f}): it will "
                       "come in on an echo out, not a long blend")
        objection = self.gig.objection(track, self.tags) if self.gig is not None else ""
        if objection:
            # The operator is the DJ: a request plays, and they hear why the
            # gig would not have chosen it.
            warning = f"{warning}; {objection}" if warning else objection
        entry = self.set_state.add_cue({
            "track_id": track.track_id, "title": track.title, "mode": mode,
            "after": max(0, int(after)) if mode == "after" else 0,
            "status": "queued", "bridge": None, "warning": warning,
            "added_at": time.time(),
        }, front=(mode == "now"))
        self.session_log.write(
            "cue_added", track=track.title, trigger=f"operator: {query or track.title}",
            action=f"queued ({mode}{' ' + str(entry['after']) if mode == 'after' else ''})",
            cue_id=entry["id"], warning=warning, track_id=track.track_id,
            persona=self.persona,
            from_suggestion=(self._shown_ids.index(track.track_id) + 1
                             if track.track_id in self._shown_ids else None),
        )
        when = self._mode_text(entry)
        cued = self._cued
        if entry["mode"] == "next" and cued is not None and cued.analysis.track_id != track.track_id:
            # "Plays next" is not true while another track is already cued:
            # that one plays first, and the queue is read at the next cue.
            when = f"plays after {cued.title}, which is already cued"
        reply = f"Queued {track.title} ({when})."
        bridge = self._check_bridge(entry)
        if bridge:
            reply += " " + bridge
        if warning:
            reply += f" Warning: {warning}."
        self.replan("cue added")
        if mode == "now" and entry["status"] == "queued":
            reply += " " + self._play_now_entry(entry)
        return reply

    @staticmethod
    def _mode_text(entry: dict) -> str:
        if entry["mode"] == "after":
            return f"after {entry['after']} more track(s)"
        return {"next": "plays next", "now": "plays now"}[entry["mode"]]

    def _check_bridge(self, entry: dict) -> str:
        """Mark a cue the stretch cap cannot reach, and ask. '' if it can."""
        track = self._track_by_id(entry["track_id"])
        if track is None or entry.get("bridge"):
            return ""
        path = self._cap_path(track)
        if path.blendable:
            entry["status"] = "queued"
            self.set_state.save()
            return ""
        entry["status"] = "needs_bridge"
        self.set_state.save()
        msg = (f"{track.title} ({track.bpm:.1f} BPM) is beyond the "
               f"+-{config.MAX_STRETCH_RATIO:.0%} stretch cap from {self._playing_bpm():.1f} "
               "BPM, even half or double time. Choose: `bridge tempo` (echo out, it "
               "comes in at its own tempo) or `bridge track` (a bridge track first). "
               "It stays queued until you choose.")
        self.session_log.write("cue_needs_bridge", track=track.title,
                               trigger="stretch cap", action="asked the operator",
                               cue_id=entry["id"])
        self.notify(f"[cue] {msg}")
        return msg

    def _track_by_id(self, track_id: str) -> TrackAnalysis | None:
        return next((t for t in self.crate if t.track_id == track_id), None)

    def resolve_bridge(self, choice: str) -> str:
        """Answer the bridge question for the first cue waiting on one."""
        entry = next((e for e in self.cue_queue if e["status"] == "needs_bridge"), None)
        if entry is None:
            return "No cue is waiting on a bridge."
        track = self._track_by_id(entry["track_id"])
        if choice == "tempo":
            entry.update(status="queued", bridge="tempo")
            self.set_state.save()
            self.session_log.write("cue_bridge", track=entry["title"], trigger="operator",
                                   action="tempo bridge (echo out at its own tempo)")
            return f"{entry['title']} will come in on a tempo bridge."
        if choice == "track":
            bridge = self._bridge_track(track) if track else None
            if bridge is None:
                return ("No track in the crate bridges that gap inside the cap. "
                        "Say `bridge tempo` instead.")
            entry.update(status="queued", bridge="track")
            i = self.cue_queue.index(entry)
            self.cue_queue.insert(i, {
                "id": self.set_state.next_cue_id, "track_id": bridge.track_id,
                "title": bridge.title, "mode": "next", "after": 0, "status": "queued",
                "bridge": None, "warning": None, "added_at": time.time(),
                "bridge_for": entry["id"],
            })
            self.set_state.next_cue_id += 1
            self.set_state.save()
            self.session_log.write("cue_bridge", track=entry["title"], trigger="operator",
                                   action=f"bridge track {bridge.title} inserted before it")
            self.replan("bridge track inserted")
            return f"{bridge.title} ({bridge.bpm:.1f} BPM) goes first, then {entry['title']}."
        return "Say `bridge tempo` or `bridge track`."

    def _bridge_track(self, target: TrackAnalysis) -> TrackAnalysis | None:
        """The best-ranked track reachable now from which ``target`` is reachable."""
        current = self._keyed(self.live_deck)
        queued = {e["track_id"] for e in self.cue_queue}
        for c in rank_candidates(
            self.crate, current, self._selectable() | queued, self.energy_direction,
            history=self.history, cache_dir=self.cache_dir,
            weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic, playing_bpm=self._playing_bpm() or None,
            travel=True, gig=self._gig_ctx(),
        ):
            played_at = c.track.bpm * (c.tempo_path.rate_b or 1.0)
            if self._cap_path(target, from_bpm=played_at).blendable:
                return c.track
        return None

    def queue_text(self) -> str:
        if not self.cue_queue:
            return "The cue queue is empty."
        rows = []
        for i, e in enumerate(self.cue_queue, start=1):
            flag = " [NEEDS BRIDGE]" if e["status"] == "needs_bridge" else ""
            warn = f" [warning: {e['warning']}]" if e.get("warning") else ""
            rows.append(f"{i}. {e['title']} - {self._mode_text(e)}{flag}{warn}")
        return "\n".join(rows)

    def queue_remove(self, index: int) -> str:
        if not 1 <= index <= len(self.cue_queue):
            return f"No cue {index}; the queue has {len(self.cue_queue)}."
        entry = self.cue_queue.pop(index - 1)
        self.set_state.save()
        self.session_log.write("cue_removed", track=entry["title"], trigger="operator",
                               action=f"removed from position {index}")
        self.replan("cue removed")
        return f"Removed {entry['title']}."

    def queue_move(self, index: int, to: int) -> str:
        n = len(self.cue_queue)
        if not (1 <= index <= n and 1 <= to <= n):
            return f"Positions run 1 to {n}."
        entry = self.cue_queue.pop(index - 1)
        self.cue_queue.insert(to - 1, entry)
        self.set_state.save()
        self.session_log.write("cue_moved", track=entry["title"], trigger="operator",
                               action=f"moved {index} -> {to}")
        self.replan("cue moved")
        return f"Moved {entry['title']} to {to}."

    def _due_cue(self) -> dict | None:
        """The cue to play next, or None to let the selector choose.

        Queue order is never changed: an "after N" entry still waiting lets
        the entries behind it through, but one waiting on the operator's
        bridge choice holds everything behind it, and the selector fills the
        gap meanwhile rather than letting the room go quiet.
        """
        for entry in self.cue_queue:
            if entry["status"] == "needs_bridge":
                return None
            if entry["mode"] == "after" and entry["after"] > 0:
                continue
            return entry
        return None

    def _count_cue(self, cued_id: str) -> None:
        """A track was cued: every "after N" cue waits one track less."""
        changed = False
        for e in self.cue_queue:
            if e["mode"] == "after" and e["after"] > 0 and e["track_id"] != cued_id:
                e["after"] -= 1
                changed = True
        self.set_state.history.append(cued_id)
        if changed or self.set_state.path is not None:
            self.set_state.save()

    def _play_now_entry(self, entry: dict) -> str:
        """Bring a "now" cue in at the next 4-bar point, through the Short band."""
        self._complete_handover()
        if self.engine.transition_active:
            entry["mode"] = "next"
            self.set_state.save()
            return "A transition is running; it plays straight after."
        self.abort_armed_transition()
        if self.has_cued_track() and (self._cued is None or
                                      self._cued.analysis.track_id != entry["track_id"]):
            self._cued = None
            self.engine.deck(self.cued_deck()).set_gain(0.0)
        if not self.has_cued_track() and not self.cue_next(origin="play now"):
            return "It could not be cued; it stays at the head of the queue."
        self._play_now = entry["track_id"]
        return "It comes in at the next 4-bar line."

    #: Play now lands on the next line of this many bars.
    PLAY_NOW_BARS: int = 4

    def _arm_play_now(self, live) -> None:
        track_id, self._play_now = self._play_now, None
        if self._cued is None or self._cued.analysis.track_id != track_id:
            return
        # origin "user": the supervisor's 40% placement floor exists to catch
        # automatic placement regressing, and exempts a human asking to go now.
        execute_at = self.arm_transition(origin="user", at_bars=self.PLAY_NOW_BARS)
        if execute_at is None:
            self.notify("[cue] play now could not be armed; it plays next instead")
            return
        # A filter swell on the outgoing deck over the beat before the line
        # masks the change of direction (SPEC §1 glue). It lands back on the
        # detent before the transition's own filter columns take over.
        beat = SAMPLE_RATE * 60.0 / max(self.engine.master_bpm or 120.0, 1.0)
        start = int(execute_at - 4 * beat)
        if start > self.engine.frames_played:
            for cmd in glue.filter_swell(self.live_deck, start, beat, beats=4.0,
                                         peak=0.45, origin="play now"):
                self.scheduler.submit(cmd)
        bars = self.bars_until(execute_at)
        self.session_log.write("play_now", track=self._cued.title, trigger="operator",
                               action=f"armed {bars:.1f} bars out, filter swell glue")
        self.notify(f"[cue] {self._cued.title} in {bars:.0f} bars")

    def _wait_for_cued_load(self, timeout_s: float) -> bool:
        """True once the idle deck holds the cued track. The engine applies a
        LoadTrack on its next block; a control thread can wait that long."""
        want = self._cued.analysis.track_id if self._cued is not None else None
        deadline = time.monotonic() + timeout_s
        while True:
            deck = self.engine.deck(self.cued_deck())
            if want is not None and deck.track is not None and deck.track.analysis.track_id == want:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def force_transition(self) -> str:
        """Blend now, on the next phrase boundary. The 'go' button."""
        self._complete_handover()
        if self.engine.transition_active:
            return "A transition is already running."
        if not self.has_cued_track():
            self._last_no_cue = None
            if not self.cue_next(origin="manual"):
                why = self._last_no_cue or "no compatible track could be cued"
                return f"Nothing to blend into: {why}."
            # The audio thread loads the track on its next block (~50 ms).
            # Wait for it rather than asking for `go` twice.
            if not self._wait_for_cued_load(GO_LOAD_WAIT_S):
                return f"Cued {self._cued.title}; it is still loading. Press go again in a moment."
        # origin "user", as play now: the supervisor's 40% placement floor is
        # for automatic placement, and refused this button at 30% of a track.
        execute_at = self.arm_transition(origin="user", at_next_phrase=True)
        if execute_at is None:
            return "Could not arm a transition; the supervisor rejected it."
        bars = self.bars_until(execute_at)
        title = self._cued.title if self._cued else "?"
        self.session_log.write(
            "forced_transition",
            track=title,
            trigger="manual override",
            action=f"armed at the next phrase, {bars:.0f} bars away",
        )
        return f"Blending into {title} in {bars:.0f} bars."

    #: "Harder" and "calmer" on the live deck, at full strength: high-band and
    #: mid-band gain for harder (+3.5 dB / +1.2 dB), high-band gain and a
    #: low-pass knob position for calmer. Absolute targets from neutral, so a
    #: repeated request does not stack.
    ENERGY_HIGH_LIFT: float = 0.5
    ENERGY_MID_LIFT: float = 0.15
    ENERGY_HIGH_CUT: float = 0.3
    ENERGY_LOWPASS: float = 0.35
    #: The move starts on the next beat and ramps in over this many bars, in
    #: this many steps: the Short band, audible long before the next track.
    ENERGY_RAMP_BARS: float = 2.0
    ENERGY_RAMP_STEPS: int = 4

    def energy_correction(
        self, direction: float, lead_bars: float = 0.0, origin: str = "operator",
    ) -> str | None:
        """Answer "harder" / "calmer" on the deck playing now, within bars.

        Re-cueing the next track is the long answer, and it can be a phrase
        or more away. This is the immediate one: a tempo-relative EQ and
        filter trajectory on the live deck. It lasts until the hand-over,
        which returns both decks to neutral. Inside a running blend the
        envelope owns these controls, and the incoming track *is* the
        change, so nothing is scheduled.
        """
        d = max(-1.0, min(1.0, float(direction)))
        # The closed loop may ask for neutral (0) to take a correction back;
        # an operator's "a little harder" of nothing is not a request.
        if (abs(d) < 0.05 and origin == "operator") or self.engine.transition_active:
            return None
        name = self.live_deck
        deck = self.engine.deck(name)
        if deck.track is None:
            return None
        if origin == "operator" and self.room is not None:
            self.room.operator(d)
        self.scheduler.cancel(self._energy_token)
        self._energy_token = token = CancelToken("energy")
        if d > 0:
            high, mid, pos = 1.0 + self.ENERGY_HIGH_LIFT * d, 1.0 + self.ENERGY_MID_LIFT * d, 0.0
        else:
            high, mid, pos = 1.0 - self.ENERGY_HIGH_CUT * -d, 1.0, -self.ENERGY_LOWPASS * -d
        h0, m0, p0 = deck.eq_high.target, deck.eq_mid.target, deck.filter_pos.target
        l0 = deck.eq_low.target
        low = None
        if origin != "operator":
            # The closed loop's correction is the same shape plus a level
            # trim across all three bands: a pushed fader wants trimming, not
            # a low-pass that dulls the record. It owns the low band too, so
            # putting drifted controls back covers a boosted or killed bass.
            trim = 10.0 ** (self.ROOM_TRIM_DB * d / 20.0)
            # Inside the supervisor's 0..2 band range, or the step is refused.
            low, mid, high = (round(min(2.0, v), 4) for v in (trim, mid * trim, high * trim))
        start, beat = glue.beat_grid(self.engine)
        if lead_bars > 0:
            # The Short band: on the next 4-bar line at least `lead_bars` out,
            # so the move lands on the music's own boundaries.
            ta = deck.track.analysis
            bar = phrase.bar_at_frame(ta, deck.position)
            line = (math.floor((bar + lead_bars) / 4.0) + 1) * 4
            start = self._engine_frame_at(
                deck, phrase.frame_at_bar(ta, line))
        steps = max(1, self.ENERGY_RAMP_STEPS)
        span = self.ENERGY_RAMP_BARS * 4 * beat
        if origin != "operator" and any(
            isinstance(c, StartTransition) and c.execute_at <= start + span + 4 * beat
            for c in self.scheduler.pending()
        ):
            # The loop's ramp would still be moving when an armed blend takes
            # the decks over. The blend is the bigger change; leave it be.
            return None
        queued = 0
        tag = "energy" if origin == "operator" else origin
        for i in range(steps):
            f = (i + 1) / steps
            at = int(round(start + span * i / steps))
            for cmd in (
                SetEQ(deck=name, mid=round(m0 + (mid - m0) * f, 4),
                      high=round(h0 + (high - h0) * f, 4),
                      low=None if low is None else round(l0 + (low - l0) * f, 4),
                      execute_at=at, origin=tag, token=token),
                SetFilter(deck=name, position=round(p0 + (pos - p0) * f, 4),
                          execute_at=at, origin=tag, token=token),
            ):
                if self.supervisor.validate(cmd) is None:
                    self.scheduler.submit(cmd)
                    queued += 1
        if self.room is not None:
            self.room.controls = (l0 if low is None else low, mid, high, pos)
        way = "harder" if d > 0 else ("calmer" if d < 0 else "neutral")
        self.session_log.write(
            "energy_correction",
            deck=name,
            trigger=f"{origin}: {way} ({d:+.2f})",
            action=(
                f"high x{high:.2f}, mid x{mid:.2f}, filter {pos:+.2f} over "
                f"{self.ENERGY_RAMP_BARS:g} bars from "
                + (f"the next 4-bar line {lead_bars:g}+ bars out" if lead_bars > 0
                   else "the next beat")
                + f"; {queued} command(s)"
            ),
        )
        return f"Pushing deck {name} {way} now."

    #: The closed loop's level trim at full correction, in dB either way.
    ROOM_TRIM_DB: float = 3.0
    #: A room_reading line every this many bars (about 15 s at 128 BPM).
    ROOM_LOG_BARS: int = 8
    #: The closed loop's corrections start on a 4-bar line at least this many
    #: bars out: past the Immediate band, inside the Short one.
    ROOM_LEAD_BARS: float = 2.0

    def _room_tick(self) -> None:
        """Measure the bars the room heard since the last tick, and answer a
        drop or a spike the playing track does not explain. Autopilot thread.

        Paused through a blend (the blend *is* the change), while the operator
        holds manual control, and while frozen: the loop never fights a
        person. Each correction goes through :meth:`energy_correction` in the
        Short band, and is a logged decision with its snapshot.
        """
        monitor = self.room
        if monitor is None:
            return
        paused = (self.engine.transition_active or self.manual_held or self.frozen
                  or self.mc)
        for reading, verdict in monitor.poll(self.live_deck, paused):
            self._room_bars += 1
            if self._room_bars >= self.ROOM_LOG_BARS:
                self._room_bars = 0
                self.session_log.write(
                    "room_reading", trigger="closed loop", action="measured",
                    bar=reading.bar, **monitor.state(),
                )
            if verdict is not None and verdict.direction is not None and monitor.operator_owns:
                if not self._room_deferred:
                    self._room_deferred = True
                    self.session_log.write(
                        "closed_loop_deferred", trigger=verdict.reason,
                        action="the operator has the EQ and filter; watching only",
                        bar=verdict.bar, deviation_db=round(verdict.deviation_db, 2),
                    )
                continue
            if verdict is None or verdict.direction is None:
                saturated = verdict is not None and verdict.status == "saturated"
                if saturated and not self._room_saturated:
                    self.session_log.write(
                        "closed_loop_saturated", trigger="closed loop",
                        action=verdict.reason, bar=verdict.bar,
                        deviation_db=round(verdict.deviation_db, 2),
                    )
                if verdict is not None:
                    self._room_saturated = saturated
                continue
            self._room_saturated = False
            reply = self.energy_correction(
                verdict.direction, lead_bars=self.ROOM_LEAD_BARS, origin="closed loop")
            self.session_log.decision(
                "closed_loop", self.engine.features.latest(),
                action=(f"correction level {verdict.direction:+.2f}"
                        + ("" if reply else " (nothing scheduled)")),
                trigger=verdict.reason, status=verdict.status, bar=verdict.bar,
                deviation_db=round(verdict.deviation_db, 2),
                direction=verdict.direction, heuristic=True,
                proxies=monitor.master.summary(),
            )

    def operator_touched(self, deck_name: str) -> None:
        """A hand on a deck's EQ or filter. Any control thread.

        On the live deck, those knobs are the operator's until the next
        hand-over: the closed loop keeps measuring and never writes them.
        """
        if self.room is not None and deck_name == self.live_deck:
            self.room.operator_touched()

    def cancel_transition(self, fade_beats: float = 1.0) -> str:
        """Back out of the blend in flight, or drop one armed but not started.

        A running blend is reverted in the engine over ``fade_beats``: the
        incoming deck fades out and stops and the outgoing one returns to
        unity. Anything still queued for the incoming deck (a stem swap, a
        loop) goes too, or it would fire into a deck that is no longer coming
        in. Clearing ``_transition_armed`` is what stops the autopilot reading
        the stopped deck as a finished hand-over.
        """
        if not self.engine.transition_active:
            dropped = self.abort_armed_transition()
            return (
                f"Dropped the armed transition ({dropped} command(s))."
                if dropped else "No transition to cancel."
            )
        incoming = self.cued_deck()
        dropped = self.scheduler.cancel_matching(
            lambda c: getattr(c, "deck", None) == incoming
            or isinstance(c, (StartTransition, SwapStems, SetStems))
        )
        fade = int(round(
            fade_beats * SAMPLE_RATE * 60.0 / (self.engine.master_bpm or 120.0)
        ))
        self.engine.submit(CancelTransition(fade_frames=fade, origin="operator"))
        self._transition_armed = False
        self._cued = None
        self.hold_extra_bars = 0
        if self._cue_decision is not None:
            self.session_log.outcome(
                self._cue_decision,
                self.engine.features.latest(),
                trigger="transition cancelled",
                action=f"deck {incoming} faded out over {fade_beats:g} beat(s)",
            )
            self._cue_decision = None
        self.session_log.write(
            "transition_cancelled",
            trigger="operator cancel",
            action=(
                f"deck {incoming} fades out over {fade_beats:g} beat(s); "
                f"{len(dropped)} queued command(s) withdrawn"
            ),
        )
        return f"Cancelled: back to deck {self.live_deck}, deck {incoming} fading out."

    def set_cue(self, deck_name: str | None) -> str:
        """Route a deck to the pre-listen output."""
        if self.engine.cue_mode == "none":
            return (
                "No cue output configured. Start with --cue-device <n> or "
                "--cue-channels 3,4."
            )
        if deck_name is not None and deck_name not in ("a", "b"):
            return f"Unknown deck {deck_name!r}."
        self.engine.cue_deck = deck_name
        if deck_name is None:
            return "Cue off."
        title = self.engine.deck_state(deck_name).title or "nothing loaded"
        return f"Cue: deck {deck_name} ({title}) on {self.engine.cue_mode}."

    @property
    def tempo_mode(self) -> str:
        """Phase 7c: ``hold`` (the clock locked), ``curve`` (a target moving
        over time), ``home`` (a target the journey steers toward), else
        ``ride`` -- the clock glides to each track's own tempo."""
        if self.master_tempo_locked:
            return "hold"
        if self.tempo_curve is not None:
            return "curve"
        return "home" if self.tempo_target is not None else "ride"

    def _advance_tempo_curve(self) -> None:
        """Move the tempo target along its curve. Control thread, each tick.

        Linear in BPM against the engine's own clock, rounded to a tenth, so the
        journey re-plans as the target moves; at the end the curve becomes a
        plain home target at its last BPM.
        """
        curve = self.tempo_curve
        if curve is None:
            return
        start_bpm, end_bpm, start, frames = curve
        k = min(1.0, max(0.0, (self.engine.frames_played - start) / max(1, frames)))
        self.tempo_target = round(start_bpm + (end_bpm - start_bpm) * k, 1)
        if k >= 1.0:
            self.tempo_curve = None
            self.session_log.write("tempo_curve", trigger="curve finished",
                                   action=f"holding the target at {end_bpm:.1f} BPM")

    def set_master_tempo_lock(self, on: bool) -> str:
        """Hold the beat clock still, or let it follow each track's own tempo.

        Off by default. On, the set runs at a fixed tempo and every track is
        matched back to it -- which is what the tempo glide exists to end, so
        this is an operator's deliberate choice and never a default.
        """
        self.master_tempo_locked = bool(on)
        if not on:
            return (
                f"Master BPM unlocked: the clock will glide to each track's "
                f"own tempo over {config.MASTER_GLIDE_BARS} bars."
            )
        # Locking mid-glide would leave the steps in flight to finish the move
        # the operator just asked to stop.
        self._drop_unlanded_ride()
        return (
            f"Master BPM locked at {self.engine.master_bpm:.1f}. Every track "
            f"will be matched to it, within +-{config.MAX_STRETCH_RATIO:.0%}."
        )

    def set_key_lock(self, deck_name: str, on: bool) -> str:
        """Key lock for one deck: original pitch at any tempo, or resampling."""
        if deck_name not in ("a", "b"):
            return f"Unknown deck {deck_name!r}."
        outcome = self.engine.set_key_lock(deck_name, on)
        self.session_log.write(
            "key_lock",
            trigger="manual override",
            action=f"deck {deck_name} {'on' if on else 'off'}: {outcome}",
        )
        label = f"Deck {deck_name.upper()} key lock"
        return {
            "off": f"{label} off: resampling, pitch follows tempo.",
            "on": f"{label} on.",
            "stretching": f"{label} on: stretching now, original pitch in a few seconds.",
            "out of range": f"{label} on, but this tempo change is past the stretch limit, so it resamples.",
            "unavailable": f"{label} on, but time-stretch is disabled (TIME_STRETCH_ENABLED=0).",
        }.get(outcome, f"{label}: {outcome}.")

    def set_filter(
        self, deck_name: str, position: float, resonance: float | None = None
    ) -> str:
        """Turn one deck's filter knob: -1 low-pass, 0 open, 1 high-pass."""
        from djai.commands import SetFilter
        from djai.deck import FILTER_DETENT, filter_cutoff_hz

        if deck_name not in ("a", "b"):
            return f"Unknown deck {deck_name!r}."
        # Written so NaN fails too.
        if not -1.0 <= position <= 1.0:
            return "Refused: the filter runs from -1 (low-pass) through 0 (off) to 1 (high-pass)."
        if resonance is not None and not 0.0 <= resonance <= 1.0:
            return "Refused: filter resonance runs from 0 to 1."
        self.scheduler.submit(
            SetFilter(
                deck=deck_name, position=position, resonance=resonance,
                origin="manual:filter",
            )
        )
        detail = f"position {position:+.2f}"
        if resonance is not None:
            detail += f", resonance {resonance:.2f}"
        self.session_log.write(
            "filter", trigger="manual override", action=f"deck {deck_name} {detail}"
        )
        self.operator_touched(deck_name)
        if abs(position) <= FILTER_DETENT:
            return f"Deck {deck_name.upper()} filter off."
        kind = "low-pass" if position < 0 else "high-pass"
        return (
            f"Deck {deck_name.upper()} filter: {kind} at "
            f"{filter_cutoff_hz(position):.0f} Hz."
        )

    # --- performance controls -------------------------------------------------
    #
    # Loops, rolls, beat jumps, the pitch fader, sync and quantize. The same
    # methods back the REPL and the web UI. Every one of them:
    #   * refuses, and logs, on a deck that is part of a running transition --
    #     the crossfade is driving that deck against a fixed length;
    #   * otherwise takes manual control: automation is held (HELD / RESUME);
    #   * resolves every position from the beat grid here, so the audio thread
    #     only assigns, and with quantize on waits for the next beat line.
    # Loops are slip loops: leaving one resumes where straight playback would
    # be, which keeps phase and bar alignment to the master clock for any
    # length.

    #: Loop-roll sizes, in bars: 1/8 to 4.
    ROLL_BARS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
    #: Beat-jump sizes, in bars, either direction.
    JUMP_BARS: tuple[int, ...] = (1, 4, 8, 16)
    #: Pitch fader range, percent either side of native tempo.
    MAX_PITCH_PERCENT: float = 8.0
    #: Loop lengths a manual loop may take, in beats.
    MIN_LOOP_BEATS: float = 0.5
    MAX_LOOP_BEATS: float = 64.0

    def _perform(self, deck_name: str, action: str):
        """Common gate. ``(deck, None)``, or ``(None, refusal)``."""
        if deck_name not in ("a", "b"):
            return None, f"Refused: unknown deck {deck_name!r}."
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return None, f"Refused: deck {deck_name.upper()} is empty."
        if self.engine.deck_in_transition(deck_name):
            self.session_log.write(
                "manual_refused", deck=deck_name, trigger=action,
                action="refused: the deck is mid-transition",
            )
            self.notify(f"[{action}] refused - deck {deck_name.upper()} is mid-transition")
            return None, f"Refused: deck {deck_name.upper()} is mid-transition."
        return deck, None

    def _take_manual(self, deck_name: str, action: str, detail: str) -> None:
        """Hold the automation and log the gesture."""
        if not self.frozen:
            self.freeze(True)
        self.manual_held = True
        self.operator_touched(deck_name)
        self.session_log.write(
            "manual_control", deck=deck_name, trigger=action, action=detail,
            quantized=self.quantize,
        )

    def _submit_manual(self, cmd) -> str | None:
        """Validate and schedule. A refusal message, or None."""
        rejection = self.supervisor.validate(cmd)
        if rejection is not None:
            return f"Refused: {rejection.reason}."
        self.scheduler.submit(cmd)
        return None

    @staticmethod
    def _frames_per_beat(deck) -> float:
        return deck.track.analysis.beat_period * SAMPLE_RATE

    def _next_beat(self, deck) -> tuple[float, int]:
        """``(deck frame, engine frame)`` of the next beat line.

        The playhead and "now" when quantize is off or the deck is stopped.
        """
        if not self.quantize or not deck.playing:
            return float(deck.position), IMMEDIATE
        analysis = deck.track.analysis
        beat = math.floor(phrase.beat_at_frame(analysis, deck.position)) + 1
        frame = phrase.frame_at_beat(analysis, beat)
        return frame, self._engine_frame_at(deck, frame
        )

    def _beat_line_at_or_before(self, deck, frame: float) -> float:
        analysis = deck.track.analysis
        return phrase.frame_at_beat(
            analysis, math.floor(phrase.beat_at_frame(analysis, frame) + 1e-9)
        )

    def set_quantize(self, on: bool) -> str:
        """Quantize on or off. Not a deck gesture, so it holds nothing."""
        self.quantize = bool(on)
        self.session_log.write(
            "quantize", trigger=f"quantize {'on' if on else 'off'}",
            action="manual gestures snap to the beat grid" if on else "manual gestures act immediately",
        )
        return f"Quantize {'on' if on else 'off'}."

    def loop_in(self, deck_name: str) -> str:
        deck, refused = self._perform(deck_name, "loop in")
        if refused:
            return refused
        position = float(deck.position)
        if self.quantize:
            analysis = deck.track.analysis
            position = phrase.frame_at_beat(
                analysis, round(phrase.beat_at_frame(analysis, position))
            )
        self._loop_in[deck_name] = position
        self._take_manual(deck_name, "loop in", f"loop in at {position / SAMPLE_RATE:.3f}s")
        return f"Deck {deck_name.upper()} loop in at {position / SAMPLE_RATE:.2f}s."

    def loop_out(self, deck_name: str) -> str:
        deck, refused = self._perform(deck_name, "loop out")
        if refused:
            return refused
        start = self._loop_in.get(deck_name)
        if start is None:
            return f"Refused: set loop in on deck {deck_name.upper()} first."
        fpb = self._frames_per_beat(deck)
        beats = (float(deck.position) - start) / fpb
        if self.quantize:
            beats = round(beats)
        if not self.MIN_LOOP_BEATS <= beats <= self.MAX_LOOP_BEATS:
            return (
                f"Refused: a {beats:g}-beat loop is outside "
                f"{self.MIN_LOOP_BEATS:g}-{self.MAX_LOOP_BEATS:g} beats."
            )
        refused = self._submit_manual(SetLoop(
            deck=deck_name, start_frame=start, length_frames=beats * fpb,
            origin="manual:loop",
        ))
        if refused:
            return refused
        self._loop_in.pop(deck_name, None)
        self._take_manual(deck_name, "loop out", f"{beats:g}-beat loop")
        return f"Deck {deck_name.upper()} looping {beats:g} beats."

    def auto_loop(self, deck_name: str, beats: float) -> str:
        deck, refused = self._perform(deck_name, "loop")
        if refused:
            return refused
        if not self.MIN_LOOP_BEATS <= beats <= self.MAX_LOOP_BEATS:
            return (
                f"Refused: a {beats:g}-beat loop is outside "
                f"{self.MIN_LOOP_BEATS:g}-{self.MAX_LOOP_BEATS:g} beats."
            )
        start, execute_at = self._next_beat(deck)
        if execute_at == IMMEDIATE and self.quantize:
            start = self._beat_line_at_or_before(deck, start)
        refused = self._submit_manual(SetLoop(
            deck=deck_name, start_frame=start,
            length_frames=beats * self._frames_per_beat(deck),
            execute_at=execute_at, origin="manual:loop",
        ))
        if refused:
            return refused
        self._take_manual(deck_name, "loop", f"{beats:g}-beat loop")
        when = "on the next beat" if execute_at != IMMEDIATE else "now"
        return f"Deck {deck_name.upper()} loops {beats:g} beats {when}."

    def loop_resize(self, deck_name: str, factor: float) -> str:
        deck, refused = self._perform(deck_name, "loop resize")
        if refused:
            return refused
        if not deck.loop_active:
            return f"Refused: deck {deck_name.upper()} is not looping."
        start, length = deck.loop_region
        fpb = self._frames_per_beat(deck)
        beats = length * factor / fpb
        if not self.MIN_LOOP_BEATS - 1e-9 <= beats <= self.MAX_LOOP_BEATS + 1e-9:
            return f"Refused: a {beats:g}-beat loop is outside the loop range."
        # The start stays put: halving moves the end, as on a CDJ, and the
        # slip position keeps running throughout.
        refused = self._submit_manual(SetLoop(
            deck=deck_name, start_frame=start, length_frames=length * factor,
            origin="manual:loop",
        ))
        if refused:
            return refused
        word = "halved" if factor < 1 else "doubled"
        self._take_manual(deck_name, f"loop {word}", f"{beats:g} beats")
        return f"Deck {deck_name.upper()} loop {word}: {beats:g} beats."

    def loop_exit(self, deck_name: str) -> str:
        deck, refused = self._perform(deck_name, "loop exit")
        if refused:
            return refused
        if not deck.loop_active:
            return f"Deck {deck_name.upper()} is not looping."
        _frame, execute_at = self._next_beat(deck)
        refused = self._submit_manual(ExitLoop(
            deck=deck_name, execute_at=execute_at, origin="manual:loop",
        ))
        if refused:
            return refused
        self._take_manual(deck_name, "loop exit", "slip exit, phase kept")
        return f"Deck {deck_name.upper()} leaves its loop, in phase."

    def roll(self, deck_name: str, bars: float) -> str:
        deck, refused = self._perform(deck_name, "roll")
        if refused:
            return refused
        if not any(abs(bars - b) < 1e-9 for b in self.ROLL_BARS):
            return "Refused: a roll is 1/8, 1/4, 1/2, 1, 2 or 4 bars."
        # From the beat line just passed, so the roll repeats what was playing.
        start = (
            self._beat_line_at_or_before(deck, float(deck.position))
            if self.quantize else float(deck.position)
        )
        refused = self._submit_manual(SetLoop(
            deck=deck_name, start_frame=max(0.0, start),
            length_frames=bars * 4 * self._frames_per_beat(deck),
            origin="manual:roll",
        ))
        if refused:
            return refused
        self._take_manual(deck_name, "roll", f"{bars:g}-bar roll")
        return f"Deck {deck_name.upper()} rolling {_bars_text(bars)}."

    def roll_off(self, deck_name: str) -> str:
        deck, refused = self._perform(deck_name, "roll off")
        if refused:
            return refused
        if not deck.loop_active:
            return f"Deck {deck_name.upper()} is not rolling."
        # A slip exit is in phase whenever it happens, so a roll lets go at once.
        refused = self._submit_manual(ExitLoop(deck=deck_name, origin="manual:roll"))
        if refused:
            return refused
        self._take_manual(deck_name, "roll off", "slip exit, phase kept")
        return f"Deck {deck_name.upper()} roll released, in phase."

    #: A section is extended by at most this many phrases (djai-perform P3).
    EXTEND_MAX_PHRASES: int = 4

    def section_at(self, deck_name: str, bar: float | None = None) -> dict | None:
        """The labelled section a deck's playhead (or ``bar``) is in, or None."""
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return None
        a = deck.track.analysis
        at = phrase.bar_at_frame(a, deck.position) if bar is None else float(bar)
        return next((s for s in a.sections
                     if float(s["start_bar"]) <= at < float(s["end_bar"])), None)

    def extend_section(self, deck_name: str, phrases: int, section: dict | None = None,
                       origin: str = "autopilot", reason: str = "") -> str:
        """Play a section's last phrase ``phrases`` more times, on the grid.

        djai-perform Phase 3. When the playhead reaches the section's end
        bar it jumps back one phrase -- :data:`phrase.ENTRY_PHRASE_BARS` bars,
        or the whole section if shorter -- ``phrases`` times. Whole bars keep
        the beat's phase; the deck's own jump crossfade covers each seam. An
        intro, a breakdown or an outro then lasts 1-4 phrases longer, and the
        rest of the track follows as written.

        Refused while a transition is armed or playing (it is timed on this
        deck's timeline) and when the section's end is under a beat away.
        While the jumps are pending the autopilot arms nothing.
        """
        deck = self.engine.deck(deck_name)
        if deck.track is None or not deck.playing:
            return f"Refused: deck {deck_name.upper()} is not playing."
        if not 1 <= int(phrases) <= self.EXTEND_MAX_PHRASES:
            return f"Refused: a section is extended by 1 to {self.EXTEND_MAX_PHRASES} phrases."
        if self._transition_armed or self.engine.transition_active:
            return "Refused: a transition is armed on this deck's timeline."
        a = deck.track.analysis
        section = section or self.section_at(deck_name)
        if section is None:
            return "Refused: no labelled section here to extend."
        start, end = float(section["start_bar"]), float(section["end_bar"])
        span = int(min(phrase.ENTRY_PHRASE_BARS, end - start))
        if span < 1:
            return "Refused: the section is under a bar long."
        # A sung line played again is a CD skipping, however clean the seam:
        # the room heard Animals' and Turn All the Lights On's breakdowns jump
        # back 8 bars mid-verse (2026-11-26). DJs loop what has no voice.
        if a.has_vocals_between(end - span, end):
            return f"Refused: its last {span} bars are sung; played again they sound like a skip."
        end_frame = float(phrase.frame_at_bar(a, end))
        back = end_frame - float(phrase.frame_at_bar(a, end - span))
        if end_frame - float(deck.position) < a.beat_period * SAMPLE_RATE:
            return "Refused: the section ends in under a beat."
        first = self._engine_frame_at(deck, end_frame)
        # ponytail: repeats are timed at today's rate; a ride step inside the
        # extension lands the later jumps a few ms off. Time each from the
        # previous jump's actual frame if that ever matters.
        per = back / max(1e-6, float(deck.rate))
        for k in range(int(phrases)):
            refused = self.supervisor.validate(BeatJump(
                deck=deck_name, frames=-back, execute_at=int(round(first + k * per)),
                origin=f"{origin}:extend"))
            if refused is not None:
                return f"Refused: {refused.reason}"
        for k in range(int(phrases)):
            self.scheduler.submit(BeatJump(
                deck=deck_name, frames=-back, execute_at=int(round(first + k * per)),
                origin=f"{origin}:extend"))
        self._extending_until = int(round(first + (int(phrases) - 1) * per)) + self.engine.blocksize
        what = (f"{section['label']} (bars {start:.0f}-{end:.0f}) extended by {int(phrases)} "
                f"phrase(s): its last {span} bars again from bar {end:.0f}")
        self.session_log.write("section_extended", deck=deck_name, trigger=origin,
                               action=what, reason=reason or origin, phrases=int(phrases),
                               span_bars=span, end_bar=end)
        return what.capitalize() + "."

    def beat_jump(self, deck_name: str, bars: int) -> str:
        deck, refused = self._perform(deck_name, "beat jump")
        if refused:
            return refused
        if abs(int(bars)) not in self.JUMP_BARS or int(bars) != bars:
            return "Refused: a beat jump is 1, 4, 8 or 16 bars, forward or back."
        frames = int(bars) * 4 * self._frames_per_beat(deck)
        _frame, execute_at = self._next_beat(deck)
        refused = self._submit_manual(BeatJump(
            deck=deck_name, frames=frames, execute_at=execute_at, origin="manual:jump",
        ))
        if refused:
            return refused
        self._take_manual(deck_name, "beat jump", f"{int(bars):+d} bars")
        when = "on the next beat" if execute_at != IMMEDIATE else "now"
        return f"Deck {deck_name.upper()} jumps {int(bars):+d} bars {when}."

    def seek(self, deck_name: str, seconds: float) -> str:
        """Needle search: the deck to ``seconds`` into its track, in whole bars.

        A beat jump of however many bars lands nearest the point, so the deck
        keeps its phase and its grid, and is crossfaded like any jump.
        """
        deck, refused = self._perform(deck_name, "seek")
        if refused:
            return refused
        if not math.isfinite(seconds):
            return "Refused: seek to a time in the track."
        a = deck.track.analysis
        frame, execute_at = self._next_beat(deck)
        bar_f = 4 * self._frames_per_beat(deck)
        bars = round(phrase.bar_at_frame(a, float(seconds) * SAMPLE_RATE)
                     - phrase.bar_at_frame(a, frame))
        # Inside the track, with a bar to spare at the end.
        last = a.duration_s * SAMPLE_RATE - bar_f
        bars = max(math.ceil(-frame / bar_f), min(bars, math.floor((last - frame) / bar_f)))
        if bars == 0:
            return f"Deck {deck_name.upper()} is already there."
        refused = self._submit_manual(BeatJump(
            deck=deck_name, frames=bars * bar_f, execute_at=execute_at, origin="manual:seek",
        ))
        if refused:
            return refused
        self._take_manual(deck_name, "seek", f"{bars:+d} bars")
        to = (frame + bars * bar_f) / SAMPLE_RATE
        return f"Deck {deck_name.upper()} to {int(to // 60)}:{int(to % 60):02d} ({bars:+d} bars)."

    def set_pitch(self, deck_name: str, percent: float) -> str:
        deck, refused = self._perform(deck_name, "pitch")
        if refused:
            return refused
        if not -self.MAX_PITCH_PERCENT <= percent <= self.MAX_PITCH_PERCENT:
            return f"Refused: the pitch fader runs +-{self.MAX_PITCH_PERCENT:g}%."
        rate = 1.0 + percent / 100.0
        refused = self._submit_manual(SetPitch(deck=deck_name, rate=rate, origin="manual:pitch"))
        if refused:
            return refused
        self._take_manual(deck_name, "pitch", f"{percent:+.2f}%")
        bpm = deck.track.analysis.bpm * rate
        return f"Deck {deck_name.upper()} pitch {percent:+.2f}% ({bpm:.1f} BPM)."

    def sync(self, deck_name: str) -> str:
        """Match this deck to the master clock: tempo, then phase."""
        deck, refused = self._perform(deck_name, "sync")
        if refused:
            return refused
        master_name = self.engine.master_deck
        if master_name == deck_name:
            return f"Refused: deck {deck_name.upper()} is the master; sync the other deck to it."
        master = self.engine.deck(master_name)
        if master.track is None or self.engine.master_bpm <= 0:
            return "Refused: there is no master tempo to sync to."
        analysis = deck.track.analysis
        rate = self.engine.master_bpm / analysis.bpm
        if abs(rate - 1.0) > self.MAX_PITCH_PERCENT / 100.0 + 1e-9:
            return (
                f"Refused: matching {self.engine.master_bpm:.1f} BPM needs "
                f"{(rate - 1) * 100:+.1f}%, past the pitch range."
            )
        # Phase from one consistent snapshot of both playheads.
        _frames, _beat, pos_a, pos_b = self.engine.clock
        master_pos = pos_a if master_name == "a" else pos_b
        own_pos = pos_a if deck_name == "a" else pos_b
        master_frac = phrase.beat_at_frame(master.track.analysis, master_pos) % 1.0
        own_frac = phrase.beat_at_frame(analysis, own_pos) % 1.0
        diff = master_frac - own_frac
        if diff > 0.5:
            diff -= 1.0
        elif diff <= -0.5:
            diff += 1.0
        shift = diff * self._frames_per_beat(deck)
        refused = self._submit_manual(SyncDeck(
            deck=deck_name, rate=rate, shift_frames=shift, origin="manual:sync",
        ))
        if refused:
            return refused
        self._take_manual(
            deck_name, "sync", f"rate {rate:.4f}, phase shifted {diff:+.3f} beats"
        )
        return (
            f"Deck {deck_name.upper()} synced to {self.engine.master_bpm:.1f} BPM "
            f"({(rate - 1) * 100:+.2f}%), phase moved {diff:+.2f} beats."
        )

    # --- track loading -------------------------------------------------------

    def analysis_for(self, deck_name: str) -> TrackAnalysis | None:
        track = self.engine.deck(deck_name).track
        return track.analysis if track else None

    # --- key-shift (Phase 7a step 8) ----------------------------------------------

    _shift_camelot = staticmethod(selector_mod.shift_camelot)

    def _key_shift_ok(self) -> bool:
        """Can the next track be key-shifted (7a step 8)? What tier 3 needs."""
        return bool(self.engine.ramps_available
                    and self.engine.deck(self.cued_deck()).key_lock)

    def _deck_camelot(self, deck_name: str) -> str | None:
        """The key a deck is sounding in: its track's, moved by any key-shift."""
        analysis = self.analysis_for(deck_name)
        if analysis is None:
            return None
        pitch = float(self.engine.deck(deck_name).pitch_scale)
        return self._shift_camelot(analysis.camelot, round(12 * math.log2(pitch)))

    def _keyed(self, deck_name: str) -> TrackAnalysis | None:
        """The live analysis as the selector should hear it: in the key the
        deck is actually playing, so the next pick follows a key-shift."""
        analysis = self.analysis_for(deck_name)
        key = self._deck_camelot(deck_name)
        if analysis is None or key == analysis.camelot:
            return analysis
        return dataclasses.replace(analysis, camelot=key)

    #: Relations a key-shift may aim for, best first.
    SHIFT_TARGETS = ("same", "relative", "adjacent")

    #: The widest key shift the operator may ask for, in semitones. Pro gear
    #: goes to +-12 (rekordbox KEY SHIFT); past two, a Rubber Band transpose of
    #: a full mix stops sounding like the record.
    KEY_SHIFT_MAX: int = 2

    def set_key_shift(self, words: str) -> str:
        """`key +1`, `key -2`, `key reset`: transpose the next incoming track.

        The CDJ's KEY SHIFT, applied where djai can apply it: to the incoming
        deck as its blend is armed, through the same render the automatic
        clash fix uses. The live deck keeps its key; re-keying it mid-track
        is a jump the room would hear.
        """
        arg = (words or "").strip().lower()
        if arg in ("", "?"):
            if self.key_shift_request is None:
                return "Key shift: automatic (a clash one semitone can fix is fixed)."
            return f"Key shift for the next track: {self.key_shift_request:+d} semitones."
        if arg in ("reset", "auto", "off", "0"):
            self.key_shift_request = None if arg != "0" else 0
            self.session_log.write("key_shift_request", trigger="operator", action=arg)
            return ("Key shift: automatic." if arg != "0"
                    else "Key shift: none for the next track, even on a clash.")
        try:
            semis = int(arg.removesuffix("st").strip())
        except ValueError:
            return "Say `key +1`, `key -1`, `key 0` or `key reset`."
        if abs(semis) > self.KEY_SHIFT_MAX:
            return f"Key shift is limited to +-{self.KEY_SHIFT_MAX} semitones."
        idle = "b" if self.live_deck == "a" else "a"
        if not self.engine.ramps_available:
            return "Key shift needs the keylock extra (pylibrb); it is not installed."
        if not self.engine.deck(idle).key_lock:
            return f"Key shift needs key lock on deck {idle.upper()} (`keylock {idle} on`)."
        self.key_shift_request = semis
        self.session_log.write("key_shift_request", trigger="operator",
                               action=f"{semis:+d} semitones on the next incoming track")
        return f"The next track comes in {semis:+d} semitone{'s' if abs(semis) != 1 else ''}."

    def _plan_key_shift(self, incoming: TrackAnalysis, idle_name: str) -> float:
        """The pitch ratio that turns a key clash into a match, or 1.0.

        Only on a key-locked incoming deck (D5: with key lock off the key is
        already moved by the tempo match) and where the keylock extra can
        render it. +-1 semitone, whichever gives the better relation. An
        operator's `key` request replaces the rule for one track.
        """
        if not self.engine.deck(idle_name).key_lock or not self.engine.ramps_available:
            return 1.0
        if self.key_shift_request is not None:
            semis, self.key_shift_request = self.key_shift_request, None
            return 2.0 ** (semis / 12.0)
        if not config.KEY_SHIFT_ENABLED:
            return 1.0
        live_key = self._deck_camelot(self.live_deck)
        if selector_mod.key_relation(live_key, incoming.camelot) != "clash":
            return 1.0
        best = None
        tries = (1, -1)
        if incoming.track_id in self._keyshift_two_ok():
            # djai-perform 5.5: +-2 where the vocals round-trip check passed
            # (eval/keyshift_check.py); +-1 still wins a tie.
            tries = (1, -1, 2, -2)
        for semis in tries:
            rel = selector_mod.key_relation(live_key, self._shift_camelot(incoming.camelot, semis))
            if rel in self.SHIFT_TARGETS:
                rank = self.SHIFT_TARGETS.index(rel)
                if best is None or rank < best[0]:
                    best = (rank, semis)
        return 1.0 if best is None else 2.0 ** (best[1] / 12.0)

    def _keyshift_two_ok(self) -> set:
        """Tracks whose vocals passed the +-2 semitone check (5.5)."""
        if not config.KEY_SHIFT_TIER2:
            return set()
        if getattr(self, "_two_ok", None) is None:
            try:
                data = json.loads((self.cache_dir / "keyshift" / "two_ok.json").read_text(
                    encoding="utf-8"))
                self._two_ok = set(data.get("two_ok") or [])
            except (OSError, ValueError):
                self._two_ok = set()
        return self._two_ok

    def _playing_bpm(self) -> float:
        """The tempo the mix is actually running at, ridden and stretched."""
        playing = self.engine.master_bpm
        if playing > 0:
            return playing
        live = self.engine.deck(self.live_deck)
        if live.track is None:
            return 0.0
        return live.track.analysis.bpm * max(live.rate, 1e-6)

    def tempo_path_to(self, incoming: TrackAnalysis) -> Any:
        """How the mix gets from what is playing to this track.

        Measured against the master clock rather than the playing track's
        printed tempo, so a deck that has already been ridden is where the
        next path starts from.
        """
        playing = self._playing_bpm()
        return selector_tempo_path(playing, incoming.bpm, travel=self._travelling(incoming))

    def _travelling(self, incoming: TrackAnalysis) -> bool:
        """Is this hand-over meant to move the set's tempo, or hold it?

        Only when a target is set and the set has not arrived. A travelling
        path lets the new track keep its own tempo and rides the playing deck
        to meet it; holding does the opposite, which is what a set with no
        destination wants. The condition is deliberately the same one
        :meth:`cue_next` plans under, so the path the candidate was chosen
        with is the path the transition is armed with.
        """
        if self.tempo_target is None:
            return False
        playing = self.engine.master_bpm
        if playing <= 0:
            return False
        return abs(playing - self.tempo_target) >= 0.5

    def _schedule_tempo_ride(self, path: Any) -> None:
        """Walk the playing deck toward the incoming tempo, a step per bar line.

        Scheduled commands on the control thread -- the same pitch fader an
        operator has, moved in small steps over `path.bars` bars. Nothing in
        the audio callback changes, and the ride is over before the transition
        it was planned for begins.
        """
        live = self.engine.deck(self.live_deck)
        if live.track is None or not path.ride_percent:
            return
        # A glide still walking this deck back to its own tempo would interleave
        # with the ride (a cue or play-now within 16 bars of a hand-over): the
        # ride starts from where the deck is, and the glide's steps go.
        stale = self.scheduler.cancel_matching(
            lambda cmd: getattr(cmd, "origin", "") == "master_glide"
            and getattr(cmd, "deck", None) == self.live_deck
        )
        if stale:
            gone = {(c.execute_at, c.rate) for c in stale}
            self._ride_steps = [s for s in self._ride_steps if s not in gone]
        analysis = live.track.analysis
        # A ride still moving when the blend starts would pitch this deck while
        # the incoming one is held at the rate it was armed with: the two would
        # walk apart mid-transition. So it is cut to fit the time left before
        # mix-out, with a phrase to spare, and skipped when there is no room.
        seconds = self._seconds_to_mix_out(live)
        # Measured at the fastest this deck will be running, not the slowest:
        # a ride that speeds it up brings its mix-out forward, and an estimate
        # made at today's rate leaves the last steps stranded past the blend.
        playing_bpm = analysis.bpm * max(live.rate, 1e-6)
        ridden_bpm = playing_bpm * (1.0 + max(path.ride_percent, 0.0))
        room_bars = seconds * playing_bpm / 60.0 / 4.0 * (
            playing_bpm / ridden_bpm
        ) - RIDE_MARGIN_BARS
        bars = min(float(path.bars), room_bars)
        if bars < 2.0:
            self.session_log.write(
                "tempo_ride",
                deck=self.live_deck,
                track=analysis.title,
                trigger=path.describe(),
                action=(
                    f"not ridden: only {max(room_bars, 0.0):.1f} bar(s) before "
                    "mix-out, the deck stays where it is"
                ),
            )
            return
        start_bar = math.floor(phrase.bar_at_frame(analysis, live.position)) + 1
        steps = max(2, min(8, int(bars // 2) or 2))
        base = float(live.rate)
        queued = 0
        ramp: list[tuple[int, float]] = []
        planned = [
            (phrase.frame_at_bar(analysis, start_bar + bars * i / steps),
             round(base * (1.0 + path.ride_percent * i / steps), 6))
            for i in range(1, steps + 1)
        ]
        for (frame, rate), at in zip(planned, self._step_times(live, planned)):
            cmd = SetPitch(
                deck=self.live_deck,
                rate=rate,
                execute_at=at,
                origin="tempo_ride",
                token=self._ride_token,
            )
            if self.supervisor.validate(cmd) is None:
                self.scheduler.submit(cmd)
                self._ride_steps.append((cmd.execute_at, cmd.rate))
                ramp.append((int(round(frame)), cmd.rate))
                queued += 1
        self._ride_deck = self.live_deck
        if ramp:
            # At original pitch where key lock allows: the steps rendered as one
            # ramp, and a whole-track copy at the rate the ride ends on.
            self.engine.request_ramp(self.live_deck, ramp)
            self.engine.request_final(self.live_deck, ramp[-1][1])
        self.session_log.write(
            "tempo_ride",
            deck=self.live_deck,
            track=analysis.title,
            trigger=f"{path.describe()}",
            action=(
                f"{queued} pitch step(s) over {bars:.0f} bars to "
                f"{base * (1.0 + path.ride_percent):.4f}x"
            ),
        )

    def _schedule_master_glide(self, deck_name: str) -> None:
        """Glide the beat clock to the deck's own BPM after a hand-over.

        The tempo lock this ends, in one line of arithmetic: an incoming track
        is matched to master before the blend, so its rate is
        ``master / native``; :meth:`Engine.hand_master_to` then adopts
        ``native * rate`` -- which is ``master`` again. The hand-over cannot
        move the clock, so without this the set stays at whatever tempo it
        opened at and every later track is stretched back to it for the night.

        So the glide walks the deck that is now the mix from the rate it was
        matched at back to 1.0 -- its own tempo -- one pitch step per bar line
        over :data:`config.MASTER_GLIDE_BARS`. The engine moves the clock with
        the master deck's fader, so the clock arrives with it, and the last
        step puts the deck back on its unstretched source.

        Scheduled commands on the control thread, like :meth:`_schedule_tempo_ride`
        it borrows from. Nothing in the audio callback changes.
        """
        if self.master_tempo_locked:
            return
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return
        analysis = deck.track.analysis
        base = float(deck.rate)
        if abs(base - 1.0) < config.STRETCH_DEADBAND:
            return  # already at its own tempo: nothing to glide
        # A glide still in flight is superseded, never interleaved with this one.
        stale = self.scheduler.cancel_matching(
            lambda cmd: getattr(cmd, "origin", "") == "master_glide"
        )
        if stale:
            gone = {(c.execute_at, c.rate) for c in stale}
            self._ride_steps = [s for s in self._ride_steps if s not in gone]
        bars = float(max(1, config.MASTER_GLIDE_BARS))
        # One step per bar, capped so a long glide does not flood the scheduler.
        steps = max(2, min(16, int(bars)))
        start_bar = math.floor(phrase.bar_at_frame(analysis, deck.position)) + 1
        if self.engine.ramps_available and deck.key_lock:
            # A bar later, so the ramp rendered at original pitch (about 1.1
            # bars of CPU, measured) is ready before the first step lands.
            start_bar += 1
        queued = 0
        ramp: list[tuple[int, float]] = []
        # Linear in rate, so each step is the same size: a glide that
        # accelerates is a glide the room can hear. The last lands exactly on
        # 1.0, so the source swap triggers.
        planned = [
            (phrase.frame_at_bar(analysis, start_bar + bars * i / steps),
             1.0 if i == steps else round(base + (1.0 - base) * i / steps, 6))
            for i in range(1, steps + 1)
        ]
        for (frame, rate), at in zip(planned, self._step_times(deck, planned)):
            cmd = SetPitch(
                deck=deck_name,
                rate=rate,
                execute_at=at,
                origin="master_glide",
                token=self._ride_token,
            )
            if self.supervisor.validate(cmd) is None:
                self.scheduler.submit(cmd)
                self._ride_steps.append((cmd.execute_at, cmd.rate))
                ramp.append((int(round(frame)), cmd.rate))
                queued += 1
        if not queued:
            return
        self._ride_deck = deck_name
        self.engine.request_ramp(deck_name, ramp)
        self.session_log.write(
            "master_glide",
            deck=deck_name,
            track=analysis.title,
            from_bpm=round(analysis.bpm * base, 2),
            to_bpm=round(analysis.bpm, 2),
            trigger="transition finished",
            action=(
                f"{queued} step(s) over {bars:.0f} bars from {base:.4f}x to "
                f"1.0000x; beat clock follows to {analysis.bpm:.1f} BPM"
            ),
        )

    def _follow_ride(self) -> None:
        """Move the beat clock along with a ride that has landed a step.

        The clock counts the master deck. A ride pitches that deck up without
        telling it, so the clock would fall behind the pulse it is supposed to
        be counting -- and the supervisor, seeing the deck run ahead of the
        clock, would spend the ride correcting it back down. Following each
        landed step keeps the two on the same side.

        Control thread, from the autopilot tick: two float writes and a pair of
        dropped baselines, the same work a grid correction already does.
        """
        if not self._ride_steps:
            return
        now = self.engine.frames_played
        landed: tuple[int, float] | None = None
        while self._ride_steps and self._ride_steps[0][0] <= now:
            landed = self._ride_steps.pop(0)
        if landed is None or self.engine.master_deck != self._ride_deck:
            return
        before = self.engine.master_bpm
        after = self.engine.hand_master_to(self._ride_deck, rate=landed[1])
        if abs(after - before) < 1e-6:
            return
        for name in ("a", "b"):
            self.supervisor.forget_baseline(name)
        self.session_log.write(
            "tempo_ride_step",
            deck=self._ride_deck,
            from_bpm=round(before, 2),
            to_bpm=round(after, 2),
            trigger="ride step landed",
            action=f"beat clock now {after:.1f} BPM",
        )

    def _drop_unlanded_ride(self) -> None:
        """Forget a ride once the deck it was riding is no longer the mix.

        Its remaining steps would pitch a deck that has stopped, and -- worse --
        :meth:`_follow_ride` would read them as tempo the clock should follow.
        """
        if not self._ride_steps:
            return
        # By token, not by origin: a master glide's steps are ride steps too,
        # and matching "tempo_ride" alone once left a glide running after the
        # operator locked the clock.
        self.scheduler.cancel(self._ride_token)
        self._ride_token = CancelToken("tempo")
        was_moving = bool(self._ride_steps)
        self._ride_steps.clear()
        self.engine.drop_ramp(self._ride_deck)
        if was_moving:
            # Stopped part-way: the deck holds this rate now, so give it a
            # whole-track copy at it rather than leaving it resampled.
            self.engine.request_final(
                self._ride_deck, float(self.engine.deck(self._ride_deck).rate)
            )

    def _planned_master_bpm(self) -> float:
        """Where the beat clock will be once a ride in flight has landed."""
        master = self.engine.master_bpm
        if not self._ride_steps or self.engine.master_deck != self._ride_deck:
            return master
        deck = self.engine.deck(self._ride_deck)
        if deck.track is None:
            return master
        return deck.track.analysis.bpm * self._ride_steps[-1][1]

    def _drop_late_ride_steps(self, blend_starts_at: int) -> None:
        """Cancel ride steps that would still be moving during the blend.

        The ride is planned to be over well before this -- see
        :data:`RIDE_MARGIN_BARS` -- so this is a fence, not a mechanism. If it
        ever fires it is worth reading about, because the transition was
        matched to a tempo the deck was not going to reach in time, and the
        supervisor has to take up the difference.
        """
        if not self._ride_steps:
            return
        late = [step for step in self._ride_steps if step[0] >= blend_starts_at]
        if not late:
            return
        cutoff = min(step[0] for step in late)
        dropped = self.scheduler.cancel_matching(
            lambda cmd: getattr(cmd, "origin", "") in ("tempo_ride", "master_glide")
            and getattr(cmd, "execute_at", 0) >= cutoff
        )
        self._ride_steps = [s for s in self._ride_steps if s[0] < blend_starts_at]
        glide = sorted(
            (c for c in dropped if getattr(c, "origin", "") == "master_glide"),
            key=lambda c: c.execute_at,
        )
        if glide:
            # A glide still walking the playing deck home when the next blend
            # starts (a short track, re-armed right after its hand-over). The
            # incoming deck was matched to where the glide ENDS, so the glide
            # is squeezed to land before the blend rather than cut short: a
            # pitch still moving under a blend is the drift the supervisor
            # then resyncs by force (found live in /qa, 2026-09-25).
            self._squeeze_glide(glide, blend_starts_at)
            return
        # The ramp was rendered for the steps just dropped: forget it, and
        # give the deck a whole-track copy at the rate it will now hold.
        held = self._ride_steps[-1][1] if self._ride_steps else float(
            self.engine.deck(self._ride_deck).rate
        )
        self.engine.drop_ramp(self._ride_deck)
        self.engine.request_final(self._ride_deck, held)
        self.session_log.write(
            "tempo_ride",
            deck=self._ride_deck,
            trigger="ride would still be moving when the blend starts",
            action=(
                f"{len(dropped)} step(s) dropped; the supervisor closes what "
                "is left"
            ),
        )

    def _squeeze_glide(self, glide: list, blend_starts_at: int) -> None:
        """Re-plan a glide's remaining steps to land before ``blend_starts_at``.

        Control thread. Same rates, same end, less time: at most one step per
        half second, the last a couple of blocks before the blend. With no
        room at all, one step goes straight to the end rate.
        """
        deck_name = glide[0].deck
        final = float(glide[-1].rate)
        block = self.engine.blocksize
        start = self.engine.frames_played + block
        if self._ride_steps:
            start = max(start, self._ride_steps[-1][0] + block)
        end = blend_starts_at - 2 * block
        base = self._ride_steps[-1][1] if self._ride_steps else float(
            self.engine.deck(deck_name).rate
        )
        room = max(0, end - start)
        n = max(1, min(len(glide), room // (SAMPLE_RATE // 2)))
        queued = 0
        for i in range(1, n + 1):
            rate = final if i == n else round(base + (final - base) * i / n, 6)
            at = start + (room * i) // n
            cmd = SetPitch(deck=deck_name, rate=rate, execute_at=int(at),
                           origin="master_glide", token=self._ride_token)
            if self.supervisor.validate(cmd) is None:
                self.scheduler.submit(cmd)
                self._ride_steps.append((cmd.execute_at, cmd.rate))
                queued += 1
        # The ramp was rendered for the old step frames (and is usually still
        # in flight: the squeeze follows the glide within a bar). Render one
        # for the new plan -- the kept early steps plus the squeezed ones --
        # or every remaining step plays resampled, off key lock (7a soak).
        deck = self.engine.deck(deck_name)
        now = self.engine.frames_played
        position, rate, ramp = float(deck.position), float(deck.rate), []
        for at, step_rate in (s for s in self._ride_steps if s[0] >= now):
            position += (at - now) * rate
            now, rate = at, step_rate
            ramp.append((int(round(position)), step_rate))
        if not (ramp and self.engine.request_ramp(deck_name, ramp)):
            self.engine.drop_ramp(deck_name)
        self.session_log.write(
            "master_glide",
            deck=deck_name,
            trigger="glide would still be moving when the blend starts",
            action=(
                f"{len(glide)} late step(s) re-planned as {queued} to reach "
                f"{final:.4f}x before the blend"
            ),
        )

    def _engine_frame_at(self, deck, target_deck_frame: float) -> int:
        """Engine frame at which ``deck``'s playhead reaches ``target_deck_frame``.

        :func:`phrase.deck_frame_to_engine_frame`, but walking the ride or
        glide steps still to land on the deck. Timed at its current rate, a
        deck armed at 1.045x that then glided home to 1.0 reached its blend
        2.2 s (1.16 bars) late -- past the incoming deck's one-bar anchor -- and
        the incoming entered 317 ms out of phase and was hard-resynced
        (Phase 7b soak; operator: fix now). The same as the plain mapping when
        no step is pending, or while the deck stops or reverses.
        """
        now = float(self.engine.frames_played)
        pending = sorted(s for s in self._ride_steps if s[0] > now)             if getattr(deck, "name", None) == self._ride_deck else []
        if not pending or deck.rate <= 0:
            return phrase.deck_frame_to_engine_frame(deck, now, target_deck_frame)
        position, rate = float(deck.position), float(deck.rate)
        for at, step_rate in pending:
            reach = position + (at - now) * rate
            if reach >= target_deck_frame:
                break
            position, now = reach, float(at)
            rate = float(step_rate) if step_rate > 0 else 1.0
        return int(round(now + (target_deck_frame - position) / rate))

    def _step_times(self, deck, planned) -> list[int]:
        """Engine frames at which ``planned`` ``(deck frame, rate)`` steps land.

        Each gap is walked at the rate the deck will be playing then, not the
        rate it has now: timed at the glide's start rate, a glide down from
        1.0155x fired its steps ever earlier -- 1,516 frames early by the
        seventh -- and a step past the deck's two-block grace left its ramp
        for a whole step (7a soak: 1.58 s off its rate).
        """
        def forwards(r) -> float:
            # A stopped or reversing deck (a brake, a backspin) is timed at
            # 1.0, as deck_frame_to_engine_frame does: walked backwards, a
            # step landed in the past (an action-fuzz click).
            r = float(r)
            return r if r > 0 else 1.0

        t = float(self.engine.frames_played)
        position, rate = float(deck.position), forwards(deck.rate)
        out = []
        for frame, step_rate in planned:
            t += (float(frame) - position) / rate
            out.append(int(round(t)))
            position, rate = float(frame), forwards(step_rate)
        return out

    def _beyond_stretch_range(self, incoming: TrackAnalysis) -> bool:
        """Is this track too far from the live tempo for any blend?

        Beyond the stretch range there is no rate that matches the decks, so
        the hand-over has to be a cut at the track's own tempo -- see
        :meth:`cue_next`'s last resort and :meth:`arm_transition`.
        """
        live = self.engine.deck(self.live_deck)
        if live.track is None or incoming.bpm <= 0:
            return False
        effective = live.track.analysis.bpm * max(live.rate, 1e-6)
        if effective <= 0:
            return False
        return abs(incoming.bpm - effective) / effective > config.MAX_STRETCH_RATIO

    def _rate_for(self, candidate: TrackAnalysis) -> float:
        """Resampling rate that puts ``candidate`` at the master tempo.

        Never further from 1.0 than :data:`config.MAX_STRETCH_RATIO`. Past that
        the stretcher refuses to make a key-locked copy, so the deck resamples
        the whole rate instead -- and a 120 BPM clock asked to play a 160 BPM
        track resamples it by 0.75, five semitones down. Matching is given up
        before pitch is: the track comes in at the nearest tempo the cap allows
        and the transition has to be one that does not need a long beatmatch.
        """
        master_bpm = self.engine.master_bpm
        if master_bpm <= 0 or candidate.bpm <= 0:
            return 1.0
        rate = master_bpm / candidate.bpm
        # Half or double time first: a 160 BPM track under a 120 clock counts
        # perfectly well at 80, and that lands inside the cap when 160 cannot.
        # Strictly inside the cap, not on it: the supervisor's check is
        # `abs(rate - 1.0) > MAX_RATE_DELTA` with no epsilon, and
        # `abs(1.08 - 1.0)` is 0.08000000000000007. Clamping to the limit
        # exactly produced a rate the supervisor then refused, which stalled
        # cueing altogether -- measured in the 20-track soak, where only 4 of
        # 20 tracks ever reached a deck.
        limit = config.MAX_STRETCH_RATIO * (1.0 - 1e-9)
        if abs(rate - 1.0) > limit:
            for folded in (rate * 2.0, rate / 2.0):
                if abs(folded - 1.0) <= limit:
                    return folded
        return float(min(1.0 + limit, max(1.0 - limit, rate)))

    def _load_or_refuse(self, analysis: TrackAnalysis, origin: str):
        """Decode a track, or say why not and remember it. Never raises.

        Control thread. Returns the loaded track, or None -- and a None is
        always accompanied by a log line naming the track and the reason, so a
        set that quietly stops choosing something has an explanation on disk.
        """
        try:
            loaded = load_track(analysis)
        except Exception as exc:
            self._unplayable.add(analysis.track_id)
            reason = f"{type(exc).__name__}: {exc}"
            self.session_log.write(
                "track_unplayable",
                track=analysis.title,
                path=str(analysis.path),
                trigger=origin,
                action=f"excluded for this session: {reason}",
            )
            self.notify(
                f"[{origin}] {analysis.title} will not decode and has been "
                f"set aside: {reason}"
            )
            log.error("could not load %s: %s", analysis.path, exc)
            return None
        # The deck's live stems, when the track has them (a second, at cue).
        return stems_mod.with_parts(loaded, self.cache_dir)

    def _set_aside(self, track: TrackAnalysis) -> str | None:
        """Refuse a track whose analysis failed; say so once. Never raises."""
        reason = an.unusable_reason(track)
        if reason is not None and track.track_id not in self._unplayable:
            self._unplayable.add(track.track_id)
            self.session_log.write("track_unplayable", track=track.title,
                                   path=str(track.path), trigger="analysis check",
                                   action=f"excluded for this session: {reason}")
            self.notify(f"[autopilot] {track.title} set aside: {reason}")
        return reason

    def _selectable(self) -> set[str]:
        """Track ids autonomous selection must not offer: played, broken, or
        ruled out by tonight's gig."""
        for track in self.crate:
            self._set_aside(track)
        return self.played | self._unplayable | self._gig_excluded()

    def _gig_excluded(self) -> set[str]:
        """Track ids tonight's gig rules out of the autonomous pick."""
        return self.gig.excluded(self.crate, self.tags) if self.gig is not None else set()

    def _gig_ctx(self) -> dict | None:
        """The selector's tags-and-gig context (djai.gig.score), or None when
        there are neither tags nor a gig and nothing is said about the floor."""
        reading = self.crowd_reading()
        if not self.tags and self.gig is None and not reading:
            return None
        effect = crowd_mod.effect(reading)
        must = set(self.gig.must) - self.played if self.gig is not None else set()
        minutes = float(getattr(self, "set_minutes", 0.0) or 0.0)
        urgency = self.played_minutes() / minutes if minutes > 0 else 0.0
        return {"tags": self.tags, "must": must, "urgency": min(1.0, urgency),
                "familiar": effect.familiar, "block": effect.block}

    def crowd_state(self) -> dict:
        """The floor reading for the state feed: what it is and how long it
        still steers. ``reading`` is "" when none is fresh."""
        reading = self.crowd_reading()
        left = (config.CROWD_FRESH_MINUTES - (self.played_minutes() - self.crowd_at_min)
                if reading else 0.0)
        return {"reading": reading, "minutes_left": round(max(0.0, left), 1)}

    def crowd_reading(self) -> str:
        """The operator's word on the floor while it is fresh, else ""."""
        if not self.crowd:
            return ""
        if self.played_minutes() - self.crowd_at_min > config.CROWD_FRESH_MINUTES:
            return ""
        return self.crowd

    def start_first_track(
        self, energy_direction: float = 0.0, track: TrackAnalysis | None = None,
    ) -> bool:
        """Decode and start the opening track on deck A.

        ``track`` is the operator's choice (a song asked for while both decks
        are empty); without one the selector picks.
        """
        loaded = None
        if track is not None:
            first = selector_mod.Candidate(
                track=track, score=0.0, bpm_delta_pct=0.0, key_relation="unknown",
                energy_delta=0.0, penalties=("operator request",),
            )
            loaded = self._load_or_refuse(track, "cue")
            if loaded is None:
                return False
        # Walk down the ranking rather than dying on the first pick: an
        # unreadable opening track used to raise out of here and the set never
        # started at all.
        for _ in range(0 if track is not None else (len(self.crate) or 1)):
            first = select_next(
                self.crate, None, self._selectable(), energy_direction,
                set_phase=self._phase_arg(), history=self.history, seed=self.set_seed, gig=self._gig_ctx(),
            )
            opener = self.set_plan.slots[0].track if self.set_plan and self.set_plan.slots else None
            if opener is not None and opener.track_id not in self._selectable():
                first = selector_mod.Candidate(
                    track=opener, score=0.0, bpm_delta_pct=0.0, key_relation="unknown",
                    energy_delta=0.0, penalties=("set plan opener",),
                )
            if first is None:
                break
            loaded = self._load_or_refuse(first.track, "autopilot")
            if loaded is not None:
                break
        if first is None or loaded is None:
            print("No playable tracks in the cache. Run "
                  "`python -m djai analyze <folder>` first.")
            return False
        start_frame = int(first.track.first_downbeat * SAMPLE_RATE)
        self.engine.submit(
            LoadTrack(
                deck="a",
                track=loaded,
                start_frame=start_frame,
                rate=1.0,
                master=True,
                origin="autopilot",
            )
        )
        self.engine.deck_a.gain.jump(0.0)
        self.engine.deck_a.set_gain(1.0)
        self.live_deck = "a"
        # Kept because the deck itself cannot be asked yet: a LoadTrack is
        # applied by the audio thread on its next callback, so reading
        # deck_a.track back here is a race that returns None.
        # Held only until the safety net has taken its own copy of the audio.
        # Releasing it there is not enough on its own -- a session that never
        # arms a fallback kept a whole decoded track pinned for the night --
        # so `_release_first_track` drops it once deck A is actually playing it.
        self._first_track = loaded
        self.played.add(first.track.track_id)
        self.history.append(first.track)
        self.set_state.history.append(first.track.track_id)
        self.set_state.save()
        self.session_log.write(
            "track_started",
            deck="a",
            track=first.track.title,
            bpm=first.track.bpm,
            camelot=first.track.camelot,
            trigger="session start" if track is None else "operator request",
            action="loaded and playing",
        )
        self.replan(f"opened on {first.track.title}")
        if track is None:
            # An operator request answers through its own reply instead.
            print(self._now_playing_text(first.track))
        return True

    @staticmethod
    def _now_playing_text(track: TrackAnalysis) -> str:
        return (f"Now playing: {track.title}  {track.bpm:.1f} BPM  "
                f"{track.camelot} ({track.key_name})")

    def _decks_empty(self) -> bool:
        """Both decks EMPTY and no opener on its way: an idle start."""
        return self._first_track is None and all(
            self.engine.deck(name).transport is TransportState.EMPTY
            for name in ("a", "b")
        )

    def cue_next(self, energy_direction: float = 0.0, origin: str = "autopilot") -> bool:
        """Pick, decode and cue the next track onto the idle deck.

        Returns True if a track was cued. Decoding happens on the calling
        thread, which is never the audio thread.
        """
        self._complete_handover()
        if not energy_direction:
            # The operator's fresh word on the floor leans the pick the way
            # an energy request would (djai.crowd); an explicit request wins.
            energy_direction = crowd_mod.effect(self.crowd_reading()).energy
        current = self._keyed(self.live_deck)
        idle = "b" if self.live_deck == "a" else "a"

        if self.engine.deck_in_transition(idle):
            self.notify(f"[autopilot] deck {idle} is mid-transition, not cueing")
            self._report_no_cue(f"deck {idle} is mid-transition", origin)
            return False
        idle_deck = self.engine.deck(idle)
        if idle_deck.transport is TransportState.PLAYING and idle_deck.gain.target > 0.0:
            # The engine has already handed over to this deck and the
            # bookkeeping in _autopilot_tick has not caught up: `live_deck` is
            # stale for a moment. Cueing here would load over the music the
            # room is hearing -- found by the Phase 2.3 fuzz as dead air.
            self._report_no_cue(f"deck {idle} is the one playing", origin)
            return False

        forced = self._forced_next
        if forced is not None:
            # The operator named this track. It is used once and then cleared,
            # so a forced pick never silently governs the rest of the night.
            # Cleared only once it is cued (or has failed): in between, the
            # booth would show no next track at all while it decodes.
            loaded = self._load_or_refuse(forced, f"{origin}:forced")
            self._forced_next = None
            if loaded is None:
                self._report_no_cue(
                    f"{forced.title} will not decode", origin
                )
                return False
            cmd = LoadTrack(
                deck=idle,
                track=loaded,
                start_frame=int(forced.mix_in * SAMPLE_RATE),
                rate=self._rate_for(forced),
                play=False,
                origin=f"{origin}:forced",
            )
            rejection = self.supervisor.validate(cmd)
            if rejection is not None:
                self.notify(f"[override] {forced.title} was rejected by the supervisor")
                self._report_no_cue(
                    f"the forced track {forced.title} was rejected: {rejection.reason}",
                    origin,
                )
                return False
            self.engine.submit(cmd)
            self.engine.deck(idle).gain.jump(0.0)
            self._cued = loaded
            self._operator_cued_id = forced.track_id
            self.played.add(forced.track_id)
            self.history.append(forced)
            self._cue_decision = self.session_log.decision(
                "track_cued",
                self.engine.features.latest(),
                "manual override of the selector",
                deck=idle,
                track=forced.title,
                trigger=f"{origin} (forced by the operator)",
            )
            self._count_cue(forced.track_id)
            self._after_cue(forced)
            return True

        queued = self._next_queued()
        if queued is not None:
            return self._cue_candidate(queued, idle, energy_direction, origin, "")

        # An energy boost is a request about this one pick; the plan's slot
        # would pre-empt it.
        planned = None if self.harmonic == "boost" else self._planned_candidate(current)
        if planned is not None:
            return self._cue_candidate(planned, idle, energy_direction, origin, "; set plan")

        phase = self._phase_arg()
        # A journey, not a next track: the plan looks several tracks ahead and
        # only its first step is played. Re-planned at every cue, so it follows
        # what the room actually did rather than what was planned for it.
        # Planned from the tempo the mix is running at, not the playing
        # track's printed one: after a ride they are different numbers, and
        # planning from the label is what makes a cue arrive with a path the
        # arm then measures as unreachable.
        live_bpm = self._playing_bpm()
        travelling = (
            self.tempo_target is not None
            and live_bpm > 0
            and abs(live_bpm - self.tempo_target) >= 0.5
        )
        journey = plan_journey(
            self.crate, current, self._selectable(), energy_direction,
            set_phase=phase, history=self.history, cache_dir=self.cache_dir,
            narrative=self._narrative_ctx(),
            weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic, target_bpm=self.tempo_target,
            playing_bpm=live_bpm or None, travel=travelling, seed=self.set_seed, gig=self._gig_ctx(),
        )
        self.journey = journey
        candidate = journey.first
        if candidate is not None and journey.steps[1:]:
            self.session_log.write(
                "journey",
                deck=idle,
                track=candidate.track.title,
                trigger=f"{origin} ({energy_direction:+.2f} energy)",
                action=journey.reason(),
                ahead=[c.track.title for c in journey.steps[1:]],
            )
        if candidate is None:
            candidate = select_next(
                self.crate, current, self._selectable(), energy_direction,
                set_phase=phase, history=self.history, cache_dir=self.cache_dir,
                weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic,
                seed=self.set_seed, gig=self._gig_ctx(),
            )
        if candidate is None:
            # Nothing new fits; allow repeats rather than falling silent.
            candidate = select_next(
                self.crate, current, self._gig_excluded(), energy_direction,
                set_phase=phase, history=self.history, cache_dir=self.cache_dir,
                weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic,
            )
            if candidate is None:
                # Nothing is within the stretch range, so no blend exists. The
                # room still has to hear something next: take the nearest tempo
                # and hand over with a cut, which needs no beat-matching. This
                # is the difference between a jarring change and the track
                # playing out into silence -- and silence is the one outcome
                # this program does not allow.
                candidate = select_nearest_tempo(self.crate, current, self._selectable())
                if candidate is None:
                    candidate = select_nearest_tempo(self.crate, current, self._gig_excluded())
                    if candidate is not None:
                        self.played.clear()
                if candidate is None:
                    self.notify("[autopilot] no compatible track found")
                    if current is None:
                        why = "the crate offered no track at all"
                    else:
                        why = (
                            f"no track in the crate is within the "
                            f"+-{config.MAX_STRETCH_RATIO:.0%} stretch range of "
                            f"{current.title} ({current.bpm:.1f} BPM)"
                        )
                    self._report_no_cue(why, origin)
                    return False
                self.session_log.write(
                    "tempo_orphan",
                    deck=idle,
                    track=candidate.track.title,
                    trigger=(
                        f"nothing within +-{config.MAX_STRETCH_RATIO:.0%} of "
                        f"{current.title if current else '?'} "
                        f"({current.bpm:.1f} BPM)" if current else "no live track"
                    ),
                    action=(
                        f"cueing {candidate.track.title} "
                        f"({candidate.track.bpm:.1f} BPM, "
                        f"{candidate.bpm_delta_pct:+.1f}%) at its own tempo for a cut"
                    ),
                )
                self.notify(
                    f"[autopilot] no blend partner for this tempo - cutting to "
                    f"{candidate.track.title} ({candidate.track.bpm:.1f} BPM)"
                )
            self.played.clear()

        # A drop-aligned style asked for by name needs an incoming track whose
        # drop can actually be lined up with this one's. Found in the Part 4
        # soak: both drop styles fell back, one because the incoming track's
        # only drop left no runway. The selector's ranking still decides; this
        # walks down it to the best track the placement rule would accept, and
        # keeps the selector's first choice when none qualifies.
        drop_note = ""
        preset = (
            transition.preset_params(self.transition_style)
            if self.transition_style in transition.STYLES
            else None
        )
        live = self.engine.deck(self.live_deck)
        if preset is not None and preset.align_mode == "drop" and live.track is not None:
            bars = preset.length_bars + self.hold_extra_bars
            for option in rank_candidates(
                self.crate, current, self._selectable(), energy_direction,
                set_phase=phase, history=self.history, cache_dir=self.cache_dir,
                weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic,
                playing_bpm=live_bpm or None, travel=travelling, seed=self.set_seed, gig=self._gig_ctx(),
            ):
                if self._plan_drop_aligned(live, option.track, preset, bars) is None:
                    continue
                if option.track.track_id != candidate.track.track_id:
                    drop_note = (
                        f"; passed over {candidate.track.title}, whose drop "
                        "could not be lined up"
                    )
                candidate = option
                break
            else:
                drop_note = "; no track's drop could be lined up, best match kept"

        return self._cue_candidate(candidate, idle, energy_direction, origin, drop_note)

    def _planned_candidate(self, current):
        """The set plan's next slot, if there is a plan and it still stands.

        The slot must be unplayed, playable and reachable inside the cap from
        the tempo the mix is at now; otherwise the plan has gone stale and the
        journey chooses (the replan after that cue repairs the plan).
        """
        plan = self.set_plan
        if plan is None or not plan.slots:
            return None
        slot = next((x for x in plan.slots if not x.cued), None)
        if slot is None or slot.track.track_id in self._selectable():
            return None
        for c in rank_candidates(
            self.crate, current, self._selectable(), self.energy_direction,
            set_phase=self._phase_arg(), history=self.history, cache_dir=self.cache_dir,
            weights=self.selector_weights, key_shift=self._key_shift_ok(), harmonic=self.harmonic, playing_bpm=self._playing_bpm() or None,
            travel=True, gig=self._gig_ctx(),
        ):
            if c.track.track_id == slot.track.track_id:
                return c
        return None

    def _next_queued(self):
        """The due operator cue as a Candidate, or None. Takes it off the queue.

        A cue whose file is gone is reported to the operator and the log,
        taken off the queue, and the next one is tried: the queue continues.
        """
        while True:
            entry = self._due_cue()
            if entry is None:
                return None
            track = self._track_by_id(entry["track_id"])
            if track is None or self._set_aside(track) or track.track_id in self._unplayable:
                self.cue_queue.remove(entry)
                self.set_state.save()
                why = f"cued track {entry['title']} is missing or unreadable; skipped"
                self.session_log.write("cue_missing", track=entry["title"],
                                       trigger="cue queue", action=why)
                self.notify(f"[cue] {why}")
                continue
            if not entry.get("bridge") and self._check_bridge(entry):
                return None      # the gap grew past the cap since it was queued
            self.cue_queue.remove(entry)
            self.set_state.save()
            if getattr(track, "quarantined", False):
                self._conservative[track.track_id] = "quarantined grid: echo out into it"
            if entry.get("bridge") == "tempo":
                self._conservative[track.track_id] = "tempo bridge: echo out, own tempo"
            current = self._keyed(self.live_deck)
            path = self._cap_path(track)
            return selector_mod.Candidate(
                track=track, score=0.0,
                bpm_delta_pct=(
                    (track.bpm - self._playing_bpm()) / self._playing_bpm() * 100.0
                    if self._playing_bpm() else 0.0
                ),
                key_relation=(selector_mod.key_relation(current.camelot, track.camelot)
                              if current else "unknown"),
                energy_delta=0.0, penalties=(f"cued by the operator (cue {entry['id']})",),
                tempo_path=path,
            )

    def _cue_candidate(self, candidate, idle: str, energy_direction: float,
                       origin: str, drop_note: str) -> bool:
        """Load, place and cue a chosen track: the tail every choice shares."""
        loaded = self._load_or_refuse(candidate.track, origin)
        if loaded is None:
            # Set aside and try again at once: the next tick would otherwise
            # rank the same unreadable file first all over again.
            return self.cue_next(energy_direction, origin=origin)
        loaded = self._at_mix_point(loaded)
        # How these two tempos are going to meet: straight, by riding the
        # playing deck toward it, or counted half or double. The 8% wall is
        # gone; what is left is a path or the absence of one.
        path = self.tempo_path_to(candidate.track)
        self.tempo_plan = path
        rate = path.rate_b if path.blendable else 1.0
        # Park the cued deck on its mix-in so `state` shows where it will
        # actually come in; arm_transition re-cues to the same point.
        start_frame = int(loaded.analysis.mix_in * SAMPLE_RATE)

        cmd = LoadTrack(
            deck=idle,
            track=loaded,
            start_frame=start_frame,
            rate=rate,
            play=False,
            origin=origin,
        )
        rejection = self.supervisor.validate(cmd)
        if rejection is not None:
            self._report_no_cue(
                f"{candidate.track.title} was rejected: {rejection.reason}", origin
            )
            return False

        self.engine.submit(cmd)
        self.engine.deck(idle).gain.jump(0.0)
        self.engine.deck(idle).metric_ratio = path.ratio if path.blendable else 1.0
        self._cued = loaded
        if candidate.penalties and str(candidate.penalties[0]).startswith("cued by the operator"):
            self._operator_cued_id = candidate.track.track_id
        self.played.add(candidate.track.track_id)
        self.history.append(candidate.track)
        if path.technique not in ("direct", "none"):
            self.session_log.write(
                "tempo_path",
                deck=idle,
                track=candidate.track.title,
                trigger=f"{self.engine.master_bpm:.1f} -> {candidate.track.bpm:.1f} BPM",
                action=path.describe(),
                technique=path.technique,
                ratio=path.ratio,
                ride_percent=round(path.ride_percent, 4),
                bars=path.bars,
            )
        if path.ride_percent:
            self._schedule_tempo_ride(path)
        weighed = self._weighed_candidates(candidate)
        runner_up = next((c for c in weighed if c["title"] != candidate.track.title), None)
        self.pick_why = (
            f"{candidate.track.title}: {self._pick_line(candidate)}"
            + (f" (runner-up {runner_up['title']}, {runner_up['score']:+.3f})" if runner_up else ""))
        self._cue_decision = self.session_log.decision(
            "track_cued",
            self.engine.features.latest(),
            candidate.reason() + drop_note,
            deck=idle,
            track=candidate.track.title,
            trigger=f"{origin} ({energy_direction:+.2f} energy)",
            candidates=weighed,
            chosen=candidate.track.title,
            runner_up=runner_up,
            why_line=self.pick_why,
        )
        # The pre-roll window: the transition is a phrase or more away, so this
        # is where a design is asked for. It runs on its own thread and nothing
        # waits for it -- if it is not back by the time the transition is
        # armed, the preset runs instead.
        self.start_transition_design(candidate.track)
        self._count_cue(candidate.track.track_id)
        self._after_cue(candidate.track)
        return True

    def _explain_refused_style(self, armed_style, choice, conservative, safety_forced,
                               design_note) -> str | None:
        """The operator named a style and something else is armed: say what
        and why, in the log and on screen. Never a silent fallback (P1.3)."""
        asked = self.transition_style
        if asked == "auto" or str(armed_style).split("+", 1)[0] == asked:
            return None
        if self._style_refusal:
            why = self._style_refusal
        elif conservative is not None:
            why = f"this cue is played safe ({conservative})"
        elif safety_forced or armed_style == "cut":
            why = choice.rule if safety_forced else (
                str(design_note).rsplit("; ", 1)[-1] or choice.rule)
        else:
            why = str(design_note).rsplit("; ", 1)[-1] or choice.rule
        text = f"{asked} cannot play here: {why}; playing {armed_style}"
        self.session_log.write("style_refused", trigger=f"operator style {asked}",
                               action=text, requested=asked, played=armed_style, reason=why)
        self.notify(f"[style] {text}")
        return text

    #: Moves whose point is the gesture (djai-perform Phase 4).
    SHOWY_STYLES = frozenset({"echo_out", "backspin", "brake", "loop_roll_out", "noise_riser",
                              "riser", "reverb_out", "filter_echo", "beat_repeat_in",
                              "drop_swap", "acapella", "loop_roll", "beat_repeat"})
    #: How far a showy window may move to land its ends on phrase lines, bars.
    SHOWY_ALIGN_BARS: int = 4

    @classmethod
    def _is_showy(cls, name: str) -> bool:
        s = str(name).split("+", 1)[0]
        return (s[4:] if s.startswith("gen_") else s) in cls.SHOWY_STYLES

    @staticmethod
    def _phrase_lines(track) -> list[float]:
        """Bars a showy move may land on: the phrase lines the booth draws
        (phrase.phrase_lines, the 8-bar grid of the section in force), every
        section start, and the drops."""
        lines = {float(s["start_bar"]) for s in getattr(track, "sections", None) or []}
        lines.update(float(n) for n in phrase.phrase_lines(track))
        lines.update(round(phrase.bar_at_frame(track, f), 2) for f in Session._drop_frames(track))
        return sorted(lines)

    def _align_showy(self, a, b, plan, bars: float, entry_frame_b):
        """``(plan, entry_frame_b, note)`` with deck A's exit (the window's
        end) and deck B's landing (its entry plus the window) each moved by
        whole bars, at most SHOWY_ALIGN_BARS, onto a phrase line; None when
        both are already there or no such line is that near. Deck A only
        moves earlier, never past where the window had to end."""
        lines_a, lines_b = self._phrase_lines(a), self._phrase_lines(b)

        def near(lines, x, lo, hi):
            got = [ln for ln in lines if lo <= ln - x <= hi and abs(ln - round(ln)) < 0.3]
            return min(got, key=lambda ln: abs(ln - x)) if got else None

        def on(lines, x):
            return any(abs(ln - x) <= 0.25 for ln in lines)

        exit_a = phrase.bar_at_frame(a, plan.start_frame) + float(bars)
        land_b = phrase.bar_at_frame(b, entry_frame_b) + float(bars)
        if on(lines_a, exit_a) and on(lines_b, land_b):
            return None
        notes = []
        new_start, new_entry = plan.start_frame, entry_frame_b
        if not on(lines_a, exit_a):
            line = near(lines_a, exit_a, -self.SHOWY_ALIGN_BARS, 0.0)
            if line is not None:
                new_start = int(round(phrase.frame_at_bar(a, line - float(bars))))
                notes.append(f"deck A exits on bar {line:g} (was {exit_a:.2f})")
        if not on(lines_b, land_b):
            line = near(lines_b, land_b, -self.SHOWY_ALIGN_BARS, self.SHOWY_ALIGN_BARS)
            if line is not None and line - float(bars) >= 0:
                cand = int(round(phrase.frame_at_bar(b, line - float(bars))))
                if transition.entry_has_runway(b, cand / SAMPLE_RATE):
                    new_entry = cand
                    notes.append(f"deck B lands on bar {line:g} (was {land_b:.2f})")
        if not notes:
            return None
        new_plan = dataclasses.replace(plan, start_frame=new_start, entry_frame_b=new_entry)
        return new_plan, new_entry, "showy move on the phrase: " + ", ".join(notes)

    @staticmethod
    def _landing_confidence(b) -> float:
        """How sure the detectors are of the strongest place a gesture can
        land on deck B: its most confident drop, 0..1 (djai-perform 4.2)."""
        from djai import structure

        return max((d.confidence for d in structure.drops(b, 0.0)), default=0.0)

    def _vocal_confidence(self, a, end_bar_a: float, b, entry_bar_b: float, bars: float) -> float:
        """How clean the vocal hand-over points of a nominal blend are, 0..1
        (djai-perform 4.3). Half for deck A: it sings in the blend's second
        half and its vocals stem has a line end (a silence) near the blend's
        3/4 point. Half for deck B: a line start after that point. Without
        both decks' stems, 0: an acapella needs them."""
        if not (self.stems_ready(a) and self.stems_ready(b)):
            return 0.0
        start_a = end_bar_a - bars
        if not a.has_vocals_between(start_a + bars / 2.0, end_bar_a):
            return 0.0
        at = float(phrase.frame_at_bar(a, end_bar_a - 0.25))
        bar_s = 4 * a.beat_period
        score = 0.0
        if stems_mod.voice_gap(a.track_id, self.cache_dir, at, 0.06, back_s=bar_s) is not None:
            score += 0.5
        b_at = float(phrase.frame_at_bar(b, entry_bar_b + bars - 1.0))
        if stems_mod.line_start(b.track_id, self.cache_dir, b_at, 0.06,
                                ahead_s=2 * bar_s) is not None:
            score += 0.5
        return score

    def _acapella_moves(self, a, b, plan, bars: float, entry_frame_b: float) -> str | None:
        """The stem moves that make gen_acapella what it is: deck A's voice
        alone over deck B's instrumental from the blend's start, deck A's
        voice leaving at a line end near the 3/4 point, deck B's own voice
        coming in at its next line start after that."""
        if not (self.stems_ready(a) and self.stems_ready(b)) or bars <= 0:
            return None
        start_bar = phrase.bar_at_frame(a, plan.start_frame)
        bar_a = 4 * a.beat_period * SAMPLE_RATE
        bar_b = 4 * b.beat_period * SAMPLE_RATE
        # Deck A's voice leaves at a line end near the blend's end; the bare
        # acapella runs at most ACAPELLA_MAX_BARS before it ("a bare acapella
        # for 8 bars sounds watery").
        out_at = float(phrase.frame_at_bar(a, start_bar + bars - 0.25))
        gap = stems_mod.voice_gap(a.track_id, self.cache_dir, out_at, 0.06,
                                  back_s=bar_a / SAMPLE_RATE)
        if gap is None or gap <= float(plan.start_frame):
            return None
        k = (gap - float(plan.start_frame)) / bar_a  # bars into the blend
        # _limit_acapella counts the bare bars to the blend's end.
        end_frame = float(plan.start_frame) + float(bars) * bar_a
        bare_from = max(float(plan.start_frame),
                        end_frame - (self.ACAPELLA_MAX_BARS - 0.25) * bar_a)
        back = stems_mod.line_start(b.track_id, self.cache_dir, float(entry_frame_b) + k * bar_b,
                                    0.06, ahead_s=2 * bar_b / SAMPLE_RATE)
        fade = 0.08 * SAMPLE_RATE
        moves = [
            {"deck": self.live_deck, "mix": "acapella", "deck_frame": bare_from,
             "reason": "acapella: deck A's voice alone over the incoming instrumental"},
            {"deck": self.cued_deck(), "mix": "instrumental", "deck_frame": float(entry_frame_b),
             "reason": "acapella: the incoming plays instrumental under it"},
            {"deck": self.live_deck, "mix": "instrumental", "deck_frame": gap - fade,
             "fade": [gap - fade, fade], "reason": "acapella: deck A's voice leaves at a line end"},
        ]
        if back is not None:
            moves.append({"deck": self.cued_deck(), "mix": "original", "deck_frame": float(back),
                          "reason": "acapella: the incoming voice at its next line"})
        self._pending_stem_moves.extend(moves)
        return f"acapella over the instrumental; deck A's voice out at bar {k:.1f} of the blend"

    @staticmethod
    def _structure_confidence(a, start_frame, b, entry_frame_b, bars: float) -> dict:
        """How sure the structure detectors are about this blend's ground
        (djai-perform Phase 2): each track's phrase grid, and the most
        confident drop of each inside the blend window (0 when none)."""
        from djai import structure

        def drop_in(track, frame):
            lo = phrase.bar_at_frame(track, frame)
            got = [d.confidence for d in structure.drops(track, 0.0)
                   if lo - 1.0 <= d.bar <= lo + float(bars) + 1.0]
            return round(max(got, default=0.0), 3)

        try:
            return {"a_phrase": structure.phrase_grid(a)[1], "b_phrase": structure.phrase_grid(b)[1],
                    "a_drop": drop_in(a, float(start_frame)),
                    "b_drop": drop_in(b, float(entry_frame_b))}
        except Exception:  # noqa: BLE001 - the log must never cost a transition
            return {}

    #: Candidates kept in a pick's decision record.
    WEIGHED_CANDIDATES: int = 5

    def _weighed_candidates(self, chosen) -> list[dict]:
        """The selector's top candidates with their per-term scores, for the
        decision log. Ranked afresh (one cheap pass): the journey or the plan
        may have chosen something the instant ranking does not put first."""
        try:
            ranked = rank_candidates(
                self.crate, self._keyed(self.live_deck),
                self._selectable() | {chosen.track.track_id},
                self.energy_direction, set_phase=self._phase_arg(), history=self.history[:-1],
                cache_dir=self.cache_dir, weights=self.selector_weights,
                key_shift=self._key_shift_ok(), harmonic=self.harmonic,
                playing_bpm=self._playing_bpm() or None, gig=self._gig_ctx(),
            )[: self.WEIGHED_CANDIDATES]
        except Exception:  # the log must never cost a cue
            ranked = []

        def row(c):
            return {"title": c.track.title, "score": round(float(c.score), 3), "tier": c.tier,
                    "terms": {k: round(float(v), 3) for k, v in (c.terms or {}).items()}}

        rows = [row(c) for c in ranked]
        if not any(r["title"] == chosen.track.title for r in rows):
            rows.insert(0, row(chosen))
        return rows

    @staticmethod
    def _pick_line(c) -> str:
        """One line on why a track was picked."""
        if c.penalties and str(c.penalties[0]).startswith("cued by the operator"):
            return "the operator cued it"
        parts = [f"{c.bpm_delta_pct:+.1f}% BPM", f"key {c.key_relation}",
                 f"energy {c.energy_delta:+.2f}"]
        if c.set_phase:
            parts.append(f"suits {c.set_phase}")
        return ", ".join(parts) + f", tier {c.tier}"

    def _after_cue(self, track: TrackAnalysis) -> None:
        """Revise the plan within one track of whatever was just cued."""
        if self.harmonic == "boost":
            live = self._deck_camelot(self.live_deck)
            boosted = selector_mod.energy_boost(live, track.camelot)
            self.session_log.write(
                "harmonic_boost", track=track.title, trigger="operator asked for a lift",
                action=(f"{live} -> {track.camelot}: energy boost" if boosted
                        else f"{live} -> {track.camelot}: no boost move was in tempo"),
            )
            self.harmonic = self._harmonic_after_boost
        plan = self.set_plan
        if plan is None:
            return
        expected = plan.slots[0].track if plan.slots else None
        if expected is not None and expected.track_id != track.track_id:
            self.session_log.write(
                "plan_deviation", track=track.title, trigger="cue",
                action=f"planned {expected.title}, cued {track.title}",
            )
            self.replan(f"off-plan: {track.title} instead of {expected.title}")
        else:
            self.replan(f"cued {track.title}")

    def _at_mix_point(self, loaded: LoadedTrack) -> LoadedTrack:
        """Apply a one-shot ranked mix-in target (SPEC §3 `cue` action).

        A copy of the analysis with its mix-in moved, never the crate's own:
        the crate's entry is shared by every later selection. Placement reads
        the deck's analysis, so everything downstream agrees on the point.
        """
        rank, self.cue_mix_point = self.cue_mix_point, None
        regions = loaded.analysis.mix_in_regions
        if not rank or not regions:
            return loaded
        region = regions[min(rank, len(regions)) - 1]
        analysis = dataclasses.replace(
            loaded.analysis, mix_in=float(region["seconds"]),
            mix_in_bar=float(region["bar"]),
        )
        self.session_log.write(
            "mix_point_target", track=analysis.title,
            trigger=f"cue action: mix point {rank}",
            action=f"mix in at bar {region['bar']} (quality {region['quality']:.2f})",
        )
        return dataclasses.replace(loaded, analysis=analysis)

    def cued_deck(self) -> str:
        return "b" if self.live_deck == "a" else "a"

    def has_cued_track(self) -> bool:
        return self._cued is not None

    def reload_feedback(self) -> dict[str, Any]:
        """Work out the weights in use. Control thread; reads files.

        The stable model is the current stored version (djai.feedback); on the
        very first start with logs and no model, one is trained, which is what
        this method used to do every time. Tonight's layer is re-learned from
        this session's own log on every call -- at start, on every verdict or
        label, on a persona change -- so pressing a button changes the next
        pick rather than the next night, and never touches the stable model.
        """
        from djai import feedback as feedback_mod

        log_dir = self.session_log.path.parent
        if self._stable_model is None and not self._model_checked:
            # Once per session. The bootstrap reads every log but tonight's:
            # tonight belongs to the night layer until someone says `model
            # learn`, or it would be counted in both.
            self._model_checked = True
            mdir = feedback_mod.model_dir(log_dir)
            self._stable_model = feedback_mod.load(mdir)
            if self._stable_model is None and any(
                p != self.session_log.path and feedback_mod.read_log(p)
                for p in log_dir.glob("session_*.jsonl")
            ):
                self._stable_model = feedback_mod.train(
                    log_dir, note="first start", exclude=self.session_log.path)
        night = feedback_mod.night_layer(
            feedback_mod.read_log(self.session_log.path, self._night_from))
        eff = feedback_mod.effective(self._stable_model, night, self.persona)
        self.selector_weights = dict(eff["selector"])
        self.critic_weights = dict(eff["critic"])
        self.family_weights = dict(eff.get("family") or {})
        self.timing_bias_bars = int(eff["timing_bias_bars"])
        summary = dict(night.get("summary") or {})
        stable = self._stable_model or {}
        summary["model_version"] = stable.get("version")
        summary["stable"] = ((stable.get("global") or {}).get("summary") or {}).get("learning", "")
        summary["night"] = summary.get("learning", "")
        summary["learning"] = (
            f"model v{stable.get('version')}" if stable else "no stored model"
        ) + (f"; tonight: {summary['night']}" if summary["night"] else "")
        self.feedback_summary = summary
        return {"selector": self.selector_weights, "critic": self.critic_weights,
                "timing_bias_bars": self.timing_bias_bars, "summary": summary}

    def record_feedback(self, label: str, note: str = "") -> str:
        """The operator's word on what just happened. Any control thread.

        Written with everything a learner needs -- the transition's two tracks,
        its style, what the critic measured, how alike the pair was, the
        persona, and for timing labels where the blend sat -- then tonight's
        layer is re-learned at once.
        """
        from djai import feedback as feedback_mod

        if label not in feedback_mod.VERDICTS:
            raise ValueError(f"verdict must be one of {feedback_mod.VERDICTS}, got {label!r}")
        live = self.engine.deck(self.live_deck)
        other = self.engine.deck(self.cued_deck())
        outgoing = other.track.analysis.title if other.track is not None else None
        incoming = live.track.analysis.title if live.track is not None else None
        outcome = self.last_preview
        critic_rounds = getattr(outcome, "critic", []) if outcome is not None else []
        last = critic_rounds[-1] if critic_rounds else {}
        similarity = {}
        if self.journey is not None and getattr(self.journey, "first", None) is not None:
            similarity = dict(self.journey.first.similarity or {})
        context = {}
        if label in (feedback_mod.TOO_EARLY, feedback_mod.TOO_LATE):
            context = {"timing_bias_bars": self.timing_bias_bars,
                       "transition_active": self.engine.transition_active}
        if label in (feedback_mod.MORE_LIKE_THIS, feedback_mod.LESS_LIKE_THIS):
            context = {"track": incoming,
                       "track_id": live.track.analysis.track_id if live.track else None}
        feedback_mod.record(
            self.session_log, label, tracks=(outgoing, incoming),
            style=self.last_transition_choice[0] if self.last_transition_choice else "",
            critic_score=last.get("score"), worst_measure=last.get("worst") or "",
            similarity=similarity, note=note, persona=self.persona, context=context,
        )
        learned = self.reload_feedback()
        # djai-perform 6.1/6.2: the long-term memory, per pair and per type,
        # moved by at most MEMORY_STEP.
        a_id = other.track.analysis.track_id if other.track is not None else None
        b_id = live.track.analysis.track_id if live.track is not None else None
        style = self.last_transition_choice[0] if self.last_transition_choice else ""
        changed = self.memory.record(label, a_id, b_id, style)
        self.session_log.write("memory_updated", trigger=label, action=str(changed),
                               weights=changed)
        return f"Noted: {label.replace('_', ' ')}. {learned['summary'].get('learning', '')}"

    def model_text(self, words: str) -> str:
        """`model`, `model learn`, `model rollback [v]`, `model versions`."""
        from djai import feedback as feedback_mod

        log_dir = self.session_log.path.parent
        mdir = feedback_mod.model_dir(log_dir)
        parts = words.split()
        word = parts[0] if parts else ""
        if word == "learn":
            self._stable_model = feedback_mod.train(log_dir, note="operator: model learn")
            # Tonight so far is in the stable model now; the night layer starts
            # again from here rather than counting it twice.
            self._night_from = self.session_log.path.stat().st_size
            self.reload_feedback()
            self.session_log.write("model_trained", trigger="operator",
                                   action=f"v{self._stable_model['version']}",
                                   events=self._stable_model["events"])
            return (f"Trained model v{self._stable_model['version']} on "
                    f"{self._stable_model['events']} event(s).")
        if word == "rollback":
            try:
                version = feedback_mod.rollback(
                    mdir, int(parts[1].lstrip("v")) if len(parts) > 1 else None)
            except (ValueError, IndexError) as exc:
                return f"Cannot roll back: {exc}"
            self._stable_model = feedback_mod.load(mdir, version)
            self.reload_feedback()
            self.session_log.write("model_rollback", trigger="operator", action=f"v{version}")
            return f"Model v{version} is current."
        if word == "versions":
            have = feedback_mod.versions(mdir)
            now = feedback_mod.current_version(mdir)
            return ("Models: " + ", ".join(f"v{v}{'*' if v == now else ''}" for v in have)
                    if have else "No stored models.")
        return (f"{self.feedback_summary.get('learning', '')}. Selector x{self.selector_weights}, "
                f"critic x{self.critic_weights}, blend length {self.timing_bias_bars:+d} bars.")

    def _report_no_cue(self, reason: str, origin: str = "autopilot") -> None:
        """Say loudly that no next track is cued, and why. Any control thread.

        Every path that leaves the idle deck without a next track reports here,
        so the room going quiet is never silent in the log: a warning on the
        Python logger, a ``no_track_cued`` line in the session log, and a
        notice in the REPL and the UI. The same reason on the same live track
        repeats at most every :data:`NO_CUE_REPEAT_S`.
        """
        self._last_no_cue = reason
        live = self.engine.deck(self.live_deck)
        title = live.track.analysis.title if live.track is not None else None
        key = (reason, title)
        now = time.monotonic()
        last = self._no_cue_reported.get(key)
        if last is not None and now - last < NO_CUE_REPEAT_S:
            return
        self._no_cue_reported[key] = now
        log.warning("no next track cued (%s, live deck %s): %s",
                    origin, self.live_deck, reason)
        self.session_log.write(
            "no_track_cued",
            deck=self.live_deck,
            track=title,
            trigger=origin,
            action=reason,
        )
        self.notify(f"[autopilot] WARNING: no next track cued - {reason}")

    # --- designed transitions -------------------------------------------------

    def _design_context(self, incoming: TrackAnalysis) -> dict:
        """What the designer is told. Facts about the music, and nothing else.

        Note what is absent: no frames, no seconds, no positions in either
        track, no bar numbers counted from anywhere but the transition itself.
        The model is not given the information it would need to compute timing,
        which is a stronger guarantee than asking it not to.
        """
        live = self.engine.deck(self.live_deck)
        a = live.track.analysis if live.track else None
        energy_now = 0.0
        if a is not None and a.beat_rms:
            beats = a.beats_np
            i = int(np.searchsorted(beats, live.position / SAMPLE_RATE))
            window = a.beat_rms[max(0, i - 16):max(1, i)]
            if window:
                energy_now = round(sum(window) / len(window), 4)
        return {
            "deck_a": {
                "bpm": round(float(a.bpm), 1) if a else None,
                "key": a.camelot if a else None,
                "energy": energy_now,
            },
            "deck_b": {
                "bpm": round(float(incoming.bpm), 1),
                "key": incoming.camelot,
                "energy": round(float(incoming.energy), 4),
            },
            # Name, label, and whether entering there leaves enough track to
            # play. `usable` is a yes/no, not a position: the model still gets
            # no timing, it just stops being asked to guess which cue works.
            #
            # Measured need: 5 of 6 rejections over 32 designs were the model
            # naming a cue that sat too near its track's mix-out, because
            # nothing in the context distinguished one cue from another.
            "hot_cues": [
                {
                    "name": f"hot_cue_{c['index']}",
                    "label": c.get("label", ""),
                    "usable": bool(
                        transition.entry_has_runway(
                            incoming, float(c["sample_position"]) / SAMPLE_RATE
                        )
                    ),
                }
                for c in (incoming.hot_cues or [])
            ],
            "energy_direction": round(float(self.energy_direction), 2),
        }

    def start_transition_design(self, incoming: TrackAnalysis) -> None:
        """Kick off a design during the pre-roll. Returns immediately.

        Runs on its own short-lived thread. The scheduler is never involved and
        never waits: if the answer has not arrived by the time the transition
        is armed, the rule-based preset runs instead and the late answer is
        discarded. A model is an improvement to reach for, not a dependency.
        """
        engine = self.intent_engine
        if engine is None or not getattr(engine, "available", False):
            return
        if self.transition_style != "auto":
            return          # the operator named a style; do not second-guess it

        slot: dict = {
            "track_id": incoming.track_id, "raw": None, "reason": "",
            "started_at": time.monotonic(),
        }
        context = self._design_context(incoming)

        def work() -> None:
            raw, reason = engine.design_transition(context)
            slot["raw"] = raw
            slot["reason"] = reason

        thread = threading.Thread(
            target=work, name="djai-transition-design", daemon=True
        )
        slot["thread"] = thread
        slot["context"] = context
        self._design = slot
        thread.start()

    def design_pending(self) -> bool:
        """Is a design still being written, with room to wait for it?

        The pre-roll window is around 105 seconds wide and a design takes a
        few, so the autopilot can afford to hold off arming. Without this it
        could not: cueing and arming are one 0.5 s tick apart, so the answer
        was never back in time and every transition quietly used a preset.

        The wait is bounded twice -- by a deadline, and by how much of the
        outgoing track is left. Nothing here blocks; it just declines to arm
        yet, and the next tick asks again.
        """
        slot = self._design
        if slot is None:
            return False
        thread = slot.get("thread")
        if thread is None or not thread.is_alive():
            return False
        if time.monotonic() - slot["started_at"] >= config.TRANSITION_DESIGN_WAIT_S:
            return False

        live = self.engine.deck(self.live_deck)
        if live.track is None:
            return False
        analysis = live.track.analysis
        remaining = self._seconds_to_mix_out(live)
        # Only wait while there is still comfortable room before the blend has
        # to start. A design is never worth arriving late for.
        return remaining > self.autopilot_lead_seconds() * 0.5

    def take_design(self, incoming: TrackAnalysis) -> tuple[dict | None, str]:
        """The finished design for this track, without waiting for it.

        Returns ``(raw_params, reason)``. A design still in flight, or one for
        a different track, counts as absent -- both mean the preset runs.
        """
        slot = self._design
        if slot is None:
            return None, "no design was started"
        if slot["track_id"] != incoming.track_id:
            return None, "design was for a different track"
        thread = slot.get("thread")
        if thread is not None and thread.is_alive():
            return None, "design not ready in time"
        return slot["raw"], slot["reason"]

    def _params_for(
        self,
        choice: "transition.TransitionChoice",
        incoming: TrackAnalysis,
        safety_forced: bool,
        residual: float = 0.0,
    ) -> tuple["transition.TransitionParams", str, str]:
        """Decide the shape of this transition. ``(params, source, note)``.

        The order is the point. Safety first and unconditionally; then the
        operator, if they named a style; then the designed transition, if one
        arrived and survived validation; then the rule-based preset. Every step
        down that list is logged with its reason.
        """
        self._transition_candidates = []
        if safety_forced:
            return (
                transition.preset_params("cut"),
                "safety",
                f"safety override: {choice.rule}",
            )

        preset = transition.preset_params(choice.style)
        if self.transition_style != "auto":
            return preset, "operator", f"style requested: {self.transition_style}"

        raw, reason = self.take_design(incoming)
        if raw is None:
            return self._generated_or(
                preset, choice, incoming, residual, f"no design used ({reason})"
            )

        live = self.engine.deck(self.live_deck)
        outgoing = live.track.analysis if live.track else None
        params, why = self.supervisor.validate_transition_params(
            raw, incoming, outgoing
        )
        if params is None:
            self.session_log.write(
                "transition_design_rejected",
                trigger="llm transition design",
                action=f"rejected: {why}",
                params=raw,
                reason=why,
                fell_back_to=preset.name,
            )
            self.notify(f"[design] rejected ({why}) - using {preset.name}")
            return self._generated_or(
                preset, choice, incoming, residual, f"design rejected: {why}",
                source="rejected",
            )

        return params, "llm", "designed"

    def _mode_for(self, energy_delta: float) -> str:
        """The transition mode for this pair: the operator's, or by context."""
        if self.transition_mode in transition.MODES:
            return self.transition_mode
        decided = narrative.mode_for(self.aggression())
        if decided is not None:
            return decided
        # "Rising" as the reasons mean it (Phase 7b): at the old 5% a 5-15%
        # rise was a showy phrase, whose one showy family is an echo out --
        # the same shape again and again inside the diversity window.
        rising = energy_delta > transition.REASON_ENERGY_CHANGE
        if self.set_phase == "peak" or self.energy_direction > 0.3 or rising:
            return "showy"
        return "invisible"

    def played_minutes(self) -> float:
        """Minutes of set played so far (the engine's clock since the start)."""
        return float(self.engine.frames_played) / SAMPLE_RATE / 60.0

    def segment(self) -> tuple[str, float]:
        """The set's segment now and how far into it, 0..1 (djai.narrative)."""
        return narrative.segment_at(self.played_minutes())

    def aggression(self) -> float:
        """The persona's aggression nudged by the segment and the operator."""
        persona = planner.PERSONAS.get(self.persona) or planner.PERSONAS["default"]
        seg = self.segment()[0] if config.NARRATIVE_ENABLED else None
        return narrative.aggression(persona.aggression, seg, self.aggression_nudge)

    #: One energy request moves aggression this much (djai-perform 5.2).
    AGGRESSION_STEP: float = 0.1

    def nudge_aggression(self, direction: float) -> float:
        """An energy request nudges aggression by AGGRESSION_STEP its way,
        never past AGGRESSION_SPAN in total. Returns the nudge."""
        if not direction:
            return self.aggression_nudge
        span = config.AGGRESSION_SPAN
        step = self.AGGRESSION_STEP if direction > 0 else -self.AGGRESSION_STEP
        self.aggression_nudge = round(max(-span, min(span, self.aggression_nudge + step)), 3)
        self.session_log.write("aggression_nudged", trigger="operator energy request",
                               action=f"aggression {self.aggression():.2f}",
                               nudge=self.aggression_nudge)
        return self.aggression_nudge

    def _tension_tick(self, live) -> None:
        """Tease, breathe or release (djai-perform 5.4): at most one of each
        per track, from narrative.tension_move, each logged with its reason.
        A hold or a breather extends the section (Phase 3); an early cut
        hands over at the next phrase line, if deck B has a drop to land on."""
        a = live.track.analysis
        tid, used = self._tension_used
        if tid != a.track_id:
            used = set()
            self._tension_used = (a.track_id, used)
        if self._transition_armed or self.engine.transition_active or self._early_cut:
            return
        if self.engine.frames_played < self._extending_until:
            return
        # The narrative's own moves never rework a hand-over the operator set
        # up: a named style, or a track they asked for, cued or waiting. A
        # breather moved Losing It's drop out of line with the drop swap the
        # operator asked for (eval pair 14).
        if (self.transition_style != "auto" or self._forced_next is not None
                or (self._cued is not None
                    and self._cued.analysis.track_id == self._operator_cued_id)):
            return
        seg, _progress = self.segment()
        aggr = self.aggression()
        b = self._cued.analysis if self._cued is not None else None
        move = narrative.tension_move(seg, aggr, a, phrase.bar_at_frame(a, live.position), b, used)
        if move is None:
            return
        used.add(move.kind)
        if move.kind in ("hold", "breathe"):
            msg = self.extend_section(self.live_deck, move.phrases, section=move.section,
                                      origin="narrative", reason=move.reason)
            if not msg.startswith("Refused"):
                self.session_log.write("tension", trigger=move.kind, action=move.reason,
                                       segment=seg, aggression=aggr)
                self.notify(f"[narrative] {move.reason}")
        else:
            self._early_cut = move.reason
            self._early_cut_bar = float(move.section["end_bar"]) if move.section else None
            self.session_log.write("tension", trigger=move.kind, action=move.reason,
                                   segment=seg, aggression=aggr)
            self.notify(f"[narrative] {move.reason}")

    def _family_weights_now(self) -> dict:
        """Family weights for generation: feedback's, the persona's taste
        (5.3), and the long-term memory's per-type bias (6.2), each a factor."""
        weights = narrative.family_weights(self.persona, self.family_weights)
        for fam in transition.FAMILIES:
            bias = self.memory.type_bias(fam)
            if bias:
                weights[fam] = float(weights.get(fam, 1.0)) * 2.0 ** (config.MEMORY_TYPE_SCALE * bias)
        return weights

    def _narrative_ctx(self) -> dict | None:
        """What selection is scored against now: the segment and the
        persona's taste (Phase 5, off when disabled or the operator set a
        phase), and the remembered verdicts on hand-overs out of the live
        track (Phase 6)."""
        ctx: dict = {}
        live = self.engine.deck(self.live_deck)
        if live.track is not None:
            prefix = f"pair/{live.track.analysis.track_id}>"
            ctx["pair_bias"] = {k[len(prefix):]: float(v.get("w", 0.0))
                                for k, v in self.memory.weights.items() if k.startswith(prefix)}
        if self.energies:
            ctx["energies"] = {k: v["energy"] for k, v in self.energies.items()}
        target = self.energy_target()
        if target is not None:
            live_energy = self._live_energy()
            if live_energy is not None and abs(live_energy - target) <= energy_mod.ON_TARGET:
                self.energy_jump = False
            ctx.update({"energy_target": target, "energy_jump": self.energy_jump})
        if config.NARRATIVE_ENABLED and self.set_phase == "auto":
            seg, progress = self.segment()
            taste = narrative.taste(self.persona)
            ctx.update({"target": narrative.segment_target(seg, progress), "segment": seg,
                        "intensity_bias": taste.intensity_bias, "vocal_bias": taste.vocal_bias})
        return ctx or None

    #: The blend length the reason is judged over (Phase 7b): long enough to
    #: hear two singers clash, before the shape (and its length) is chosen.
    REASON_BLEND_BARS: float = 16.0

    def _pair_context(
        self, choice: "transition.TransitionChoice", incoming: TrackAnalysis,
        residual: float,
    ) -> "transition.PairContext":
        """What the generator is told about this pair. Control thread."""
        live = self.engine.deck(self.live_deck)
        outgoing = live.track.analysis if live.track is not None else None
        if outgoing is None:
            return transition.PairContext(base_style=choice.style)
        out_q = outgoing.mix_out_regions[0]["quality"] if outgoing.mix_out_regions else None
        in_q = incoming.mix_in_regions[0]["quality"] if incoming.mix_in_regions else None
        quality = out_q * in_q if out_q is not None and in_q is not None else None
        position_s = float(live.position) / SAMPLE_RATE
        # Phase 7b reason inputs, over a nominal blend: is either deck singing
        # where they overlap, and does deck B's hook arrive inside it?
        bars = self.REASON_BLEND_BARS
        end_a = phrase.blend_end_bar(outgoing)
        entry_b = float(incoming.mix_in_bar)
        hook = (getattr(incoming, "vocal_cues", None) or {}).get("hook")
        shifted = self._plan_key_shift(incoming, self.cued_deck()) != 1.0
        return transition.PairContext(
            base_style=choice.style,
            bpm_residual=float(residual),
            energy_delta=(
                float(incoming.energy) / float(outgoing.energy) - 1.0
                if outgoing.energy > 0 else 0.0
            ),
            # A shifted deck is heard in the shifted key (7a step 8).
            keys_compatible=shifted or transition.camelot_compatible(
                outgoing.camelot, incoming.camelot
            ),
            vocal_gap=(not outgoing.has_vocals_between(end_a - bars, end_a)
                       and not incoming.has_vocals_between(entry_b, entry_b + bars)),
            hook_entry=(hook is not None and incoming.mix_in <= hook
                        <= incoming.mix_in + bars * 4 * incoming.beat_period),
            key_shifted=shifted,
            mix_quality=quality,
            outro_falling=(
                transition._in_outro(outgoing, position_s)
                and transition._energy_falling(outgoing, position_s)
            ),
            drops=(
                transition.drop_cue(outgoing) is not None
                and transition.drop_cue(incoming) is not None
            ),
            real_drops=self._real_drop_cue(outgoing) and self._real_drop_cue(incoming),
            vocal_confidence=self._vocal_confidence(outgoing, end_a, incoming, entry_b, bars),
        )

    @staticmethod
    def _real_drop_cue(track) -> bool:
        """Does ``track``'s drop cue land a drop the room hears (7a D19/D21)?"""
        cue = transition.drop_cue(track)
        return cue is not None and Session._is_real_drop(track, float(cue["sample_position"]))

    def _generated_or(
        self,
        preset: "transition.TransitionParams",
        choice: "transition.TransitionChoice",
        incoming: TrackAnalysis,
        residual: float,
        note: str,
        source: str = "generated",
    ) -> tuple["transition.TransitionParams", str, str]:
        """A transition generated for this pair, or the preset if none passes.

        Every candidate goes through the supervisor's own parameter check; one
        it refuses is never returned. Seeded from the set seed, the pair and
        the transition's index, so the same set generates the same shapes.
        """
        import zlib

        live = self.engine.deck(self.live_deck)
        outgoing = live.track.analysis if live.track is not None else None
        # Open-format craft: the slower the set, the shorter the blend
        # (config.TRANSITION_ZONE_BARS). Blends are built inside the zone;
        # any other shape longer than it is refused below. The cap is a
        # preference: when nothing short enough passes, the uncapped choice
        # plays and says so.
        set_bpm = self._playing_bpm() or (outgoing.bpm if outgoing else 0.0)
        cap = transition.zone_max_bars(set_bpm)
        ctx = dataclasses.replace(self._pair_context(choice, incoming, residual), max_bars=cap)
        mode = self._mode_for(ctx.energy_delta)
        if mode == "showy":
            # djai-perform 4.2: a bold move needs ground to land on. Below
            # SHOWY_MIN_CONFIDENCE for deck B's strongest drop (where a showy
            # gesture lands, _gesture_entry), the transition blends.
            sure = self._landing_confidence(incoming)
            if sure < narrative.landing_floor(self.aggression()):
                mode = "invisible"
                note = f"{note}; showy gated: landing confidence {sure:.2f}"
                self.session_log.write("showy_gated", trigger=incoming.title,
                                       action=f"blend instead: landing confidence {sure:.2f}",
                                       confidence=round(sure, 3))
        seed = zlib.crc32(
            f"{self.set_seed}|{outgoing.track_id if outgoing else ''}|"
            f"{incoming.track_id}|{len(self.shape_history)}".encode()
        )

        def accept(params, capped: bool = True):
            if capped and cap is not None and float(params.length_bars) > cap + 1e-6:
                return False, f"longer than {cap:.0f} bars at {set_bpm:.0f} BPM"
            ok, why = self.supervisor.validate_transition_params(
                dict(params.to_schema()), incoming, outgoing
            )
            return ok is not None, why

        generated = transition.generate_transition(
            ctx, mode, seed, self.shape_history, accept,
            family_weights=self._family_weights_now(),
        )
        if cap is not None:
            if generated is None:
                generated = transition.generate_transition(
                    dataclasses.replace(ctx, max_bars=None), mode, seed, self.shape_history,
                    lambda p: accept(p, capped=False),
                    family_weights=self._family_weights_now(),
                )
                note = f"{note}; tempo zone cap {cap:.0f} bars relaxed: no shorter shape passed"
            else:
                note = f"{note}; tempo zone {set_bpm:.0f} BPM: at most {cap:.0f} bars"
        if generated is None:
            return preset, "preset", f"{note}; no generated shape passed the supervisor"
        # The supervisor rebuilds params from the schema, dropping the name;
        # the generated object is what runs, having passed the same check.
        self._generated_reason = generated.reason
        self._transition_candidates = [
            {"name": n, "score": s, "why": w} for n, s, w in generated.candidates]
        self.session_log.write(
            "transition_generated", trigger=note, action=generated.rule,
            shape=generated.shape, mode=mode, seed=seed, score=generated.score,
            params=generated.params.to_schema(), reason=generated.reason,
            candidates=self._transition_candidates,
            runner_up=next((c for c in self._transition_candidates
                            if c["name"] != generated.params.name), None),
        )
        return generated.params, source, f"{note}; generated {generated.rule} for {generated.reason}"

    def abort_armed_transition(self, trigger: str = "deck paused mid-transition") -> int:
        """Drop a transition that was scheduled but has not fired. Returns count.

        Aborting the crossfade in the engine is not enough on its own: the
        commands that were going to start it are still sitting in the
        scheduler, and they would fire into a mix that is no longer the one
        they were planned for. The incoming LoadTrack is dropped with them,
        because on its own it would start a track playing with nothing to
        blend it into.

        Only touches a transition this session armed, so an operator's queued
        drop onto a deck is left alone.
        """
        if not self._transition_armed:
            return 0
        dropped = self.scheduler.cancel_matching(
            lambda c: isinstance(c, (StartTransition, SwapStems, SetStems))
            or (isinstance(c, LoadTrack) and c.play and not c.is_immediate)
        )
        self._transition_armed = False
        self._cued = None
        if dropped:
            self.session_log.write(
                "transition_aborted",
                trigger=trigger,
                action=f"dropped {len(dropped)} scheduled command(s)",
            )
        return len(dropped)

    def after_stop(self) -> str:
        """Control-thread bookkeeping for a STOP. Call after the command lands.

        The engine has already silenced both decks and put them in a defined
        state. This clears what the engine cannot see: commands still queued,
        which would otherwise fire into a stopped mix, and the autopilot, which
        must not answer a panic by starting a new track over the top of it.

        Deliberately not part of the panic command itself -- that goes straight
        onto the engine queue and shares no code with this layer, which is the
        whole point of the panic path.
        """
        dropped = self.scheduler.cancel_all()
        self._transition_armed = False
        self._cued = None
        self.hold_extra_bars = 0
        self.freeze(True)
        self.session_log.write(
            "stop_recovery",
            trigger="stop",
            action=(
                f"cleared {len(dropped)} queued command(s); decks hold their "
                f"tracks at bar 0 with automation held"
            ),
            dropped=len(dropped),
        )
        return f"Stopped. {len(dropped)} queued command(s) cleared."

    def set_transition_style(self, name: str) -> str:
        """Set the style the next blend uses. Validated, never trusted.

        The one thing the model is allowed to say about transitions is which
        style it wants, so this is the boundary where a name it invented gets
        stopped.
        """
        name = (name or "").strip().lower()
        reason = self.supervisor.validate_transition_style(name)
        if reason is not None:
            return f"Rejected: {reason}"
        self.transition_style = name
        self.session_log.write(
            "transition_style_set",
            trigger=f"style {name}",
            action=f"next transitions use {name}",
        )
        return (
            "Transitions will be chosen by the rules."
            if name == "auto"
            else f"Next transition: {name.replace('_', ' ')}."
        )

    def _live_energy(self) -> float | None:
        """The playing track's 1-10 energy, or None if it has none."""
        live = self.engine.deck(self.live_deck)
        if live.track is None:
            return None
        e = self.energies.get(live.track.analysis.track_id)
        return e["energy"] if e else None

    def energy_target(self) -> float | None:
        """The 1-10 energy the set is aiming for right now, or None."""
        return energy_mod.target_at(self.energy_plan, time.time())

    def energy_tool(self, action: str, params: dict) -> tuple[bool, str]:
        """Apply one energy tool call (set_target_energy, nudge_energy,
        plan_energy_curve). Validated by djai.energy.tool_args; the model
        only names the numbers. Returns (applied, reply)."""
        args, why = energy_mod.tool_args(action, params)
        if args is None:
            return False, f"Rejected: {why}."
        now = time.time()
        base = next((v for v in (self.energy_target(), self._live_energy()) if v is not None),
                    (energy_mod.LOW + energy_mod.HIGH) / 2)
        if action == "set_target_energy":
            self.energy_plan = energy_mod.plan_target(args["level"], now)
            reply = f"Energy target {args['level']:g}."
        elif action == "nudge_energy":
            self.energy_plan = energy_mod.plan_nudge(base, args["delta"], now, args.get("minutes"))
            reply = f"Energy {base:g} -> {self.energy_target():g}" + (
                f" for {args['minutes']:g} minutes, then back to {energy_mod.clamp(base):g}."
                if args.get("minutes") else ".")
        else:
            self.energy_plan = energy_mod.plan_curve(args["points"], base, now)
            reply = "Energy plan: " + ", ".join(
                f"{time.strftime('%H:%M', time.localtime(t))} {v:g}"
                for t, v in self.energy_plan) + "."
        self.energy_jump = args["jump"]
        self.session_log.write("energy_target", trigger=f"{action} {args}", action=reply)
        if not self.energies:
            reply += " No energy data yet: run `python -m djai analyze-energy`."
        return True, reply

    def _phase_arg(self) -> str | None:
        """The set phase as the selector takes it: None when it is auto."""
        return None if self.set_phase == "auto" else self.set_phase

    #: Longest timed phase, in minutes: "build for 20 minutes", not for a night.
    PHASE_MAX_MINUTES: float = 240.0

    def set_set_phase(self, name: str, minutes: float | None = None) -> str:
        """Set where the set is. Validated here; the model may only name one.

        With ``minutes``, the phase lasts that long and the one before it comes
        back ("build energy for 20 minutes"). The selector moves one
        intensity step per track in a build or cool-down, which is the
        research's "change energy by one level at a time" (Mixed In Key;
        docs/dj_research.md section 7).
        """
        from djai.selector import SET_PHASES

        name = (name or "").strip().lower()
        if name not in SET_PHASES + ("auto",):
            return (
                f"Rejected: set phase {name!r} is not one of "
                f"{', '.join(SET_PHASES)}, or auto."
            )
        if minutes:
            minutes = max(1.0, min(self.PHASE_MAX_MINUTES, float(minutes)))
            # A timed phase on top of a timed phase returns to the first one's
            # starting point, not to the phase it interrupted.
            back = self._phase_until[1] if self._phase_until else self.set_phase
            self._phase_until = (time.monotonic() + minutes * 60.0, back)
        else:
            self._phase_until = None
        self.set_phase = name
        self.session_log.write(
            "set_phase",
            trigger=f"phase {name}",
            action=(
                "tracks chosen with no intensity target" if name == "auto"
                else f"next picks aim for a {name} intensity"
            ),
        )
        if name == "auto":
            return "Set phase off: tracks are chosen without an intensity target."
        if self._phase_until is not None:
            return (f"Set phase: {name} for {minutes:.0f} minutes, then back to "
                    f"{self._phase_until[1]}. The next pick aims for it.")
        return f"Set phase: {name}. The next pick aims for it."

    # --- hot cues -------------------------------------------------------------
    #
    # A hot cue is a stored marker inside a track that playback can jump to.
    # It has nothing to do with the cue OUTPUT, which is the headphone monitor
    # channel; the two are kept apart in the names for exactly that reason.

    def _persist_hot_cues(self, analysis: TrackAnalysis) -> None:
        """Write the track's sidecar back so cues survive a restart."""
        try:
            an.write_sidecar(analysis, self.cache_dir)
        except OSError as exc:
            self.notify(f"[hot cue] could not save to the sidecar: {exc}")

    def hot_cues(self, deck_name: str) -> list[dict]:
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return []
        return list(deck.track.analysis.hot_cues)

    def set_hot_cue(self, deck_name: str, index: int, label: str = "") -> str:
        """Store the deck's current playhead as hot cue ``index``."""
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return f"Deck {deck_name.upper()} is empty."
        if not 1 <= int(index) <= an.MAX_HOT_CUES:
            return f"Hot cue index must be 1..{an.MAX_HOT_CUES}."
        analysis = deck.track.analysis
        seconds = deck.position / SAMPLE_RATE
        cue = an.make_hot_cue(int(index), seconds, label or f"cue {index}")
        cues = [c for c in analysis.hot_cues if c.get("index") != int(index)]
        cues.append(cue)
        cues.sort(key=lambda c: c["index"])
        analysis.hot_cues = cues
        self._persist_hot_cues(analysis)
        self.session_log.write(
            "hot_cue_set", deck=deck_name, track=analysis.title,
            trigger=f"set hot cue {index}",
            action=f"stored at {seconds:.2f}s",
        )
        return f"Hot cue {index} set at {seconds:.1f}s on deck {deck_name.upper()}."

    def clear_hot_cue(self, deck_name: str, index: int) -> str:
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return f"Deck {deck_name.upper()} is empty."
        analysis = deck.track.analysis
        before = len(analysis.hot_cues)
        analysis.hot_cues = [
            c for c in analysis.hot_cues if c.get("index") != int(index)
        ]
        if len(analysis.hot_cues) == before:
            return f"Deck {deck_name.upper()} has no hot cue {index}."
        self._persist_hot_cues(analysis)
        self.session_log.write(
            "hot_cue_cleared", deck=deck_name, track=analysis.title,
            trigger=f"clear hot cue {index}", action="removed",
        )
        return f"Hot cue {index} cleared on deck {deck_name.upper()}."

    def jump_to_hot_cue(self, deck_name: str, index: int) -> str:
        """Jump the deck's playhead to a hot cue, on the grid.

        Two rules, both load-bearing. The landing point is snapped to the
        nearest downbeat, because a cue that fires half a bar out is worse than
        no cue. And on a deck that is playing, the jump itself is scheduled for
        that deck's next downbeat, so it leaves on a bar line and lands on a
        bar line -- which is what keeps its phase relationship to the master
        clock intact rather than displacing it by the jump distance.

        Refused outright mid-transition: the crossfade is driving both decks'
        gains against a fixed length, and moving one of them under it produces
        a blend of two different places in the same track.
        """
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return f"Deck {deck_name.upper()} is empty."
        analysis = deck.track.analysis
        cue = next(
            (c for c in analysis.hot_cues if c.get("index") == int(index)), None
        )
        if cue is None:
            return f"Deck {deck_name.upper()} has no hot cue {index}."

        if self.engine.deck_in_transition(deck_name) or self.engine.transition_active:
            self.session_log.write(
                "hot_cue_refused", deck=deck_name, track=analysis.title,
                trigger=f"jump to hot cue {index}",
                action="refused: a transition is in flight",
            )
            self.notify(
                f"[hot cue] jump refused - deck {deck_name.upper()} is "
                f"mid-transition"
            )
            return f"Refused: deck {deck_name.upper()} is mid-transition."

        target_s = an.cue_seconds(cue)
        if analysis.downbeats:
            target_s = min(analysis.downbeats, key=lambda d: abs(d - target_s))
        start_frame = int(round(target_s * SAMPLE_RATE))

        if deck.playing:
            at_deck = phrase.next_downbeat(deck)
            execute_at = self._engine_frame_at(deck, at_deck
            )
        else:
            execute_at = IMMEDIATE

        cmd = LoadTrack(
            deck=deck_name, track=deck.track, start_frame=start_frame,
            rate=deck.rate, play=deck.playing, execute_at=execute_at,
            origin=f"hot_cue:{index}",
        )
        if self.supervisor.validate(cmd) is not None:
            return f"Hot cue {index} was rejected by the supervisor."
        self.scheduler.submit(cmd)
        self.session_log.write(
            "hot_cue_jump", deck=deck_name, track=analysis.title,
            trigger=f"jump to hot cue {index}",
            action=(
                f"snapped to downbeat at {target_s:.2f}s"
                + ("" if not deck.playing else ", on this deck's next downbeat")
            ),
        )
        return (
            f"Deck {deck_name.upper()} -> hot cue {index} "
            f"({cue.get('label', '')}) at {target_s:.1f}s."
        )

    # --- beat grid correction -------------------------------------------------
    #
    # A person's correction of a track's tempo or bar line, persisted with
    # `grid_manually_corrected` so analysis never overwrites it. Tempo changes
    # are refused while the deck is in a blend: the other deck is matched to
    # this one's grid, and rewriting it mid-mix would break the sync. Every
    # refusal starts with "Refused" so the UI can tell one from a result.

    def _grid_deck(self, deck_name: str) -> tuple[Any, str | None]:
        if deck_name not in ("a", "b"):
            return None, f"Refused: unknown deck {deck_name!r}."
        deck = self.engine.deck(deck_name)
        if deck.track is None:
            return None, f"Refused: deck {deck_name.upper()} is empty."
        return deck, None

    def _blending(self, deck: Any) -> bool:
        other = self.engine.deck("b" if deck.name == "a" else "a")
        return bool(deck.playing and other.playing)

    def _apply_grid(self, deck: Any, bpm: float, first_downbeat: float, what: str) -> str:
        analysis = deck.track.analysis
        before = analysis.bpm
        an.regrid(analysis, bpm, first_downbeat)
        self._persist_hot_cues(analysis)  # writes the whole cache entry
        # A corrected master deck retunes the beat clock, and every phase
        # baseline captured against the old grid is dropped.
        self.engine.retune_master(deck.name)
        self.supervisor.forget_baseline("a")
        self.supervisor.forget_baseline("b")
        self.session_log.write(
            "grid_corrected",
            deck=deck.name,
            track=analysis.title,
            trigger=what,
            action=(
                f"{before:.3f} -> {analysis.bpm:.3f} BPM, "
                f"bar 1 at {analysis.first_downbeat:.3f}s"
            ),
        )
        return (
            f"Deck {deck.name.upper()} grid {what}: {analysis.bpm:.2f} BPM, "
            f"bar 1 at {analysis.first_downbeat:.3f}s. Saved."
        )

    def _refuse_mid_blend(self, deck: Any) -> str | None:
        if self._blending(deck):
            return (
                f"Refused: deck {deck.name.upper()} is in a blend. Change its "
                "tempo when it plays alone or is stopped; nudge works any time."
            )
        return None

    def _tempo_change(self, deck_name: str, factor: float, what: str) -> str:
        deck, refused = self._grid_deck(deck_name)
        if refused is None:
            refused = self._refuse_mid_blend(deck)
        if refused is not None:
            return refused
        analysis = deck.track.analysis
        bpm = analysis.bpm * factor
        if not 20.0 <= bpm <= 400.0:
            return f"Refused: {bpm:.1f} BPM is not a usable tempo."
        return self._apply_grid(deck, bpm, analysis.first_downbeat, what)

    def grid_halve(self, deck_name: str) -> str:
        return self._tempo_change(deck_name, 0.5, "halved")

    def grid_double(self, deck_name: str) -> str:
        return self._tempo_change(deck_name, 2.0, "doubled")

    def grid_nudge(self, deck_name: str, ms: float) -> str:
        """Shift every bar line by ``ms``. Allowed mid-blend: tempo is unchanged."""
        deck, refused = self._grid_deck(deck_name)
        if refused is not None:
            return refused
        ms = float(ms)
        if not abs(ms) <= 1000.0:  # also refuses NaN
            return "Refused: nudge by at most 1000 ms."
        analysis = deck.track.analysis
        return self._apply_grid(
            deck, analysis.bpm, analysis.first_downbeat + ms / 1000.0,
            f"nudged {ms:+.0f} ms",
        )

    def grid_set_downbeat(self, deck_name: str, seconds: float) -> str:
        """Put bar 1 at ``seconds``: the draggable handle in the grid view."""
        deck, refused = self._grid_deck(deck_name)
        if refused is not None:
            return refused
        seconds = float(seconds)
        analysis = deck.track.analysis
        if not 0.0 <= seconds <= analysis.duration_s:
            return "Refused: bar 1 has to be inside the track."
        return self._apply_grid(
            deck, analysis.bpm, seconds, f"bar 1 moved to {seconds:.3f}s"
        )

    def grid_tap(self, deck_name: str) -> str:
        """One tap. From the eighth steady tap on, each one sets the tempo."""
        deck, refused = self._grid_deck(deck_name)
        if refused is not None:
            return refused
        now = time.monotonic()
        taps = self._taps.setdefault(deck_name, [])
        if taps and now - taps[-1] > TAP_RESET_S:
            taps.clear()
        taps.append(now)
        del taps[:-32]
        bpm = an.bpm_from_taps(taps)
        if bpm is None:
            if len(taps) < an.MIN_TAPS:
                return f"Tap {len(taps)}/{an.MIN_TAPS}: keep tapping on the beat."
            return "Taps are uneven - keep tapping steadily."
        refused = self._refuse_mid_blend(deck)
        if refused is not None:
            return refused
        return self._apply_grid(
            deck, bpm, deck.track.analysis.first_downbeat,
            f"tapped ({len(taps)} taps)",
        )

    # --- transitions ---------------------------------------------------------

    @staticmethod
    def _drop_at_handover(track_b, entry_frame_b: float, bars: float) -> int | None:
        """An earlier entry, when deck B would enter on a real drop.

        Round 2 (R1). Deck B enters a whole number of 8-bar phrases before
        that drop -- as many as the blend and the track's own start allow --
        so the drop lands at the hand-over, or, when the intro is shorter than
        the blend, on a phrase line inside it (Animals: 16 bars of intro in a
        24-bar blend puts its drop on bar 16, the bass swap's bar). None when
        the entry is not within a bar of a real drop, less than 8 bars fit
        before it, or ``config.TRANSITION_DROP_AT_HANDOVER`` is off.
        """
        if not config.TRANSITION_DROP_AT_HANDOVER or bars <= 0 or track_b.bpm <= 0:
            return None
        bar_frames = 4 * 60.0 / track_b.bpm * SAMPLE_RATE
        first = float(track_b.first_downbeat) * SAMPLE_RATE
        for drop in Session._drop_frames(track_b):
            if abs(drop - entry_frame_b) > bar_frames or not Session._is_real_drop(track_b, drop):
                continue
            room = (drop - first) / bar_frames + 1e-6
            lead = min(float(bars), 8.0 * math.floor(room / 8.0))
            lead = 8.0 * math.floor(lead / 8.0)
            return int(round(drop - lead * bar_frames)) if lead >= 8.0 else None
        return None

    @staticmethod
    def _drop_entry_frame(track_b, lead_bars: float) -> int | None:
        """Where deck B enters so its drop lands ``lead_bars`` into the window.

        The strongest real drop that leaves room for the run-up before it and
        the usual runway after it, or None; between drops within
        :data:`DROP_TIE_DB` of the strongest, the earliest. The runway rule is
        the one both other routes into a deck obey; a drop-aligned entry is a
        third route, and a deck that enters near its own mix-out runs out into
        dead air.

        Strongest, not earliest (ear check #2, #2, "needs a better place to
        transition into"): Animals' first drop (bar 16, +9 dB) is heard as
        more build-up next to its big ones (60 and 104, +11 dB).

        Shared by placement and by track selection, so a track picked for its
        drop is judged by exactly the rule that will later place it.
        """
        if track_b.bpm <= 0:
            return None
        bar_frames = 4 * 60.0 / track_b.bpm * SAMPLE_RATE
        usable = []
        for position in Session._drop_frames(track_b):
            if not Session._is_real_drop(track_b, position):
                continue  # a build-up must resolve into a drop (7a D19)
            entry = int(round(position - lead_bars * bar_frames))
            if entry < 0:
                continue
            if not transition.entry_has_runway(track_b, entry / SAMPLE_RATE):
                continue
            usable.append((Session._drop_rise(track_b, position), entry, position))
        if config.DROP_NEEDS_LEVEL:
            # D39 (pair 14): the detector's sure drop at I Want You's bar 24 is
            # its kick coming back, 4 bars under the median; the bassline lands
            # at 32. A drop the track is quieter after is passed over while
            # another qualifies.
            level = Session._beat_levels(track_b)
            loud = [u for u in usable if level.size == 0 or float(
                level[Session._beat_at(track_b, u[2]):][:16].mean()) >= Session.DROP_AFTER_DB]
            usable = loud or usable
        if not usable:
            return None
        top = max(u[0] for u in usable)
        return min(u[1] for u in usable if u[0] >= top - Session.DROP_TIE_DB)

    @staticmethod
    def _drop_frames(track) -> list[float]:
        """Every drop in a track, in deck frames, earliest first.

        The markers, snapped (:meth:`_snapped_markers`). djai-perform Phase 2
        adds the drops they miss: :func:`djai.structure.drops` at
        ``DROP_ADD_CONFIDENCE`` or more, on a phrase line, more than 4 bars
        from any marker (``STRUCTURE_DROPS=0``: markers only).
        """
        found = Session._snapped_markers(track)
        if not config.STRUCTURE_DROPS:
            return found
        from djai import structure

        bar = 4 * 60.0 / track.bpm * SAMPLE_RATE if track.bpm > 0 else SAMPLE_RATE * 2
        extra = [d.frame for d in structure.drops(track, config.DROP_ADD_CONFIDENCE)
                 if d.evidence.get("grid", 0.0) >= 1.0
                 and all(abs(d.frame - f) > 4 * bar for f in found)]
        return sorted(found + extra)

    @staticmethod
    def _marked_drop_frames(track) -> list[float]:
        """Labelled drop sections (Phase 3 structure) and hot cues labelled
        "drop", merged: a section start within a bar of a cue is the same
        drop, and the cue's position is kept. Unsnapped."""
        cues = sorted(
            float(c["sample_position"])
            for c in (getattr(track, "hot_cues", None) or [])
            if c.get("label") == "drop"
        )
        bar_frames = 4 * 60.0 / track.bpm * SAMPLE_RATE if track.bpm > 0 else SAMPLE_RATE * 2
        found = list(cues)
        # Where a drop begins (djai.sections.drop_entries): the beat coming
        # back in, not every section boundary inside a run of full beat.
        for section in sections_mod.drop_entries(getattr(track, "sections", None) or []):
            frame = float(phrase.frame_at_bar(track, float(section["start_bar"])))
            if frame >= 0 and all(abs(frame - c) > bar_frames for c in found):
                found.append(frame)
        return found

    @staticmethod
    def _snapped_markers(track) -> list[float]:
        """The markers, snapped to where the level jumps, one per bar and a half."""
        bar_frames = 4 * 60.0 / track.bpm * SAMPLE_RATE if track.bpm > 0 else SAMPLE_RATE * 2
        found = Session._marked_drop_frames(track)
        # Markers within a bar and a half are one drop; the one where the
        # level jumps most is kept (Wild Ones: labelled 96, cued 97, loud from
        # 97 -- aligned on 96, its build's last bar was cut; ear check #2, #2).
        snapped: list[float] = []
        for frame in sorted(Session._snap_drop(track, f) for f in found):
            near = [s for s in snapped if abs(frame - s) <= 1.5 * bar_frames]
            if not near:
                snapped.append(frame)
            elif Session._drop_rise(track, frame) > Session._drop_rise(track, near[0]):
                snapped[snapped.index(near[0])] = frame
        return sorted(snapped)

    @staticmethod
    def _beat_levels(track) -> np.ndarray:
        """dB per beat against the track's median beat (empty when unmeasured)."""
        rms = np.asarray(getattr(track, "beat_rms", None) or [], dtype=float)
        n = min(rms.size, len(getattr(track, "beats", None) or []))
        if n < 8:
            return np.zeros(0)
        rms = rms[:n]
        return 20.0 * np.log10(np.maximum(rms, 1e-9) / (float(np.median(rms)) or 1.0))

    @staticmethod
    def _rise_at(level: np.ndarray, b: int) -> float:
        """dB the four beats from ``b`` stand over the four before it."""
        if b < 4 or b + 4 > level.size:
            return 0.0
        return float(level[b:b + 4].mean() - level[b - 4:b].mean())

    @staticmethod
    def _beat_at(track, frame: float) -> int:
        beats = np.asarray(track.beats, dtype=float)
        return int(np.argmin(np.abs(beats * SAMPLE_RATE - frame))) if beats.size else 0

    @staticmethod
    def _snap_drop(track, frame: float) -> float:
        """A drop marker moved to the beat where the room hears the drop.

        7a D15, at beat resolution since D18. The beat within
        :data:`DROP_SNAP_BARS` bars whose next four beats stand most over the
        four before, when that rise is at least :data:`DROP_SNAP_DB`; the
        marker itself otherwise. Rock My Body: labelled 8, cued 11, loud from
        10. Animals' drop is a beat after its bar line (16.25): aligned on the
        bar, Wild Ones dropped into Animals' last beat of build-up (ear check
        #2, #2: "drop from first track is met with a build up").
        """
        level = Session._beat_levels(track)
        if level.size == 0:
            return frame
        at = Session._beat_at(track, frame)
        span = 4 * Session.DROP_SNAP_BARS
        best, rise = None, Session.DROP_SNAP_DB
        for b in range(max(4, at - span), min(level.size - 4, at + span) + 1):
            r = Session._rise_at(level, b)
            if r >= rise:
                best, rise = b, r
        return frame if best is None else float(track.beats[best]) * SAMPLE_RATE

    @staticmethod
    def _drop_rise(track, frame: float) -> float:
        """dB the level rises into the beat at ``frame``."""
        return Session._rise_at(Session._beat_levels(track), Session._beat_at(track, frame))

    #: A real drop (7a D19/D21): its level rises at least this much ...
    DROP_REAL_DB: float = 5.0
    #: ... into four bars at least this far over the track's median beat.
    #: She Makes Me Go's "drops" are 3.7 dB from a loud intro, or 6.6 dB into
    #: -1.3 dB: ear check #2, #6, "a build up into a low energy part".
    DROP_AFTER_DB: float = 0.0
    #: Drops this close to the strongest count as equal; the earliest wins.
    DROP_TIE_DB: float = 1.0

    @staticmethod
    def _is_real_drop(track, frame: float) -> bool:
        if config.STRUCTURE_DROPS:
            from djai import structure

            if structure.drop_confidence(track, frame) >= config.DROP_ADD_CONFIDENCE:
                return True  # the detector is sure, whatever the loudness rule says
        level = Session._beat_levels(track)
        if level.size == 0:
            return True  # unmeasured: the marker is all there is
        b = Session._beat_at(track, frame)
        after = level[b:b + 16]
        return (Session._rise_at(level, b) >= Session.DROP_REAL_DB
                and after.size > 0 and float(after.mean()) >= Session.DROP_AFTER_DB)

    #: The shortest run-up to an aligned drop: an 8-bar phrase, so deck B
    #: enters on its phrase line (7a D11, ear check #2, #1: a 4-bar backspin
    #: entered Rock My Body at bar 4 of its 8-bar intro, "in the middle of a
    #: phrase"). A shorter design is stretched to it, as placement already
    #: stretches and shortens designs.
    DROP_LEAD_MIN_BARS: int = 8

    @staticmethod
    def _drop_lead_bars(params, bars: float) -> float:
        """Bars from the window's start to the moment the drops coincide.

        A double drop lines them up at the start, because the window IS the
        passage where they play together; everything else at the end.
        """
        return 0.0 if params.double_drop_bars > 0 else float(bars)

    def _plan_drop_aligned(
        self, live, track_b, params, bars: float
    ) -> "phrase.TransitionPlan | None":
        """Place a window so both tracks' drops land on the same frame.

        ``align_mode="drop"`` is the whole of what makes `drop_swap` and
        `double_drop` the things they are, and this is the only code that works
        out where such a window goes. The supervisor has already refused any
        design that asks for it without a drop hot cue on both tracks, so the
        cues can be relied on to exist; the model never sees either position.

        A double drop wants the two drops to coincide at the START of the
        window, because the window IS the passage where they play together.
        Everything else wants them at the END: the drop is the arrival that the
        run-up has been building towards.

        Every drop cue on each track is a candidate, earliest first. Deck A's
        must still be far enough ahead, pass the supervisor's early-start
        guard, and leave the window finished before A's mix-out. Deck B's must
        leave room for the run-up before it and the usual runway after it.

        Returns None when no pair qualifies, so the caller can fall back to
        phrase placement and say that it did.
        """
        analysis_a = live.track.analysis
        if analysis_a.bpm <= 0 or track_b.bpm <= 0:
            return None

        drops = self._drop_frames

        # Drop-aligned placement has its own, lower guard -- and only it does.
        from djai.supervisor import DROP_ALIGNED_MIN_START_FRACTION

        lead_bars = self._drop_lead_bars(params, bars)
        if 0 < lead_bars < self.DROP_LEAD_MIN_BARS:
            lead_bars = bars = float(self.DROP_LEAD_MIN_BARS)
        bar_frames_a = 4 * 60.0 / analysis_a.bpm * SAMPLE_RATE
        total_a = analysis_a.duration_s * SAMPLE_RATE
        # Deck A's blend end: its outro's start, else mix-out (7a D13).
        mix_out_a = phrase.frame_at_bar(analysis_a, phrase.blend_end_bar(analysis_a))

        # Deck A: the first drop whose window can still be had. Tracks often
        # carry more than one, and the autopilot arms late in a track, so the
        # first drop has usually gone by -- found in a soak, where a double drop
        # gave up on a passed drop at bar 38 with a usable one waiting at bar 85.
        start_frame = None
        drop_bar_a = 0
        for position in drops(analysis_a):
            # Snapped to the downbeat nearest the marker. A drop cue normally
            # sits on one already; rounding keeps it there when it is a few
            # milliseconds off, rather than shifting the window by a beat.
            # To the beat, not the bar (7a D18): a drop a beat after its bar
            # line is met by deck B's on that beat.
            candidate_bar = round(phrase.bar_at_frame(analysis_a, position) * 4) / 4
            candidate = int(round(
                phrase.frame_at_bar(analysis_a, candidate_bar - lead_bars)
            ))
            # A bar of slack, so there is room for the command to be queued and
            # quantised before the frame it is meant to fire on.
            if candidate < live.position + bar_frames_a:
                continue
            # The supervisor refuses an automatic transition that starts too
            # early in the outgoing track. For drop-aligned placement that
            # guard is relaxed to its floor, and no further; a window below the
            # floor is passed over here instead.
            if total_a > 0 and candidate / total_a < DROP_ALIGNED_MIN_START_FRACTION:
                continue
            # And deck A has to still be playing when the window closes.
            if mix_out_a > 0 and candidate + bars * bar_frames_a > mix_out_a:
                continue
            start_frame, drop_bar_a = candidate, candidate_bar
            break
        if start_frame is None:
            return None

        entry_frame_b = self._drop_entry_frame(track_b, lead_bars)
        if entry_frame_b is None:
            return None
        return phrase.TransitionPlan(
            start_frame=start_frame,
            bars=bars,
            entry_frame_b=entry_frame_b,
            reason=(
                f"drops aligned: deck {self.live_deck.upper()} at bar "
                f"{drop_bar_a}, incoming from {entry_frame_b / SAMPLE_RATE:.1f}s"
            ),
        )

    def arm_transition(
        self, origin: str = "autopilot", at_next_phrase: bool = False,
        at_bars: int | None = None,
    ) -> int | None:
        """Schedule the bass swap so it *finishes* at the live deck's mix-out.

        Placement comes from :func:`djai.phrase.plan_transition`, which works
        backwards from mix-out. It is deliberately not
        :func:`~djai.phrase.next_phrase_boundary`: that answers "when is the
        next musically valid moment", and scheduling forwards from whenever a
        track happened to be selected is what left hand-offs anywhere between
        84% and 102% of the outgoing track.

        Returns the engine frame it will fire at, or None if it could not be
        armed.
        """
        self._complete_handover()
        live = self.engine.deck(self.live_deck)
        idle_name = self.cued_deck()
        incoming = self._cued
        if live.track is None or incoming is None:
            return None
        if self.engine.frames_played < self._extending_until:
            return None  # a section extension's jumps are still to play (P3)

        # Style first: it decides how long the blend is, and the length is an
        # input to placement, not something that can be retrofitted after it.
        # The tempo path is recomputed here rather than reused from the cue:
        # a ride scheduled then may have partly or wholly landed by now, and
        # the master clock is what says where the mix actually is.
        path = self.tempo_path_to(incoming.analysis)
        # The tempo the clock will be counting when the blend starts, which
        # after a ride still in flight is not the one it counts now. Arming
        # against today's number and blending at tomorrow's is how the two
        # decks walk apart while they are both audible.
        master_bpm = self._planned_master_bpm() or (
            live.track.analysis.bpm * max(live.rate, 1e-6)
        )
        ratio = path.ratio if path.blendable else 1.0
        counted = incoming.analysis.bpm * ratio
        matched_rate = master_bpm / counted if counted > 0 else 1.0
        limit = config.MAX_STRETCH_RATIO
        rate_b = min(max(matched_rate, 1.0 - limit), 1.0 + limit)
        # What is left after the deck has stretched as far as it may: the ride
        # in flight closes the rest, and this is the gap a style rule should
        # judge rather than the raw difference between two printed tempos.
        residual = (
            abs(counted * rate_b - master_bpm) / master_bpm if master_bpm > 0 else 1.0
        )
        choice = transition.choose_transition(
            live, incoming.analysis,
            {"style": self.transition_style,
             "bpm_delta": residual if path.blendable else None,
             **self._energy_pair(live.track.analysis, incoming.analysis)},
        )
        if path.blendable and residual > config.STRETCH_DEADBAND and choice.style != "cut":
            # The incoming deck is at the stretch limit and the ride did not
            # close the rest, so the two decks would play at different tempos
            # all the way through the blend. The supervisor's nudges (0.5% at
            # most) cannot hold that: San Frandisco at 0.92 against 0.907 drifted
            # 228-250 ms and was resynced every bar. Such a gap is ridden or cut
            # (Phase 7a step 4d), never blended out of step.
            choice = choice._replace(
                style="cut",
                rule=(f"BPM delta {residual:.1%} left at the stretch limit after the "
                      "ride; the decks cannot stay in phase through a blend"),
            )

        # Safety beats the designer, unconditionally. A weak grid or a tempo
        # gap too wide to blend forces a cut whatever anyone asked for.
        safety_forced = choice.style == "cut" and (
            "grid confidence" in choice.rule or "BPM delta" in choice.rule
        )
        conservative = self._conservative.get(incoming.analysis.track_id)
        self._generated_reason = None
        self._style_refusal = None
        if conservative is not None:
            # An operator's cue the grid or the tempo cannot hold a long blend
            # on: an echo out into its clean mix-in, never a cut (Phase 3.2).
            safety_forced = False
            params = transition.preset_params("echo_out")
            source, design_note = "cue", conservative
            choice = choice._replace(style="echo_out", rule=f"operator cue: {conservative}")
        elif at_bars and not safety_forced:
            # "Play now": a short showy gesture, generated like any other.
            ctx = self._pair_context(choice, incoming.analysis, residual)
            outgoing = live.track.analysis
            short = transition.generate_transition(
                ctx, "showy", len(self.shape_history), self.shape_history,
                lambda prm: (
                    prm.length_bars <= at_bars and self.supervisor.validate_transition_params(
                        prm.to_schema(), incoming.analysis, outgoing)[0] is not None, ""),
                family_weights=self.family_weights,
            )
            params = short.params if short else transition.preset_params("echo_out")
            source, design_note = "play_now", (short.rule if short else "echo_out preset")
            self._generated_reason = short.reason if short else None
        else:
            params, source, design_note = self._params_for(
                choice, incoming.analysis, safety_forced,
                residual if path.blendable else 0.0,
            )
        # Phase 7b: every transition says why. A generated shape carries its
        # reason; any other -- the operator's, the LLM's, a preset, a safety
        # cut -- is logged as an override of the reason the pair has.
        why = self._generated_reason or transition.transition_reason(
            self._pair_context(choice, incoming.analysis, residual))[0]
        override = None if self._generated_reason else f"{params.name} ({source})"
        if params.name == "cut":
            choice = choice._replace(style="cut")

        #: Set when the window was placed by lining the two tracks' drops up,
        #: which also settles where deck B enters: the cue-based entry rules
        #: below must not then move it.
        drop_aligned = False

        if choice.style == "cut":
            # A hard switch belongs on a bar line, not at the end of a fade
            # that is not happening. One block, on the next downbeat.
            plan = phrase.TransitionPlan(
                start_frame=phrase.next_downbeat(live),
                bars=0.0,
                entry_frame_b=phrase.phrase_entry_frame(incoming.analysis),
            )
        else:
            # The design's own length, which is an INPUT to placement. Where
            # the transition sits is still worked out backwards from mix-out by
            # plan_transition; nothing here decides that.
            requested_bars = params.length_bars + self.hold_extra_bars
            if self.timing_bias_bars:
                # Learned from "too early" / "too late": a shorter blend, planned
                # back from mix-out, starts later. Never shorter than the floor
                # a blend needs, nor than the design itself asked for.
                floor = min(phrase.MIN_TRANSITION_BARS, params.length_bars)
                requested_bars = max(floor, requested_bars + self.timing_bias_bars)
            if at_bars:
                # The next line of `at_bars` bars at least a bar away: close
                # enough to be "now", far enough to schedule on a bar line.
                analysis_a = live.track.analysis
                bar = phrase.bar_at_frame(analysis_a, live.position)
                target = (math.floor(bar / at_bars) + 1) * at_bars
                if target - bar < 1.0:
                    target += at_bars
                plan = phrase.TransitionPlan(
                    start_frame=int(round(phrase.frame_at_bar(analysis_a, target))),
                    bars=params.length_bars,
                    entry_frame_b=phrase.phrase_entry_frame(incoming.analysis),
                    reason=f"play now: next {at_bars}-bar line",
                )
            elif at_next_phrase:
                # "Go now": the user asked, so this is an alignment question,
                # not a placement one. Next musically valid moment, requested
                # length, mix-out ignored. This is the only caller of
                # next_phrase_boundary, and it stays that way.
                plan = phrase.TransitionPlan(
                    start_frame=phrase.next_phrase_boundary(live),
                    bars=requested_bars,
                    entry_frame_b=phrase.phrase_entry_frame(incoming.analysis),
                )
            elif params.align_mode == "drop":
                plan = self._plan_drop_aligned(live, incoming.analysis, params,
                                               requested_bars)
                if plan is None and params.name in transition.DROP_STYLES:
                    # A drop swap with no drops to line up is not one: play the
                    # stated alternative, on a phrase, and say so (P1.3).
                    alt = transition.DROP_STYLE_ALTERNATIVE
                    self._style_refusal = (
                        f"{params.name} needs both tracks' drops lined up and none could be; "
                        f"{alt} on a phrase instead")
                    params = transition.preset_params(alt)
                    design_note = f"{design_note}; {self._style_refusal}"
                    requested_bars = params.length_bars + self.hold_extra_bars
                    plan = phrase.plan_transition(
                        live, incoming.analysis, requested_bars
                    )
                elif plan is None:
                    # Say so rather than running a "drop swap" that is not one.
                    align_note = "drop alignment unavailable, placed on a phrase"
                    design_note = f"{design_note}; {align_note}"
                    self.notify(f"[autopilot] {align_note}")
                    plan = phrase.plan_transition(
                        live, incoming.analysis, requested_bars
                    )
                else:
                    drop_aligned = True
            else:
                plan = None
                if (
                    self.transition_style == "auto"
                    and live.track.analysis.sections_labelled("drop")
                    and incoming.analysis.sections_labelled("drop")
                ):
                    # Both tracks have labelled drops: the default is drop to
                    # drop. Falls through to outro-over-intro / mix-out
                    # placement when no pair of drops can be lined up.
                    plan = self._plan_drop_aligned(
                        live, incoming.analysis, params, requested_bars
                    )
                    if plan is not None:
                        drop_aligned = True
                if plan is None:
                    plan = phrase.plan_transition(
                        live, incoming.analysis, requested_bars
                    )
        if plan is None:
            return None

        execute_at = self._engine_frame_at(live, plan.start_frame
        )
        bpm = self.engine.master_bpm or live.track.analysis.bpm
        if choice.style == "cut":
            bars = 0.0
            total_frames = self.engine.blocksize
        else:
            bars = plan.bars if plan.bars > 0 else transition.TRANSITION_BARS
            # A blend never outlasts deck B's audio: a 30-second clip under a
            # 52-second blend ran out mid-blend and left the room near-silent
            # (eval pair 20, operator: "a clear silence -- that's a hole").
            room = self._room_on_deck_b(incoming.analysis, plan.entry_frame_b, bpm)
            if bars > room:
                fit = max(1.0, float(room))
                design_note = (f"{design_note}; blend shortened {bars:g} -> {fit:g} bars: "
                               f"deck B has only that much audio after its entry")
                self.session_log.write("blend_fitted", trigger=params.name,
                                       action=f"{bars:g} -> {fit:g} bars, deck B's track is short")
                bars = fit
            total_frames = transition.transition_frames(
                bpm, SAMPLE_RATE, transition_bars=bars
            )

        # Entry method: where deck B starts from. Independent of the curve.
        # A designed entry_point wins over the rule-based one, having already
        # been checked against the cues this track actually has.
        entry_frame_b = plan.entry_frame_b
        entry_note = "its mix_in"
        #: Why this placement may leave the two decks' phrases out of step
        #: (round 4): set by every rule that moves a deck on purpose.
        phrase_break = None
        designed_cue = None if drop_aligned else params.hot_cue_index()
        cue_index = designed_cue
        if drop_aligned:
            entry_note = (
                f"{entry_frame_b / SAMPLE_RATE:.1f}s, placed so its drop lands "
                f"on deck {self.live_deck.upper()}'s"
            )
        elif choice.entry == "cue_jump_in" and cue_index is None:
            cue_index = choice.hot_cue_index
        if cue_index is not None:
            cue = next(
                (c for c in incoming.analysis.hot_cues
                 if c.get("index") == cue_index),
                None,
            )
            if cue is not None:
                entry_frame_b = int(cue["sample_position"])
                phrase_break = "a hot cue entry"
                entry_note = (
                    f"hot cue {cue['index']} ({cue.get('label', '')}) at "
                    f"{entry_frame_b / SAMPLE_RATE:.1f}s"
                )

        # Phase 7b (#9): a short exit gesture -- a backspin, a brake, an echo
        # out -- hands over to deck B's strongest moment, not its intro. A
        # spin out of Got 2 Luv U's last chorus into When You Gonna Give It
        # Up's intro was "the placement of the transition" (operator). A cue
        # the design named itself still wins.
        gesture_aligned = False
        if (choice.style != "cut" and bars > 0 and not drop_aligned and designed_cue is None
                and not at_bars and not at_next_phrase):
            aligned = self._gesture_entry(params, incoming.analysis, bars)
            if (aligned is None and config.TRANSITION_CUT_INTO_DROP
                    and params.name in transition.CUT_STYLES):
                # Round 3: a gesture that cuts lands deck B on its strongest
                # drop, operator's named style or not.
                entry = Session._drop_entry_frame(incoming.analysis, float(bars))
                if entry is not None:
                    aligned = (int(entry), "its strongest drop")
            if aligned is not None:
                entry_frame_b, what = aligned
                entry_note = (f"{entry_frame_b / SAMPLE_RATE:.1f}s, so {what} lands as "
                              f"deck {self.live_deck.upper()} leaves")
                gesture_aligned = True
                self.session_log.write("gesture_aligned", trigger=params.name, action=entry_note)

        # Round 2 (R1): deck B entering ON one of its drops spends the drop
        # under deck A and, by the time deck A has gone, is often into the
        # breakdown after it -- Low into Animals, bass_swap: "the first track
        # fades out before the drop on the second track". Enter that many bars
        # earlier instead, in the build, so the drop lands on the hand-over.
        drop_handover = False
        #: Round 9: a shortened blend whose hand-over is deck B's drop plays as a drop swap.
        drop_swap = False
        #: Round 12: ... unless deck B is clearly calmer: a deliberate cool-down instead.
        cool_down = False
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not gesture_aligned
                and designed_cue is None and not at_bars and not at_next_phrase):
            earlier = self._drop_at_handover(incoming.analysis, entry_frame_b, bars)
            if earlier is not None:
                entry_frame_b = earlier
                drop_handover = True
                phrase_break = None  # off any cue: matched below like any entry
                entry_note = (f"{entry_frame_b / SAMPLE_RATE:.1f}s, so its drop lands on "
                              f"the hand-over, not under deck {self.live_deck.upper()}")
                self.session_log.write("drop_at_handover", trigger=params.name, action=entry_note)

        # Phase 7c: deck B whose entry brings nothing -- no voice, no drop in the
        # blend or just after it -- enters so its hook is the hand-over.
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not gesture_aligned
                and not drop_handover and designed_cue is None and not at_bars and not at_next_phrase):
            hooked = self._hook_entry_frame(incoming.analysis, entry_frame_b, bars)
            if hooked is not None:
                entry_frame_b = hooked
                phrase_break = "a hook entry"
                entry_note = (f"{entry_frame_b / SAMPLE_RATE:.1f}s, so its hook lands on the "
                              f"hand-over (its entry had no voice and no drop)")
                self.session_log.write("hook_entry", trigger=params.name, action=entry_note)

        # Phase 7b D30: deck B whose bass would arrive after the designed swap
        # enters that much later, so its bass lands on the swap while deck A's
        # is still in the mix. Waiting for it instead (D24) let deck A's fader
        # take its bass away first, and Club Can't Handle Me's then arrived
        # into nothing (ear check #2, #3).
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not gesture_aligned
                and not drop_handover
                and designed_cue is None and not at_bars and not at_next_phrase):
            later = self._bass_entry_shift(params, live.track.analysis, plan.start_frame,
                                           incoming.analysis, entry_frame_b, bars,
                                           total_frames, bpm)
            if later:
                entry_frame_b += int(round(later * 4 * incoming.analysis.beat_period * SAMPLE_RATE))
                moved = f"deck B enters {later} bar(s) later, so its bass lands on the swap"
                phrase_break = "deck B's bass on the swap"
                entry_note = f"{entry_frame_b / SAMPLE_RATE:.1f}s ({moved})"
                design_note = f"{design_note}; {moved}"
                self.session_log.write("bass_aligned", trigger=params.name, action=moved)

        # Phase 7b D25: deck A stays until deck B's music is back. Planned to
        # end on deck A's outro, a blend whose end lands in a dip of deck B's
        # handed the room nothing ("after leaves it kind of empty", #12).
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not gesture_aligned
                and not at_bars and not at_next_phrase):
            wait = self._hand_off_wait(live.track.analysis, plan.start_frame, bars,
                                       incoming.analysis, entry_frame_b)
            if wait:
                bars += wait
                plan = dataclasses.replace(plan, bars=float(bars))
                total_frames = transition.transition_frames(bpm, SAMPLE_RATE, transition_bars=bars)
                held = f"blend runs {wait} bar(s) on, until deck B's music is back"
                design_note = f"{design_note}; {held}"
                self.session_log.write("hand_off_held", trigger=params.name, action=held)

        # Round 3 (#9, "3 bars later fits best"): a short exit gesture over a
        # singer who does not pause cuts them mid-word; slide the window, up
        # to 3 bars, until its cut-out falls between deck A's words.
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not at_bars
                and not at_next_phrase and self._short_exit(params, bars)):
            later = self._slide_to_pause(live.track.analysis, plan.start_frame, bars,
                                         params, int(total_frames), bpm)
            if later:
                analysis_a = live.track.analysis
                plan = dataclasses.replace(plan, start_frame=int(round(phrase.frame_at_bar(
                    analysis_a, phrase.bar_at_frame(analysis_a, plan.start_frame) + later))))
                execute_at = self._engine_frame_at(live, plan.start_frame)
                moved = f"exit {later} bar(s) later, so it cuts between deck A's words"
                phrase_break = "the exit between deck A's words"
                design_note = f"{design_note}; {moved}"
                self.session_log.write("exit_on_pause", trigger=params.name, action=moved)

        # Round 8 (#11, operator: "the transition needs to happen faster in
        # order for no gap to exist"): a blend that runs into deck A losing
        # its bass ends there instead.
        if (choice.style != "cut" and bars > 0 and not drop_aligned and not gesture_aligned
                and not at_bars and not at_next_phrase):
            shorter = self._end_before_the_break(live.track.analysis, plan.start_frame, bars,
                                                 incoming.analysis, entry_frame_b)
            if shorter:
                # Round 9 (#11: "dead space increased"): ended at the break,
                # 8 bars still ran deck A's fade over I'm Good's breakdown.
                # The overlap is the last BREAK_BLEND_BARS before the
                # hand-over: deck A whole until then, deck B straight into
                # its drop.
                quick_bars = min(shorter, self.BREAK_BLEND_BARS)
                later = shorter - quick_bars
                quick = (f"blend {bars:g} -> {quick_bars} bars, handing over at bar {shorter} "
                         "before deck A's music loses its bass")
                if later:
                    analysis_a = live.track.analysis
                    plan = dataclasses.replace(plan, start_frame=int(round(phrase.frame_at_bar(
                        analysis_a, phrase.bar_at_frame(analysis_a, plan.start_frame) + later))))
                    execute_at = self._engine_frame_at(live, plan.start_frame)
                bars = float(quick_bars)
                plan = dataclasses.replace(plan, bars=bars)
                total_frames = transition.transition_frames(bpm, SAMPLE_RATE, transition_bars=bars)
                if params.name not in transition.STYLES:
                    params = transition.fit_to_bars(params, bars)
                    # Round 9: deck B takes the room at the break -- at the
                    # break Rock My Body is only voice, and its instrumental
                    # for the handoff was a 2 s hole (-27.5 dB) under a
                    # low-passed deck B at 0.71.
                    params = dataclasses.replace(
                        params, curve="fast_in",
                        filter_sweep="none" if params.filter_sweep == "lp_in" else params.filter_sweep)
                # A quick hand-over out of deck A's music into deck B's intro
                # still dropped the room: I'm Good's intro is 5 dB under Rock
                # My Body's drop. Deck B enters so its next drop is the hand-over.
                eb = phrase.bar_at_frame(incoming.analysis, entry_frame_b)
                calmer = self._calmer_by(live.track.analysis, incoming.analysis)
                if calmer is not None and calmer >= self.COOL_DOWN_DELTA:
                    # Round 12 (#11: I'm Good is 0.105 calmer than Rock My Body;
                    # landing its drop on Rock My Body's put "the emotional peak
                    # of the lyric" at "the dynamic low point"). Not a drop
                    # swap: a cool-down -- deck A's last bars thrown into an
                    # echo over deck B's own entry, untrimmed.
                    cool_down = True
                    if params.name not in transition.STYLES:
                        params = dataclasses.replace(params, echo_bars=min(self.COOL_DOWN_ECHO_BARS, int(bars)))
                    quick = (f"{quick}; deck B is {calmer:.2f} calmer: a cool-down, deck A echoed out "
                             f"over deck B's entry")
                drop = None if cool_down else next((float(s["start_bar"]) for s in
                    sections_mod.drop_entries(incoming.analysis.sections or [])
                    if float(s["start_bar"]) > eb + 1e-6), None)
                if drop is not None and eb < drop - bars <= eb + self.BREAK_INTRO_SKIP_BARS:
                    entry_frame_b = int(round(phrase.frame_at_bar(incoming.analysis, drop - bars)))
                    quick = f"{quick}; deck B enters at its bar {drop - bars:g}, so its drop is the hand-over"
                    # Round 9: a drop swap -- deck A whole, voice and all, to
                    # the hand-over, deck B's instrumental under it, deck B's
                    # voice at its drop. Handed over at deck A's break both
                    # decks were on instrumentals and the room heard a hole.
                    drop_swap = True
                design_note = f"{design_note}; {quick}"
                self.session_log.write("blend_shortened", trigger=params.name, action=quick)

        # Round 4 (operator: "keep phrase matching as a general rule for a
        # smooth transition, but don't make it necessary"): the two decks'
        # phrases line up unless a rule above moved one on purpose -- drops
        # lined up, a gesture cut into deck B's drop, the exit slid off a
        # word, a cue, a bass entry, or "play now". Deck B's entry moves
        # by up to 4 bars; Rock My Body entered 2 bars off its phrase (#1).
        if drop_aligned:
            phrase_break = "the drops lined up"
        elif gesture_aligned:
            phrase_break = "the gesture lands on deck B's drop"
        elif at_bars or at_next_phrase:
            phrase_break = "play now"
        if (config.TRANSITION_PHRASE_MATCH and choice.style != "cut" and bars > 0
                and phrase_break is None):
            bar_b = 4 * incoming.analysis.beat_period * SAMPLE_RATE
            # Section to section first: deck B's next section on the hand-over,
            # where deck A's blend already ends. Else just the 8-bar grids.
            off = phrase.section_offset_bars(incoming.analysis, entry_frame_b, bars)
            on_section = off is not None
            if not on_section:
                off = phrase.phrase_offset_bars(live.track.analysis, plan.start_frame,
                                                incoming.analysis, entry_frame_b)
                if off and entry_frame_b + off * bar_b < 0:
                    off += phrase.ENTRY_PHRASE_BARS
            if off:
                entry_frame_b = int(round(entry_frame_b + off * bar_b))
                matched = (f"deck B enters {off:+d} bar(s), so its next section starts on the hand-over"
                           if on_section else
                           f"deck B enters {off:+d} bar(s), so the two decks' phrases line up")
                entry_note = f"{entry_frame_b / SAMPLE_RATE:.1f}s ({matched})"
                design_note = f"{design_note}; {matched}"
                self.session_log.write("phrase_matched", trigger=params.name, action=matched)
        elif phrase_break is not None:
            self.session_log.write("phrase_break", trigger=params.name,
                                   action=f"phrases may be out of step: {phrase_break}")

        # djai-perform 4.1: a showy move's two focal points -- deck A's exit at
        # the window's end and deck B's landing -- go on phrase lines.
        if choice.style != "cut" and bars > 0 and self._is_showy(params.name):
            moved = self._align_showy(live.track.analysis, incoming.analysis, plan, bars,
                                      entry_frame_b)
            if moved is not None:
                plan, entry_frame_b, align_note = moved
                execute_at = self._engine_frame_at(live, plan.start_frame)
                design_note = f"{design_note}; {align_note}"
                self.session_log.write("showy_aligned", trigger=params.name, action=align_note)

        # No drop into an intro: deck B enters up to 4 bars later, past the
        # rest of its intro. Not when a rule aimed deck B on purpose: its drop
        # lined up, a gesture landing on it, or a hot cue.
        if (choice.style != "cut" and bars > 0 and not (drop_aligned or gesture_aligned)
                and phrase_break != "a hot cue entry"):
            skip = phrase.intro_skip_bars(live.track.analysis, plan.start_frame,
                                          incoming.analysis, entry_frame_b, bars)
            if skip:
                entry_frame_b = int(round(entry_frame_b + skip * 4 * incoming.analysis.beat_period
                                          * SAMPLE_RATE))
                skipped = f"deck B enters {skip:+d} bar(s), so deck A's drop hands over past its intro"
                entry_note = f"{entry_frame_b / SAMPLE_RATE:.1f}s ({skipped})"
                design_note = f"{design_note}; {skipped}"
                self.session_log.write("intro_skipped", trigger=params.name, action=skipped)

        # Two vocals over each other is refused by the supervisor, whatever
        # asked for the transition. A vocal-aware design first tries to move
        # out of the way -- deck A starting earlier, or deck B entering later --
        # and only if nothing works does the mix fall back to a cut.
        swap_at = None
        acapella = (params.name == "gen_acapella"
                    and self._acapella_moves(live.track.analysis, incoming.analysis, plan,
                                             bars, entry_frame_b))
        if acapella:
            design_note = f"{design_note}; {acapella}"
            self.session_log.write("acapella", trigger=params.name, action=acapella)
        elif params.name == "gen_acapella":
            # No clean line end after all: a plain blend, said so.
            params = dataclasses.replace(params, name="gen_blend")
            design_note = f"{design_note}; acapella dropped: no clean line end, plain blend"
        if choice.style != "cut" and bars > 0 and not acapella:
            if drop_aligned or drop_swap:
                # Held through its build (D23) before the vocal check, so the
                # check hears deck A as it will play.
                params, _held = self._hold_to_the_drop(params, bars)
                if params.deck_a_hold_bars >= bars:
                    swap_at = self._incoming_voice_bar(
                        incoming.analysis, phrase.bar_at_frame(incoming.analysis, entry_frame_b),
                        bars, [], self.cued_deck())
            env = self._envelope_for(params, total_frames, bpm)
            clash = self._clash(live, incoming, plan.start_frame, entry_frame_b,
                                bars, env, params.name, log=True)
            if clash is not None:
                later = self._wait_for_the_voice(live.track.analysis, plan.start_frame, bars,
                                                 incoming.analysis, entry_frame_b)
                if later:
                    analysis_a = live.track.analysis
                    start_frame = int(round(phrase.frame_at_bar(
                        analysis_a, phrase.bar_at_frame(analysis_a, plan.start_frame) + later)))
                    moved = (f"blend starts {later} bars later, so deck B's singer is not "
                             "cut in mid-line at deck A's drop exit")
                    plan = phrase.TransitionPlan(
                        start_frame=start_frame, bars=plan.bars, entry_frame_b=entry_frame_b,
                        reason=f"{plan.reason + '; ' if plan.reason else ''}{moved}",
                    )
                    execute_at = self._engine_frame_at(live, plan.start_frame)
                    design_note = f"{design_note}; {moved}"
                    self.session_log.write("vocal_wait_for_drop", trigger=params.name, action=moved)
                # Stems first: dropping deck A's vocals for the blend removes
                # the clash without moving the placement or falling back to a
                # cut, which is what the brief asks for.
                stem_fix = self._stem_clash_fix(live, plan, bars, incoming, entry_frame_b, env,
                                                swap_at=swap_at,
                                                short_exit=self._short_exit(params, bars))
                if stem_fix is not None:
                    entry_note = f"{entry_note} ({stem_fix})"
                    design_note = f"{design_note}; {stem_fix}"
                    self.session_log.write(
                        "vocal_clash_avoided", trigger=params.name, action=stem_fix,
                        reason=clash,
                    )
                    clash = None
            if clash is not None:
                moved = (
                    self._avoid_vocal_clash(live, incoming, plan.start_frame,
                                            entry_frame_b, bars, env, params.name,
                                            drop_aligned)
                    if params.vocal_aware else None
                )
                if moved is not None:
                    start_frame, entry_frame_b, move_note = moved
                    plan = phrase.TransitionPlan(
                        start_frame=start_frame, bars=plan.bars,
                        entry_frame_b=entry_frame_b,
                        reason=f"{plan.reason + '; ' if plan.reason else ''}{move_note}",
                    )
                    execute_at = self._engine_frame_at(live, plan.start_frame
                    )
                    entry_note = f"{entry_note} ({move_note})"
                    self.session_log.write(
                        "vocal_clash_avoided", trigger=params.name, action=move_note
                    )
                else:
                    # A cut where the blend would have finished: the hand-off
                    # stays where it was planned, just without the overlap.
                    analysis_a = live.track.analysis
                    end_bar = phrase.bar_at_frame(analysis_a, plan.start_frame) + bars
                    cut_frame = int(round(phrase.frame_at_bar(analysis_a, math.floor(end_bar))))
                    params = transition.preset_params("cut")
                    choice = choice._replace(style="cut")
                    design_note = f"{design_note}; vocal clash, cut instead"
                    plan = phrase.TransitionPlan(
                        start_frame=cut_frame, bars=0.0,
                        entry_frame_b=phrase.phrase_entry_frame(incoming.analysis),
                        reason="vocal clash could not be avoided; hard cut at the planned hand-off",
                    )
                    execute_at = self._engine_frame_at(live, plan.start_frame
                    )
                    bars = 0.0
                    total_frames = self.engine.blocksize
                    entry_frame_b = plan.entry_frame_b
                    entry_note = "its mix_in (cut after a vocal clash)"
                    drop_aligned = False
                    self.session_log.write(
                        "vocal_clash_fallback", trigger="vocal clash",
                        action="hard cut at the planned hand-off", reason=clash,
                    )

        # djai-perform P1.1: a blend preset that would leave bars with no bass
        # at all takes the repaired path designed shapes take.
        if params.name in transition.FLOOR_PRESETS and bars > 0 and choice.style != "cut":
            params, floor_note = self._floor_for_preset(
                params, live, incoming.analysis, plan.start_frame, entry_frame_b, bars,
                int(total_frames), bpm)
            if floor_note:
                design_note = f"{design_note}; {floor_note}"
                self.session_log.write("floor_repaired", trigger=params.name, action=floor_note)

        # Build the envelope now, on this thread. The audio thread never does.
        # Presets keep their own builders so they stay bit-identical to what
        # they have always produced; only designed shapes go the other way.
        if params.name in transition.STYLES:
            delay, word = (self._roll_on_a_word(live.track.analysis, plan.start_frame)
                           if params.name == "loop_roll_out" else (0, 0.0))
            if word:
                design_note = f"{design_note}; roll loops one word, from beat {delay + 1}"
            elif delay:
                design_note = f"{design_note}; roll starts on beat {delay + 1}, where a word starts"
            armed_style = self.engine.arm_transition_plan(
                params.name, total_frames, bpm, loop_delay_beats=delay, loop_word_beats=word
            )
        else:
            if source != "operator" and getattr(params, "loop_out_bars", 0) > 0:
                # The autopilot does not loop the outgoing deck (D4, 2026-09-29),
                # whichever designer asked for it; the operator still can.
                params = dataclasses.replace(params, loop_out_bars=0.0)
                design_note = f"{design_note}; loop removed (autopilot never loops)"
                self.session_log.write("design_trimmed", trigger=params.name,
                                       action="loop removed: the autopilot never loops")
            if source != "operator" and getattr(params, "beat_repeat_division", 0) > 0:
                # Nor stutters (round 2: "beat repeat doesn't really make any
                # sense here"); the operator still can.
                params = dataclasses.replace(params, beat_repeat_division=0)
                design_note = f"{design_note}; stutter removed (autopilot never stutters)"
                self.session_log.write("design_trimmed", trigger=params.name,
                                       action="stutter removed: the autopilot never stutters")
            params, swap_note = self._swap_before_the_voice(
                params, incoming.analysis, entry_frame_b, bars, int(total_frames), bpm)
            if swap_note:
                design_note = f"{design_note}; {swap_note}"
            a_level, b_level = self._floor_levels(
                live.track.analysis, plan.start_frame, incoming.analysis, entry_frame_b, bars)
            a_bass, b_bass = self._bass_bars(live.track.analysis, plan.start_frame,
                                             incoming.analysis, entry_frame_b, bars,
                                             params.length_bars)
            params, floor_note = transition.repair_floor(
                params, int(total_frames), self.engine.blocksize, bpm, SAMPLE_RATE,
                a_level=a_level, b_level=b_level, a_bass=a_bass, b_bass=b_bass,
                a_voice_until=self._a_voice_exit(live.track.analysis, plan.start_frame,
                                                 bars, params.length_bars),
            )
            if floor_note:
                design_note = f"{design_note}; {floor_note}"
                self.session_log.write("floor_repaired", trigger=params.name, action=floor_note)
            # Phase 7b D24: the low end changes hands where the music has it.
            params, bass_note = transition.bass_handover(
                params, *self._bass_bars(live.track.analysis, plan.start_frame,
                                         incoming.analysis, entry_frame_b, bars,
                                         params.length_bars))
            if bass_note:
                design_note = f"{design_note}; {bass_note}"
                self.session_log.write("bass_handover", trigger=params.name, action=bass_note)
            # Round 7: deck B up in full where deck A's music thins early, and
            # deck A whole until its voice hands over.
            start_bar_a = phrase.bar_at_frame(live.track.analysis, plan.start_frame)
            exits = [phrase.bar_at_frame(live.track.analysis, m["deck_frame"]) - start_bar_a
                     for m in self._pending_stem_moves
                     if m["deck"] == self.live_deck and m["mix"] == "instrumental"]
            params, carry_note = transition.carry_when_a_thins(
                params, a_bass, b_bass, voice_exit_bar=min(exits) if exits else None)
            if carry_note:
                design_note = f"{design_note}; {carry_note}"
                self.session_log.write("deck_b_carries", trigger=params.name, action=carry_note)
            # On a phrase line. The envelope builder applies the same rule;
            # doing it here as well puts the bar the room hears in the log.
            params, line_note = transition.phrase_swap(params)
            if line_note:
                design_note = f"{design_note}; {line_note}"
                self.session_log.write("bass_swap_on_phrase", trigger=params.name,
                                       action=line_note)
            if drop_aligned or drop_swap:
                params, held_note = self._hold_to_the_drop(params, bars)
                if held_note:
                    design_note = f"{design_note}; {held_note}"
            voice_note = self._voice_out_before_the_hold(live, plan, params)
            if voice_note:
                design_note = f"{design_note}; {voice_note}"
            armed_style = self.engine.arm_transition_params(
                params, total_frames, bpm
            )
        self.last_transition_choice = (
            armed_style, f"{choice.rule} [{source}: {design_note}]"
        )
        self.design_counts[source] += 1
        self.style_counts[armed_style] += 1
        self.shape_history.append(transition.shape_signature(params))

        # Beyond the stretch range nothing can be matched, so the incoming deck
        # plays at its own tempo and takes the beat clock with it: the outgoing
        # deck is one block from being silent, and leaving the clock behind
        # would have the supervisor resyncing the new track against a tempo
        # nothing is playing.
        unmatched = not path.blendable
        # Phase 7a step 8: a clash one semitone could fix is fixed, on a
        # key-locked incoming deck, when there is a blend for the keys to meet in.
        shift = 1.0
        if not unmatched and total_frames > self.engine.blocksize:
            shift = self._plan_key_shift(incoming.analysis, idle_name)
        # Deck B enters on a beat of the grid the supervisor holds it to,
        # whatever the entry came from. Levels' cues sit 0.24 beat after its
        # hand-corrected grid, and a cue entry there was hard-resynced 115 ms
        # (session_20261014_200847).
        entry_frame_b = max(0, int(round(phrase.frame_at_beat(
            incoming.analysis,
            round(phrase.beat_at_frame(incoming.analysis, entry_frame_b))))))
        load = LoadTrack(
            deck=idle_name,
            track=incoming,
            # Its mix-in, never its first sample: entering on an intro that has
            # no beat is the other half of the placement bug.
            start_frame=entry_frame_b,
            rate=1.0 if unmatched else rate_b,
            play=True,
            execute_at=execute_at,
            origin=origin,
            master=unmatched,
            anchor_deck=None if unmatched else self.live_deck,
            anchor_frame=float(plan.start_frame),
            pitch_scale=shift,
        )
        swap = StartTransition(
            from_deck=self.live_deck,
            to_deck=idle_name,
            total_frames=total_frames,
            execute_at=execute_at,
            origin=origin,
            drop_aligned=drop_aligned,
        )
        if self.supervisor.validate(load) is not None:
            return None
        # The mid-track guard lives on StartTransition, so it has to be checked
        # too -- validating only the load would leave the regression uncovered.
        if self.supervisor.validate(swap) is not None:
            return None
        self._drop_late_ride_steps(swap.execute_at)
        #: The tempo the set is at going into this transition, so the hand-over
        #: at the far end can say what the journey actually moved.
        self._clock_at_arm = master_bpm
        # Recorded BEFORE the commands are queued: the pre-roll hook can fire as
        # soon as the swap is in the scheduler, and it identifies the transition
        # it is allowed to touch by these exact command objects.
        self._armed_preview = {
            "load": load,
            "swap": swap,
            "params": params,
            "source": source,
            "bars": bars,
            "bpm": bpm,
            "start_frame": plan.start_frame,
            "drop_aligned": drop_aligned,
            "previewed": False,
        }
        if self._transition_armed:
            # Re-armed -- `go` over a blend the autopilot already queued. The
            # earlier pair is withdrawn, or both fire and the second lands in
            # the first's blend (found by the Phase 2.3 fuzz).
            self.scheduler.cancel_matching(
                lambda c: isinstance(c, StartTransition)
                or (isinstance(c, LoadTrack) and c.play and not c.is_immediate)
            )
        self.scheduler.submit(load)
        self.scheduler.submit(swap)

        # The blend owns both decks from here. A plan or an energy move queued
        # before it was armed must not land in it: a fader step on a deck in a
        # running blend ends the blend part-way (manual level outranks
        # automation), and the Phase 2.3 fuzz traced a silent set to exactly
        # that. Withdrawn, with any gesture they opened closed.
        for token in (self._action_token, self._energy_token):
            if token is not None:
                for cmd in glue.closing_commands(self.scheduler.cancel(token)):
                    self.scheduler.submit(cmd)

        self._transition_armed = True
        if shift != 1.0:
            bar_b = int(round(4 * incoming.analysis.beat_period * SAMPLE_RATE))
            asked = self.engine.request_key_shift(
                idle_name, incoming, load.rate, shift, max(0, int(entry_frame_b) - bar_b))
            semis = round(12 * math.log2(shift))
            self.session_log.write(
                "key_shift", deck=idle_name, track=incoming.analysis.title,
                trigger=(f"keys clash: {self._deck_camelot(self.live_deck)} vs "
                         f"{incoming.analysis.camelot}"),
                action=(f"{semis:+d} semitone -> {self._shift_camelot(incoming.analysis.camelot, semis)}"
                        + ("" if asked else "; not renderable here, the blend runs unshifted")),
            )
            if not asked:
                shift = 1.0
        elif not unmatched and total_frames > self.engine.blocksize:
            # Phase 7a step 4c: too close to its blend for the whole-track copy,
            # the incoming deck gets the blend rendered at its rate, from a bar
            # before its entry (the anchor may move it) to two bars past the end.
            bar_b = int(round(4 * incoming.analysis.beat_period * SAMPLE_RATE))
            self.engine.request_load_window(
                idle_name, incoming, load.rate,
                max(0, int(entry_frame_b) - bar_b),
                int(entry_frame_b + total_frames * load.rate + 2 * bar_b),
            )
        # Stem moves are planned only now: they are swaps around a transition
        # that is already queued, never a reason for one to exist.
        # On the entry the load actually starts at: a hot-cue entry replaces
        # the plan's mix-in, and moves timed from the mix-in land that far
        # late -- 28 s in ear check #2's #4, off their render window and
        # 69 c sharp (7a step 11).
        plan = dataclasses.replace(plan, entry_frame_b=int(entry_frame_b))
        if choice.style != "cut" and bars > 0:
            try:
                safe_note = self._voice_safe_switches(
                    live, incoming.analysis, plan, bars,
                    self._envelope_for(params, int(total_frames), bpm))
            except Exception as exc:  # noqa: BLE001 - the transition stands
                safe_note = None
                log.warning("voice-safe switch planning failed: %s", exc)
            if safe_note:
                design_note = f"{design_note}; {safe_note}"
                self.session_log.write("voice_safe_switch", trigger=params.name, action=safe_note)
        try:
            self._start_stem_moves(live, incoming, params, plan, bars, rate_b=load.rate,
                                   total_frames=int(total_frames), bpm=bpm, pitch_b=shift)
        except Exception as exc:  # noqa: BLE001 - the transition stands
            self._pending_stem_moves = []
            log.warning("stem move planning failed: %s", exc)
        # Round 11: deck B's drop meets the one it replaces, then eases back.
        if choice.style != "cut" and bars > 0 and not cool_down:
            # Measured as the room will hear it, after the stem moves are planned
            # (round 12): I'm Good's first bar after the drop is its instrumental.
            lift = self._hand_over_trim_db(live.track, plan.start_frame, bars, incoming,
                                           entry_frame_b, float(load.rate),
                                           moves=self.stem_moves or [],
                                           decks=(self.live_deck, idle_name))
            if lift:
                ease = int(round(self.TRIM_EASE_BARS * 4 * 60.0 / bpm * SAMPLE_RATE))
                self.scheduler.submit(SetTrim(deck=idle_name, trim=10.0 ** (lift / 20.0),
                                              execute_at=execute_at, origin=origin))
                self.scheduler.submit(SetTrim(deck=idle_name, trim=1.0, frames=ease,
                                              execute_at=execute_at + int(total_frames), origin=origin))
                trimmed = (f"deck B +{lift:.1f} dB at the hand-over, so its music meets deck A's; "
                           f"back to its own level over {self.TRIM_EASE_BARS} bars")
                design_note = f"{design_note}; {trimmed}"
                self.session_log.write("hand_over_trim", trigger=params.name, action=trimmed)
        if plan.reason:
            self.notify(f"[autopilot] {plan.reason}")
        self._explain_refused_style(armed_style, choice, conservative, safety_forced, design_note)
        candidates = list(getattr(self, "_transition_candidates", None) or []) or [
            {"name": armed_style, "score": None, "why": f"{source}: {choice.rule}"}]
        runner_up = next((c for c in candidates if c["name"] not in (armed_style, params.name)), None)
        self.transition_why = (
            f"{armed_style} into {incoming.analysis.title}: {why or choice.rule}"
            + (f" (runner-up {runner_up['name']})" if runner_up else ""))
        self.session_log.write(
            "transition_armed",
            track_pair=[live.track.analysis.title, incoming.analysis.title],
            position_bars=round(
                phrase.bar_at_frame(live.track.analysis, live.position), 2
            ),
            trigger=origin,
            action=(
                f"{armed_style} over {bars:.0f} bar(s) at engine frame "
                f"{execute_at}, ending at bar "
                f"{phrase.bar_at_frame(live.track.analysis, plan.start_frame) + bars:.1f} "
                f"(mix_out bar {live.track.analysis.mix_out_bar:.1f}); "
                f"incoming enters at {entry_note}"
            ),
            plan_reason=plan.reason,
            is_cut=plan.is_cut or armed_style == "cut",
            # Every transition says which style ran and which rule chose it.
            transition_style=armed_style,
            reason=why,
            override=override,
            transition_entry=choice.entry,
            style_rule=choice.rule,
            # Which sections the blend lays over each other (phrase.section_pair).
            section_pair=phrase.section_pair(
                live.track.analysis, phrase.bar_at_frame(live.track.analysis, plan.start_frame),
                incoming.analysis, phrase.bar_at_frame(incoming.analysis, entry_frame_b),
                float(bars)),
            # Everything needed to debug a transition that sounded wrong:
            # what was asked for, what the model returned, whether it survived
            # validation, and what actually ran.
            requested_energy=round(float(self.energy_direction), 2),
            design_source=source,
            design_note=design_note,
            design_raw=(self._design or {}).get("raw"),
            params_used=params.to_schema(),
            # The decision record (djai-perform P0.2): what was weighed, what
            # won, what came second, and one line saying why.
            candidates=candidates,
            chosen=armed_style,
            runner_up=runner_up,
            why_line=self.transition_why,
            structure=self._structure_confidence(
                live.track.analysis, plan.start_frame, incoming.analysis, entry_frame_b, bars),
        )
        pair = self._energy_pair(live.track.analysis, incoming.analysis)
        if pair:
            # The learning record (djai.feedback reads it): both energies,
            # what the set was aiming for, and the transition that ran.
            self.session_log.write(
                "energy_transition",
                track_ids=[live.track.analysis.track_id, incoming.analysis.track_id],
                energies=[pair["energy_a"], pair["energy_b"]],
                target_energy=self.energy_target(),
                transition_style=armed_style,
                trigger=origin,
                action=f"{armed_style}: energy {pair['energy_a']:g} -> {pair['energy_b']:g}",
            )
        self.notify(
            f"[autopilot] {armed_style} into {incoming.analysis.title} "
            f"- {choice.rule}"
        )
        return execute_at

    # --- stem moves -----------------------------------------------------------

    def _energy_pair(self, a: TrackAnalysis, b: TrackAnalysis) -> dict:
        """What choose_transition needs about two tracks' energy: both
        scores and deck A's phrase energy where it mixes out. Empty when
        either track has no score."""
        ea, eb = self.energies.get(a.track_id), self.energies.get(b.track_id)
        if not ea or not eb:
            return {}
        return {"energy_a": ea["energy"], "energy_b": eb["energy"],
                "energy_a_tail": energy_mod.curve_at(ea["curve"], a.mix_out)}

    def stems_ready(self, analysis: TrackAnalysis) -> bool:
        """Are separated stems on disk for this track, and are they wanted?"""
        if not self.stems_enabled:
            return False
        return stems_mod.cached(analysis.track_id, self.cache_dir) is not None

    #: How far into the blend deck A's line may run before it hands over.
    VOCAL_HANDOFF_BARS: int = 8
    #: A breath: the beats before a bar line this far under the window's level.
    VOCAL_BREATH_DB: float = 12.0
    #: ... for this many beats: the end of a phrase, not a catch-breath (7a
    #: D17). There She Goes breathes one beat before bar 33 and sings straight
    #: on; leaving there was "vocals from first track get cut off abruptly"
    #: (ear check #2, #6), while the whole-bar fade (#1, #4) was not.
    VOCAL_BREATH_BEATS: int = 2
    #: Beats of rest between deck A's last word and deck B's first, when deck A
    #: leaves at a breath (7a D10: "the last vocals of the first track could be
    #: spaced more from the first vocals of the second", ear check #2, #6).
    #: Half a bar (D14): a whole bar, with both decks instrumental and deck A
    #: high-passed, dropped to -15 dB -- "a weird gap of silence".
    VOCAL_GAP_BEATS: int = 2
    #: Drop markers snap to the biggest loudness jump this near (7a D15).
    DROP_SNAP_BARS: int = 3
    #: ... when that jump is at least this big, bar to bar.
    DROP_SNAP_DB: float = 3.0

    @staticmethod
    def _bass_bars(a, start_frame, b, entry_frame_b, bars: float, design_bars: float):
        """Per DESIGN bar: does deck A's music, then deck B's, carry bass (D24)?

        A placed blend can be longer than its design (stretched to end on its
        bar), and the envelope scales the design over it, so design bar ``k``
        is judged by the real bar under its middle.
        """
        scale = float(bars) / max(1e-6, float(design_bars))
        n = int(math.ceil(bars)) + 1

        def per(track, first):
            real = an.bass_present(track, first, n)
            if real is None:
                return None
            return [real[min(n - 1, int((k + 0.5) * scale))] for k in range(int(design_bars))]

        return (per(a, phrase.bar_at_frame(a, start_frame)),
                per(b, phrase.bar_at_frame(b, entry_frame_b)))

    def _a_voice_exit(self, a, start_frame, bars: float, design_bars: float) -> float | None:
        """Design bar of the blend by which deck A's voice has gone: its
        instrumental stem move, pending or scheduled. None: no such move."""
        if bars <= 0:
            return None
        start = phrase.bar_at_frame(a, start_frame)
        exits = [phrase.bar_at_frame(a, m["deck_frame"]) - start
                 for m in (*self._pending_stem_moves, *self.stem_moves)
                 if m.get("deck") == self.live_deck and m.get("mix") == "instrumental"]
        return min(exits) * float(design_bars) / float(bars) if exits else None

    @staticmethod
    def _fader_under(env, bars: float, level: float) -> float | None:
        """Blend bar (fractional) where deck A's fader first falls under ``level``."""
        n = int(env.shape[0])
        below = np.nonzero(env[:, transition.FROM_GAIN] < level)[0] if n else []
        return float(below[0]) / n * float(bars) if len(below) else None

    @staticmethod
    def _crossover_bar(env, bars: float) -> float | None:
        """First blend bar where deck B's fader is at least deck A's."""
        n = int(env.shape[0])
        if n == 0 or bars <= 0:
            return None
        for i in range(int(bars)):
            row = env[min(n - 1, int((i + 0.5) / bars * n))]
            if float(row[transition.TO_GAIN]) >= float(row[transition.FROM_GAIN]):
                return float(i)
        return None

    def _stem_clash_fix(self, live, plan, bars: float, incoming=None,
                        entry_frame_b: int | None = None, env=None,
                        swap_at: float | None = None, short_exit: bool = False) -> str | None:
        """Plan the two voices to hand over, not clash. Returns a note, or None.

        Only decides; :meth:`_start_stem_moves` does the decoding, once the
        transition is actually queued.

        Phase 7a step 4e (D3, operator 2026-09-29): deck A's singer finishes
        the line. Its voice leaves at the next phrase end -- a bar line within
        :data:`VOCAL_HANDOFF_BARS` whose last beat is a breath in the vocals
        stem, else the next 4-bar line -- fading over that last beat. Deck B,
        if it would sing before then, plays instrumental from its entry and
        gets its voice back on that same line. (The first version cut deck A's
        voice at the blend's first bar, mid-word: ear check #1, #1/#4/#6.)
        """
        if live.track is None or bars <= 0:
            return None
        if not self.stems_ready(live.track.analysis):
            return None
        a = live.track.analysis
        start_bar = phrase.bar_at_frame(a, plan.start_frame)
        first_line = math.ceil(start_bar - 1e-6)
        horizon = min(float(bars) - 1.0, float(self.VOCAL_HANDOFF_BARS))
        lines = [first_line + k for k in range(0, int(horizon) + 1)]
        beat = a.beat_period * SAMPLE_RATE

        # Deck A's voice leaves by the crossover at the latest: past it, deck
        # B's track is the one playing and deck A's singer lingers over it
        # (7a D10, ear check #2, #1: "lets out a little late").
        cross = self._crossover_bar(env, bars) if env is not None else None
        latest = start_bar + cross if cross is not None else None
        # Phase 7b D31: a real drop of deck A's in the blend's second half is
        # where its singer hands over -- not before. Leaving at the line end
        # nearest the crossover, Rock My Body's voice was cut 12 bars ahead of
        # its drop: "would wait until next drop on the first track" (ear
        # check #4, #11). Breaths are looked for in the 4 bars before it.
        drop = self._drop_in_blend(a, start_bar, bars)
        if drop is not None:
            cross, latest = drop - start_bar, drop
            lines = [line for line in range(math.ceil(drop - 4.0), math.floor(drop + 1e-6) + 1)
                     if line > start_bar + 1e-6]
        exit_bar = None
        if swap_at is not None and incoming is not None and entry_frame_b is not None:
            b_an = incoming.analysis if hasattr(incoming, "analysis") else incoming
            if self.stems_ready(b_an):
                # Deck A held whole to the drop (D23) keeps its voice too: the
                # build is its singer's. Deck B plays instrumental under it and
                # arrives whole at the drop (its "back to the master" move).
                # Handing over at Animals' quiet vocal chop cut Sia out four
                # bars before the drop: "the vocals got cut out again" (#2).
                self._pending_stem_moves.append({
                    "deck": self.cued_deck(), "mix": "instrumental",
                    "deck_frame": float(entry_frame_b),
                    "reason": "held to the drop: the incoming voice waits for the drop",
                })
                return ("vocal clash avoided by a stem move (deck A sings through its build; "
                        "incoming instrumental until the drop)")
        if swap_at is not None:
            # Deck A held whole to the drop (D23), deck B without stems: deck
            # A's voice gives way where deck B's singer comes in, over a bar.
            exit_bar = max(math.ceil(start_bar + swap_at - 1e-6),
                           math.ceil(start_bar + 1e-6))
            k = exit_bar - start_bar
            fade = 4 * beat
            how = "where the incoming voice starts, faded over its last bar"
            fade_start, fade = self._vocal_exit(a, exit_bar, fade)
            self._pending_stem_moves.append({
                "deck": self.live_deck, "mix": "instrumental",
                "deck_frame": fade_start, "fade": [fade_start, fade],
                "reason": f"vocal handoff: deck A's line ends {how}, bar {k:.0f} of the blend",
            })
            return f"vocal clash avoided by a stem move (vocal handoff at bar {k:.0f} of the blend ({how}))"
        b_an = None
        if incoming is not None and entry_frame_b is not None:
            b_an = incoming.analysis if hasattr(incoming, "analysis") else incoming
        if b_an is not None and short_exit:
            # Phase 7b D29: a short showy exit keeps deck A whole -- its
            # separated instrumental, exposed under a spin, was "a little bit
            # of watery sound" (ear check #2, #9) -- and deck B's voice comes
            # back as deck A leaves, between two of its words. Waiting for its
            # next line left its own instrumental exposed: "vocals don't carry
            # over until later, watery sound" (ear check #3, #9).
            bar_b = 4 * b_an.beat_period * SAMPLE_RATE
            # Phase 7b D32: once deck A's fader is under half, not at the end:
            # waiting for the end left 24-29 s of #9 with no voice heard (ear
            # check #4).
            half = (self._fader_under(env, bars, self.VOICE_BACK_UNDER)
                    if env is not None else None)
            when = bars if half is None else half
            back = self._voice_back(b_an, float(entry_frame_b + when * bar_b), bar_b, float(entry_frame_b))
            self._pending_stem_moves.append({
                "deck": self.cued_deck(), "mix": "instrumental", "deck_frame": float(entry_frame_b),
                "reason": "short exit: the incoming voice waits until deck A has gone",
            })
            self._pending_stem_moves.append({
                "deck": self.cued_deck(), "mix": "original", "deck_frame": back,
                "reason": "short exit: the incoming voice comes back as deck A leaves",
            })
            return ("vocal clash avoided by a stem move (short exit: deck A keeps its voice; "
                    "incoming voice after it)")
        breaths, last_beat = self._vocal_rests(a, lines)
        for line in lines:
            if latest is not None and line > latest + 1e-6:
                break
            if line > start_bar - 1e-6 and line in breaths:
                exit_bar = line
                break
        how = "at a breath"
        fade = beat
        line_fade = None
        if exit_bar is None:
            # Phase 7b D26: no breath, but the words say where a sung line
            # ends: the voice finishes that line -- the one ending nearest the
            # crossover, by it at the latest -- and fades across the pause
            # after it. The 4-bar line below cut singers mid-line (ear check
            # #6, #10: "cuts off the vocals").
            hi = latest if latest is not None else start_bar + bars - 1
            target = start_bar + (cross if cross is not None else bars / 2.0)
            # Within LINE_END_WINDOW_BARS of the crossover: "nearest" reached
            # back over Where Them Girls At's 13 s without words to bar 2 of
            # 16, "cut off in the beginning" (ear check #2/#3, #1).
            line_end = self._line_end_near(a, max(start_bar, target - self.LINE_END_WINDOW_BARS), hi, target)
            if line_end is not None:
                end_s, gap_s = line_end
                fade = min(beat, gap_s * SAMPLE_RATE)
                line_fade = [end_s * SAMPLE_RATE, fade]
                exit_bar = phrase.bar_at_frame(a, end_s * SAMPLE_RATE + fade)
                how = "at the end of a sung line"
        if exit_bar is None:
            # No breath: a singer who never stops (Club Can't Handle Me: its
            # deepest dip over ten bars is 5 dB). A one-beat fade on a held
            # note is heard as a cut (ear check, #4), so the voice leaves over
            # the whole bar, on the 4-bar line where it is quietest.
            fade = 4 * beat
            # And not before the incoming deck is as loud as this one: handed
            # over at bar 4 of an 18-bar equal-power blend, the second singer
            # was at -9 dB and the room heard a space with no voice in it
            # (ear check round 4, #4). The 4-bar line nearest the crossover.
            fours = [line for line in range(first_line, first_line + int(bars))
                     if line % 4 == 0 and line > start_bar + 1e-6]
            if cross is not None and bars < 8:
                # A short blend has no 4-bar line to spare: the crossover's
                # own bar line (ear check #2, #1: a 4-bar backspin).
                first = first_line if first_line > start_bar + 1e-6 else first_line + 1
                exit_bar = max(first, min(math.floor(latest + 1e-6),
                                          first_line + int(bars) - 1))
                how = "on the crossover's bar line, faded over its last bar"
            elif cross is not None and fours:
                exit_bar = min(fours, key=lambda line: (abs(line - start_bar - cross), -line))
                how = "on the 4-bar line nearest the crossover, faded over its last bar"
            else:
                four = [(level, line) for line, level in zip(lines, last_beat)
                        if line % 4 == 0 and line > start_bar + 1e-6]
                exit_bar = (min(four)[1] if four
                            else (math.floor(start_bar / 4.0) + 1) * 4)
                how = "on a 4-bar line, faded over its last bar"
        fade_start, fade = line_fade if line_fade is not None else self._vocal_exit(a, exit_bar, fade)
        if line_fade is not None:
            # djai-perform P1.2: the transcript's line end, checked against
            # the vocals stem like any other exit.
            fade_start, fade = self._snap_voice_end(a, fade_start, fade)
        k = exit_bar - start_bar  # bars into the blend
        a_move = {
            "deck": self.live_deck, "mix": "instrumental",
            "deck_frame": fade_start, "fade": [fade_start, fade],
            "reason": f"vocal handoff: deck A's line ends {how}, bar {k:.0f} of the blend",
        }
        self._pending_stem_moves.append(a_move)
        note = f"vocal handoff at bar {k:.0f} of the blend ({how})"
        if incoming is not None and entry_frame_b is not None:
            b = incoming.analysis if hasattr(incoming, "analysis") else incoming
            entry_bar = phrase.bar_at_frame(b, entry_frame_b)
            if b.has_vocals_between(entry_bar, entry_bar + k):
                bar_b = 4 * b.beat_period * SAMPLE_RATE
                later = self._sparse_handoff(a, b, start_bar, a_move, k, bars, env,
                                             float(entry_frame_b), bar_b)
                if later is not None:
                    k, how = later, "where deck A's fader is low, deck B barely singing before"
                    note += f"; moved to bar {k:.1f}: {how}"
                # A rest between the two singers after a breath; a whole-bar
                # fade already is one.
                gap = (self.VOCAL_GAP_BEATS / 4.0
                       if how in ("at a breath", "at the end of a sung line") else 0.0)
                back = min(k + gap, bars)
                if gap == 0.0:
                    # Phase 7b D32 brought deck B's voice in at a whole-bar
                    # fade's middle: 3 s of no voice before. djai-perform P1.2:
                    # at its end, no wait -- two singers over half a bar is
                    # the overlap the brief rules out.
                    back = k
                self._pending_stem_moves.append({
                    "deck": self.cued_deck(), "mix": "instrumental",
                    "deck_frame": float(entry_frame_b),
                    "reason": "vocal handoff: the incoming voice waits for deck A's line",
                })
                # Phase 7b: between two of deck B's words within half a bar,
                # not mid-word ("night", "ain't": ear check #2, #1 and #9).
                back_frame = self._voice_back(b, float(entry_frame_b + back * bar_b), bar_b, float(entry_frame_b))
                closed = self._close_handoff_gap(a, b, start_bar, a_move, back_frame,
                                                 float(entry_frame_b), bar_b)
                if closed is not None:
                    back_frame = closed
                    back = (back_frame - float(entry_frame_b)) / bar_b
                    note += "; deck A's voice ends where deck B's line starts"
                self._pending_stem_moves.append({
                    "deck": self.cued_deck(), "mix": "original", "deck_frame": back_frame,
                    "reason": f"vocal handoff: the incoming voice comes in at bar {round(back, 2):g}",
                })
                note += "; incoming instrumental until then"
        return f"vocal clash avoided by a stem move ({note})"

    def _start_stem_moves(
        self, live, incoming, params, plan, bars: float, rate_b: float = 1.0,
        total_frames: int | None = None, bpm: float | None = None,
        pitch_b: float = 1.0,
    ) -> None:
        """Decide and schedule this transition's stem moves. Control thread.

        Each move is a buffer swap on a bar line, so the audio callback still
        reads one buffer per deck. The decode and the sum happen on a worker
        thread: if a mix is not ready in time the move is skipped and the
        transition runs on EQ alone, exactly as it did before stems existed.
        """
        moves = list(self._pending_stem_moves)
        self._pending_stem_moves = []
        idle_name = self.cued_deck()
        a = live.track.analysis if live.track is not None else None
        b = incoming.analysis
        if a is None or bars <= 0 or params.name == "cut":
            self._pending_stem_moves = []
            return
        have_a = self.stems_ready(a)
        have_b = self.stems_ready(b)
        start_bar = phrase.bar_at_frame(a, plan.start_frame)
        entry_bar_b = phrase.bar_at_frame(b, plan.entry_frame_b)
        a_moved = {m["deck"] for m in moves}

        # Acapella over the next instrumental: deck A is singing, deck B enters
        # without vocals of its own. Only when nothing else has claimed deck A.
        if (
            have_a and have_b and not a_moved and bars >= 8
            and a.has_vocals_between(start_bar, start_bar + bars)
            and not b.has_vocals_between(entry_bar_b, entry_bar_b + bars)
        ):
            self._stem_pair_seq += 1
            moves.append({
                "deck": self.live_deck, "mix": "acapella",
                "deck_frame": float(plan.start_frame),
                "reason": "acapella over the incoming instrumental",
                "pair": self._stem_pair_seq,
            })
            moves.append({
                "deck": idle_name, "mix": "instrumental",
                "deck_frame": float(plan.entry_frame_b),
                "reason": "incoming plays instrumental under the acapella",
                "pair": self._stem_pair_seq,
            })
            a_moved.add(self.live_deck)

        # No bass or drum strip-down on deck A (retired, Phase 7a, operator A/B
        # on #3 and #5): the separated remainders -- no drums, other and
        # vocals -- sounded watery under the incoming track, and the low end
        # already changes hands through the envelope's EQ swap (moved to the
        # incoming voice by D10). Deck A keeps its whole track unless a voice
        # or acapella move above needs a stem.
        #
        # STEMS_STRIP_DOWN brings it back, off by default (to-do 6.1): an
        # experiment to judge it again on stems separated with more overlap
        # and shifted passes. The Phase 7a shape: the bass leaves deck A at
        # the swap bar, its drums four bars later.
        if config.STEMS_STRIP_DOWN and have_a and self.live_deck not in a_moved and bars >= 8:
            swap_bar = params.low_swap_bar if params.low_swap_bar is not None else bars / 2
            moves.append({
                "deck": self.live_deck, "mix": "no_bass",
                "deck_frame": float(phrase.frame_at_bar(a, start_bar + swap_bar)),
                "reason": f"clean bass hand-over at bar {swap_bar:.0f} of the blend",
            })
            if bars >= 12 and swap_bar + 4 < bars:
                moves.append({
                    "deck": self.live_deck, "mix": "vocals_and_other",
                    "deck_frame": float(phrase.frame_at_bar(a, start_bar + swap_bar + 4)),
                    "reason": "drum swap: the incoming groove carries from here",
                })

        if not moves:
            self.stem_moves = []
            return
        # Whatever was swapped on the incoming deck goes back to its own master
        # at the hand-over: the stems do not sum back to it exactly. Unless a
        # voice return is already planned at the start of a sung line (7b
        # D28/D29): restored at a bar count, it came back mid-word ("night",
        # "ain't": ear check #2, #1 and #9).
        planned_return = any(m["deck"] == idle_name and m["mix"] == "original" for m in moves)
        for move in list(moves):
            if move["deck"] == idle_name and not planned_return:
                moves.append({
                    "deck": idle_name, "mix": "original",
                    "deck_frame": float(
                        plan.entry_frame_b + bars * 4 * b.beat_period * SAMPLE_RATE
                    ),
                    "reason": "back to the master once the blend is over",
                })
                if any(m["deck"] == idle_name and str(m.get("reason", "")).startswith("held to the drop")
                       for m in moves):
                    # Round 10: at the drop, deck B's voice comes back at its
                    # next line, not mid-line on the downbeat (#11).
                    back = moves[-1]
                    later = self._line_start_after(b, back["deck_frame"], 4 * b.beat_period * SAMPLE_RATE)
                    if later is not None:
                        back["deck_frame"] = float(later)
                        back["reason"] = "back to the master at deck B's next sung line after the drop"
                break

        moves = self._keep_the_floor(moves, a, b, plan, bars, start_bar, idle_name,
                                     params, total_frames, bpm)
        moves = self._limit_acapella(moves, a, start_bar, bars, idle_name)
        if not moves:
            self.stem_moves = []
            return

        # Each move carries the rate its deck plays the blend at and where its
        # window ends: a key-locked deck needs the mix rendered at that tempo
        # (Phase 7a step 1), over the move's bars -- up to the next move on the
        # same deck, or the end of the blend -- plus a bar either side.
        live_rate = float(live.rate)
        if self._ride_steps and self._ride_deck == self.live_deck:
            live_rate = float(self._ride_steps[-1][1])  # where the glide lands
        blend_end = {
            self.live_deck: float(phrase.frame_at_bar(a, start_bar + bars)),
            idle_name: float(plan.entry_frame_b + bars * 4 * b.beat_period * SAMPLE_RATE),
        }
        bar_frames = {
            self.live_deck: 4 * a.beat_period * SAMPLE_RATE,
            idle_name: 4 * b.beat_period * SAMPLE_RATE,
        }
        for move in moves:
            deck_name = move["deck"]
            move["rate"] = live_rate if deck_name == self.live_deck else float(rate_b)
            move["pitch"] = (float(self.engine.deck(self.live_deck).pitch_scale)
                             if deck_name == self.live_deck else float(pitch_b))
            if deck_name != self.live_deck:
                # Timed on the master's clock. Until the blend starts the
                # incoming deck sits paused at its cue, so its own position says
                # nothing about when its bar comes round -- which is why its
                # moves were skipped as "not ready in time" (transition #5).
                # Since the entry is anchored to the master (F2), the incoming
                # deck's bar k of the blend is the master's bar start+k.
                k = (move["deck_frame"] - plan.entry_frame_b) / bar_frames[idle_name]
                move["clock_deck"] = self.live_deck
                # A move at deck B's entry lands a sixteenth of a beat after it,
                # never on the same frame: the blend's own LoadTrack puts deck
                # B's original under it there, and a swap drained first was
                # undone -- deck B sang through a hand-over planned
                # instrumental (eval pair 1). Deck B's fader is near closed.
                move["clock_frame"] = float(phrase.frame_at_bar(a, start_bar + max(k, 1.0 / 64.0)))
            later = [m["deck_frame"] for m in moves
                     if m["deck"] == deck_name and m["deck_frame"] > move["deck_frame"]]
            end = min(later) if later else blend_end.get(deck_name, move["deck_frame"])
            move["end_frame"] = float(end + 2 * bar_frames.get(deck_name, 0.0))

        self.stem_moves = moves
        originals = {
            self.live_deck: live.track,
            idle_name: incoming,
        }
        thread = threading.Thread(
            target=self._run_stem_moves, args=(moves, originals),
            name="djai-stem-moves", daemon=True,
        )
        thread.start()

    #: A stem swap this close to its bar line is not worth landing late.
    STEM_MOVE_MARGIN_S: float = 0.5

    def _keep_the_floor(self, moves, a, b, plan, bars, start_bar, idle_name,
                        params, total_frames, bpm) -> list[dict]:
        """Hold every stem move that thins deck A until deck B carries the floor.

        Phase 7a step 4a. Measured: an outgoing acapella from the blend's first
        bar breaks the floor in 85% of generated blends -- deck B is barely in
        yet -- which is transition #5's cut-out. Each thinning move on deck A
        waits a bar at a time until no bar is left without a floor; one that
        cannot fit before the blend ends is dropped, with its pair.
        """
        if not moves or bars <= 0 or total_frames is None or not bpm:
            return moves
        env = self._envelope_for(params, int(total_frames), float(bpm))
        bar_b = 4 * b.beat_period * SAMPLE_RATE

        def at_bar(move) -> float:
            if move["deck"] == self.live_deck:
                return phrase.bar_at_frame(a, move["deck_frame"]) - start_bar
            return (move["deck_frame"] - plan.entry_frame_b) / bar_b

        def sides():
            ordered = sorted(moves, key=at_bar)
            return ([(at_bar(m), m["mix"]) for m in ordered if m["deck"] == self.live_deck],
                    [(at_bar(m), m["mix"]) for m in ordered if m["deck"] != self.live_deck])

        # Per bar of the blend: does each deck's music carry bass there? A deck
        # whose music has none holds no floor (7b D24; carried to 7c).
        bass = (self._bass_bars(a, phrase.frame_at_bar(a, start_bar), b, plan.entry_frame_b,
                                bars, bars)
                if config.TRANSITION_FLOOR_READS_BASS else (None, None))
        for _ in range(4 * int(bars) + 4):
            bad = transition.floor_bars(env, bars, *sides(), *bass)
            if not bad:
                break
            first = bad[0]
            culprits = [m for m in moves if m["deck"] == self.live_deck
                        and at_bar(m) <= first + 0.5 and not transition.mix_carries(m["mix"])]
            if not culprits:
                break  # the envelope's own; repair_floor answers for that
            move = max(culprits, key=at_bar)
            later = math.floor(max(at_bar(move), first)) + 1
            if later >= bars:
                pair = move.get("pair")
                moves = [m for m in moves if m is not move
                         and (pair is None or m.get("pair") != pair)]
                note = f"{move['mix']} dropped: no bar of the blend has a floor under it"
            else:
                move["deck_frame"] = float(phrase.frame_at_bar(a, start_bar + later))
                base = move.setdefault("base_reason", move["reason"])
                move["reason"] = f"{base} (held to bar {later} for the floor)"
                pair = move.get("pair")
                for partner in moves:
                    if partner is not move and pair is not None and partner.get("pair") == pair:
                        # They land together: the incoming instrumental is there
                        # to sit under the acapella, and the acapella rule has
                        # already found no vocals of its own before then. Moving
                        # it also gives its render the held bars (7a ear check #2).
                        partner["deck_frame"] = float(plan.entry_frame_b + later * bar_b)
                note = f"{move['mix']} held to bar {later} of the blend, under the incoming low end"
            self.session_log.write("floor_repaired", deck=self.live_deck,
                                   trigger=move["mix"], action=note)
        # The incoming deck goes back to its master only if it left it.
        if not any(m["deck"] == idle_name and m["mix"] != "original" for m in moves):
            moves = [m for m in moves if not (m["deck"] == idle_name and m["mix"] == "original")]
        return moves

    #: Longest a bare acapella may play before the blend ends (7a D7).
    ACAPELLA_MAX_BARS: float = 4.0

    def _limit_acapella(self, moves, a, start_bar, bars, idle_name) -> list[dict]:
        """Drop an acapella pair whose bare voice would run longer than
        :data:`ACAPELLA_MAX_BARS` before the blend ends.

        Phase 7a D7 (operator, 2026-09-29). The "watery" sound is the separated
        voice itself: any separator's acapella carries artifacts, and alone over
        the next track for ~7 bars (#2) they are heard; both HDemucs and
        RoFormer renders sounded the same. Within a 4-bar gesture (#5, a
        backspin) it was "PERFECT". A longer blend keeps deck A's whole track --
        the acapella is only planned when deck B has no vocals of its own.
        """
        out = list(moves)
        for move in [m for m in moves if m["mix"] == "acapella" and m["deck"] == self.live_deck]:
            exposed = bars - (phrase.bar_at_frame(a, move["deck_frame"]) - start_bar)
            if exposed <= self.ACAPELLA_MAX_BARS + 1e-6:
                continue
            pair = move.get("pair")
            out = [m for m in out if m is not move and (pair is None or m.get("pair") != pair)]
            self.session_log.write(
                "stem_move_skipped", deck=self.live_deck, trigger="acapella",
                action=(f"a bare acapella for {exposed:.0f} bars sounds watery; "
                        f"only {self.ACAPELLA_MAX_BARS:.0f} or fewer. Whole track instead"),
            )
        if not any(m["deck"] == idle_name and m["mix"] != "original" for m in out):
            out = [m for m in out if not (m["deck"] == idle_name and m["mix"] == "original")]
        return out

    def _run_stem_moves(self, moves: list[dict], originals: dict) -> None:
        """Build each mix and queue its swap. WORKER THREAD; decodes FLAC.

        D41: a deck whose track carries live parts and whose every move here is
        one the parts play exactly (no fade, no acapella) gets its moves as
        live stem levels instead -- nothing to decode or render, and the booth's
        pads show the AI's levels. All or nothing per deck: a later "original"
        level cannot undo a swapped buffer.
        """
        def has_parts(track) -> bool:
            src = track.source if track is not None and track.source is not None else track
            return src is not None and src.parts is not None

        live = {
            name for name, track in originals.items()
            if has_parts(track) and all(
                m["mix"] in stems_mod.LIVE_MIXES and m.get("fade") is None
                for m in moves if m["deck"] == name)
        }
        for move in moves:
            deck_name = move["deck"]
            original = originals.get(deck_name)
            if original is None:
                continue
            if deck_name in live:
                self._queue_stem_swap(deck_name, original, move,
                                      stems_mod.LIVE_MIXES[move["mix"]])
                continue
            try:
                if move["mix"] == "original":
                    mix_track = self._stem_origin.get(deck_name, original)
                else:
                    mix_track = stems_mod.load_mix(original, self.cache_dir, move["mix"],
                                                   fade=move.get("fade"))
            except Exception as exc:  # noqa: BLE001 - EQ alone is the fallback
                self.notify(f"[stems] {move['mix']} failed: {type(exc).__name__}: {exc}")
                log.warning("stem mix %s failed: %s", move["mix"], exc)
                self._stem_skip(deck_name, move, "the mix could not be built")
                continue
            if mix_track is None:
                self._stem_skip(deck_name, move, "no mix")
                continue
            deck = self.engine.deck(deck_name)
            if deck.track is None or deck.track.analysis is not original.analysis:
                continue  # that deck has moved on; this mix is for old music
            self._stem_origin.setdefault(deck_name, original)
            rate = float(move.get("rate", deck.rate))
            if (
                move["mix"] != "original" and deck.key_lock
                and (abs(rate - 1.0) >= config.STRETCH_DEADBAND
                     or move.get("pitch", 1.0) != 1.0)  # a key-shifted deck (7a step 8)
            ):
                # A key-locked deck plays its track stretched to `rate` at its
                # own pitch. A raw mix would play resampled -- off by the match
                # rate (4% is 68 cents) -- so it is rendered to match first, on
                # the stem worker; the swap is queued when the render lands.
                self._render_stem_move(deck_name, original, move, mix_track, rate)
                continue
            self._queue_stem_swap(deck_name, original, move, mix_track)

    def _render_stem_move(self, deck_name, original, move, mix_track, rate: float) -> None:
        """Ask the stem worker for ``mix_track`` at ``rate``; skip and log if it cannot."""
        deck = self.engine.deck(deck_name)
        pitch = float(move.get("pitch", deck.pitch_scale))
        bar = int(round(4 * original.analysis.beat_period * SAMPLE_RATE))
        start = max(0, int(move["deck_frame"]) - bar)
        end = int(move.get("end_frame", move["deck_frame"] + 16 * bar))

        def skipped(why: str) -> None:
            self._stem_skip(deck_name, move, why)

        queued = self.engine.stem_renders_available and self.engine.request_stem_render(
            mix_track, start, rate, end, pitch,
            on_ready=lambda window: self._queue_stem_swap(deck_name, original, move, window),
            on_failed=lambda: skipped("the mix could not be rendered at the deck's tempo"),
        )
        if not queued:
            skipped("no stem render slot at the deck's tempo")

    def _stem_skip(self, deck_name: str, move: dict, why: str) -> None:
        """Log a skipped stem move; a paired move takes its partner with it."""
        self.session_log.write(
            "stem_move_skipped", deck=deck_name, trigger=move["mix"],
            action=f"{why}; EQ alone",
        )
        pair = move.get("pair")
        if pair is None:
            return
        with self._stem_pair_lock:
            state = self._stem_pairs.setdefault(pair, {"dead": False, "ready": []})
            state["dead"] = True
            waiting, state["ready"] = state["ready"], []
        for other_deck, _original, other, _track in waiting:
            self.session_log.write(
                "stem_move_skipped", deck=other_deck, trigger=other["mix"],
                action="its partner move was skipped; EQ alone",
            )

    def _queue_stem_swap(self, deck_name, original, move, mix_track) -> None:
        """Queue one stem swap on its bar line, unless its moment has passed.

        Half of a pair waits for the other and they are queued together, or
        not at all: an outgoing acapella without the incoming instrumental
        under it is the cut-out the operator heard (transition #5).
        """
        deck = self.engine.deck(deck_name)
        if deck.track is None or deck.track.analysis is not original.analysis:
            return  # that deck has moved on; this mix is for old music
        pair = move.get("pair")
        if pair is not None:
            with self._stem_pair_lock:
                state = self._stem_pairs.setdefault(pair, {"dead": False, "ready": []})
                if state["dead"]:
                    ready = None
                else:
                    state["ready"].append((deck_name, original, move, mix_track))
                    ready = list(state["ready"]) if len(state["ready"]) >= 2 else []
                    if ready:
                        del self._stem_pairs[pair]
            if ready is None:
                self.session_log.write(
                    "stem_move_skipped", deck=deck_name, trigger=move["mix"],
                    action="its partner move was skipped; EQ alone",
                )
                return
            if not ready:
                return  # waiting for the other half
            if any(self._stem_too_late(r[0], r[2]) for r in ready):
                for other_deck, _o, other, _t in ready:
                    self.session_log.write(
                        "stem_move_skipped", deck=other_deck, trigger=other["mix"],
                        action="the pair was not ready in time; EQ alone",
                    )
                return
            for other_deck, other_original, other, other_track in ready:
                self._submit_stem_swap(other_deck, other_original, other, other_track)
            return
        if self._stem_too_late(deck_name, move):
            self.session_log.write(
                "stem_move_skipped", deck=deck_name, trigger=move["mix"],
                action="the mix was not ready in time; EQ alone",
            )
            return
        self._submit_stem_swap(deck_name, original, move, mix_track)

    def _stem_execute_at(self, deck_name: str, move: dict) -> int:
        """Engine frame a move lands on: by its own deck, or the master's clock."""
        if "clock_frame" in move:
            deck, frame = self.engine.deck(move["clock_deck"]), move["clock_frame"]
        else:
            deck, frame = self.engine.deck(deck_name), move["deck_frame"]
        return self._engine_frame_at(deck, frame)

    def _stem_too_late(self, deck_name: str, move: dict) -> bool:
        execute_at = self._stem_execute_at(deck_name, move)
        return (execute_at - self.engine.frames_played) / SAMPLE_RATE < self.STEM_MOVE_MARGIN_S

    def _submit_stem_swap(self, deck_name, original, move, mix_track) -> None:
        execute_at = self._stem_execute_at(deck_name, move)
        if isinstance(mix_track, tuple):  # live levels (D41), see _run_stem_moves
            self.scheduler.submit(SetStems(
                deck=deck_name, vocals=mix_track[0], melody=mix_track[1],
                bass=mix_track[2], drums=mix_track[3],
                execute_at=execute_at, origin="stems",
            ))
        else:
            self.scheduler.submit(SwapStems(
                deck=deck_name, mix=move["mix"], track=mix_track,
                execute_at=execute_at, origin="stems",
            ))
        self.session_log.write(
            "stem_move", deck=deck_name, track=original.analysis.title,
            trigger=move["mix"], action=move["reason"],
        )

    @staticmethod
    def _hold_to_the_drop(params, bars: float):
        """In a drop-to-drop blend deck A plays whole through its build (7a D23).

        The outgoing build is the tension and the hand-over is the drop:
        filtered and faded away instead, Wild Ones sagged 6-13 dB into
        Animals' drop (ear check #2, #2). A design whose point is a gesture on
        deck A -- a backspin, brake, beat repeat, echo or loop -- keeps it
        (#1, a backspin, was accepted as it is). A double drop lines the
        drops up at the start and is not held. Returns ``(params, note)``.
        """
        gesture = (params.backspin_bars > 0 or params.brake_beats > 0
                   or params.beat_repeat_division > 0 or params.echo_bars > 0
                   or params.loop_out_bars > 0 or params.double_drop_bars > 0)
        hold = int(round(float(bars)))
        if gesture or hold <= 0 or params.deck_a_hold_bars >= hold:
            return params, None
        return (dataclasses.replace(params, deck_a_hold_bars=hold),
                "deck A whole through its build; the hand-over is the drop")

    #: D12 applies only when the exit after a hold is shorter than this.
    VOICE_OUT_MAX_EXIT_BARS: int = 4

    def _voice_out_before_the_hold(self, live, plan, params) -> str | None:
        """Deck A's singer finishes before a held deck A hands over (7a D12).

        A hold (D9) keeps deck A whole until deck B's music arrives, then plays
        its exit in what is left -- one bar, for Wild Ones into Animals, which
        chopped the last lines ("the last couple vocals of the first track get
        cut off", ear check #2, #2). The voice leaves at the last breath in the
        four bars before the hold ends, fading over that beat as in D3; with no
        breath there, over the last held bar. Queues a move; returns a note.
        """
        hold = int(getattr(params, "deck_a_hold_bars", 0) or 0)
        a = live.track.analysis if live.track is not None else None
        if hold <= 0 or a is None or not self.stems_ready(a):
            return None
        if any(m["deck"] == self.live_deck for m in self._pending_stem_moves):
            return None  # a vocal handoff already takes the voice out
        if hold >= float(params.length_bars) - 1e-6:
            # Held to the drop: the hand-over IS the drop, and the build's
            # voice belongs to it (ear check #2 final, #2: fading it over the
            # last bar "cuts off the first track when building tension").
            return None
        if float(params.length_bars) - hold >= self.VOICE_OUT_MAX_EXIT_BARS:
            # A long exit has room for the voice to fade with the track. Taken
            # out as a separated instrumental instead, More Than Friends
            # played 14 watery bars (#5, release; without stems: "definitely
            # better"). Only a squeezed exit chops lines.
            return None
        start_bar = phrase.bar_at_frame(a, plan.start_frame)
        end_line = math.floor(start_bar + hold + 1e-6)
        if not a.has_vocals_between(end_line - 1, end_line):
            return None
        beat = a.beat_period * SAMPLE_RATE
        lines = [line for line in range(end_line - 4, end_line + 1) if line > start_bar + 1e-6]
        breaths = self._breath_lines(a, lines)
        line_end = None if breaths else self._line_end_near(a, end_line - 4, end_line, end_line)
        if breaths:
            exit_bar, fade, how = max(breaths), beat, "at a breath"
            fade_start, fade = self._vocal_exit(a, exit_bar, fade)
        elif line_end is not None:
            # Phase 7b D26: the last sung line to end before the hold does.
            end_s, gap_s = line_end
            fade_start, fade = end_s * SAMPLE_RATE, min(beat, gap_s * SAMPLE_RATE)
            exit_bar, how = phrase.bar_at_frame(a, fade_start + fade), "at the end of a sung line"
        else:
            exit_bar, fade, how = end_line, 4 * beat, "faded over the last held bar"
            fade_start, fade = self._vocal_exit(a, exit_bar, fade)
        note = (f"deck A's voice leaves {how}, bar {exit_bar - start_bar:.0f} of the blend, "
                "before the hold ends")
        self._pending_stem_moves.append({
            "deck": self.live_deck, "mix": "instrumental",
            "deck_frame": fade_start, "fade": [fade_start, fade], "reason": note,
        })
        return note

    def _breath_lines(self, a, lines) -> list[int]:
        """The bar lines in ``lines`` that end a phrase in ``a``'s vocals stem."""
        return self._vocal_rests(a, lines)[0]

    #: A word sounding this far on both sides of the moment deck A's voice is
    #: gone has been cut; closer than this, it ended or began there (7b step 3).
    WORD_MARGIN_S: float = 0.05

    def _word_across(self, words, frame: float) -> dict | None:
        """The word of ``words`` sounding across ``frame``, if one is."""
        t, m = frame / SAMPLE_RATE, self.WORD_MARGIN_S
        return next((w for w in words if w["s"] < t - m and w["e"] > t + m), None)

    #: Phase 7b D26: a sung line ends where the next word starts at least
    #: this much later -- a pause, not the gap between two words of a line.
    LINE_END_GAP_S: float = 0.3

    #: A pause in the transcript is a pause in the music only if the vocals
    #: stem drops at least this far under its median in it (Phase 7b) ...
    LINE_PAUSE_DB: float = 6.0
    #: ... asked only of transcript silences at least this long.
    LONG_PAUSE_S: float = 2.0
    #: A sung line deck A leaves at ends at most this many bars before the
    #: crossover (the blend's middle without one); earlier than that the
    #: whole-bar fade on the 4-bar line is used.
    LINE_END_WINDOW_BARS: float = 4.0

    #: The vocals-stem envelope's step, in seconds.
    VOCAL_ENVELOPE_HOP_S: float = 0.05

    def _vocal_envelope(self, track):
        """``(power per hop, median power)`` of ``track``'s vocals stem, or None.

        One decode per track per session, cached: the pause checks ask it for
        every line break on both decks while a transition arms.
        """
        cache = self.__dict__.setdefault("_vocal_envelope_cache", {})
        if track.track_id not in cache:
            env = None
            try:
                if stems_mod.cached(track.track_id, self.cache_dir) is not None:
                    import soundfile as sf

                    data, sr = sf.read(str(stems_mod.stems_dir(track.track_id, self.cache_dir)
                                           / "vocals.flac"), dtype="float32", always_2d=True)
                    mono = data.mean(axis=1)
                    hop = max(1, int(sr * self.VOCAL_ENVELOPE_HOP_S))
                    n = mono.size // hop
                    power = np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1) if n else np.zeros(0)
                    if power.size:
                        env = (power, float(np.median(power)), sr / hop)
            except Exception:  # noqa: BLE001 - unknown: the words are all there is
                env = None
            cache[track.track_id] = env
        return cache[track.track_id]

    def _stem_quiet(self, track, t0: float, t1: float) -> bool:
        """Is ``track``'s vocals stem quiet from ``t0`` to ``t1`` seconds --
        :data:`LINE_PAUSE_DB` under its median? True when it cannot say."""
        env = self._vocal_envelope(track)
        if env is None or t1 - t0 < 0.02:
            return True
        power, median, rate = env
        seg = power[max(0, int(t0 * rate)):max(0, int(t1 * rate)) + 1]
        if seg.size == 0:
            return True
        return 10.0 * np.log10(float(seg.mean()) + 1e-12) <= 10.0 * np.log10(median + 1e-12) - self.LINE_PAUSE_DB

    def _line_breaks(self, words, track=None) -> list[tuple[float, float, float | None]]:
        """``(end_s, pause_s, next_start_s)`` wherever a sung line ends.

        A line ends where the next word starts at least
        :data:`LINE_END_GAP_S` later (round 2's rule). A transcript silence of
        :data:`LONG_PAUSE_S` or more must be one in the vocals stem too
        (:meth:`_stem_quiet`, with ``track``): Whisper misses chants and
        ad-libs, and Where Them Girls At sang on through 13.7 s the transcript
        has no words for -- leaving there cut it off (ear check #2, #1).
        Shorter pauses are trusted: There She Goes' stem is louder than its
        median in nearly all of them, and leaving at one was "VERY good"
        (ear check #2, #6).
        Whisper's duplicate, overlapping words are folded: a line ends after
        the latest end so far. The last word ends a line too.
        """
        ws = sorted(words or [], key=lambda w: w["s"])
        out, latest = [], -1.0
        for w, nxt in zip(ws, ws[1:]):
            latest = max(latest, float(w["e"]))
            pause = float(nxt["s"]) - latest
            if pause >= self.LINE_END_GAP_S:
                if (track is None or pause < self.LONG_PAUSE_S
                        or self._stem_quiet(track, latest + 0.05, latest + 0.95)):
                    out.append((latest, pause, float(nxt["s"])))
        if ws:
            end = max(latest, float(ws[-1]["e"]))
            if track is None or self._stem_quiet(track, end + 0.05, end + 0.95):
                out.append((end, 99.0, None))
        return out

    def _line_end_near(self, a, lo_bar: float, hi_bar: float, target_bar: float):
        """``(end_s, pause_s)`` of deck A's sung line ending in ``(lo_bar, hi_bar]``
        nearest ``target_bar``, from its trusted words; None without words or
        a line end there."""
        words = stems_mod.words(a.track_id, self.cache_dir) or []
        lo = float(phrase.frame_at_bar(a, lo_bar)) / SAMPLE_RATE
        hi = float(phrase.frame_at_bar(a, hi_bar)) / SAMPLE_RATE
        ends = [(e, p) for e, p, _n in self._line_breaks(words, a) if lo < e <= hi]
        if not ends:
            return None
        target = float(phrase.frame_at_bar(a, target_bar)) / SAMPLE_RATE
        return min(ends, key=lambda e: abs(e[0] - target))

    #: Phase 7b: deck B's voice comes back this long before the word it
    #: comes back on, so the onset is not clipped by the stem swap.
    VOICE_LEAD_S: float = 0.05
    #: ... in a gap between two of its words at least this long.
    WORD_GAP_MIN_S: float = 0.1

    #: The most bars :meth:`_wait_for_the_voice` starts a blend later.
    VOICE_WAIT_MAX_BARS: int = 8

    def _wait_for_the_voice(self, a, start_frame: float, bars: float, b,
                            entry_frame_b: float) -> int:
        """Bars to start a drop-exit blend later, so deck B's singer is not cut in (to-do 4.10).

        Ear check #11 (Rock My Body -> I'm Good, "deck B starts mid-vocal"):
        deck A's voice holds to its real drop late in the blend (7b D31), and
        deck B's voice is kept back until A's has gone (D32) -- but B's intro
        is shorter than that wait, so by the time its voice is let back in, B
        is a line into its singing and the room hears it start mid-line. With
        the blend started later on the same 4-bar grid, deck A's exit stays on
        the same bar of its track and B's voice comes back before its first
        line. Only when a D31 drop sets the exit, both decks have stems, deck
        B has trusted words, at least 4 bars would be gained, and deck A's
        mix-out still has room. 0 otherwise. Simulated across every ear-check
        pair: only #11 qualifies.
        """
        if not config.TRANSITION_VOICE_WAITS_FOR_DROP or bars <= 0:
            return 0
        start_bar = phrase.bar_at_frame(a, start_frame)
        drop = self._drop_in_blend(a, start_bar, bars)
        if drop is None or not (self.stems_ready(a) and self.stems_ready(b)):
            return 0
        words = sorted(stems_mod.words(b.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        entry_s = entry_frame_b / SAMPLE_RATE
        first = next((float(w["s"]) for w in words if float(w["s"]) >= entry_s), None)
        if first is None:
            return 0
        sung = phrase.bar_at_frame(b, first * SAMPLE_RATE) - phrase.bar_at_frame(b, entry_frame_b)
        gain = (drop - start_bar) - sung
        if gain < 4:
            return 0
        later = int(min(self.VOICE_WAIT_MAX_BARS, 4 * math.floor(gain / 4)))
        if start_bar + later + bars > float(a.mix_out_bar):
            return 0
        return later

    def _drop_in_blend(self, a, start_bar: float, bars: float) -> float | None:
        """Bar of deck A's first real drop in the blend's second half, or None (7b D31)."""
        for frame in Session._drop_frames(a):
            k = phrase.bar_at_frame(a, frame) - start_bar
            if bars / 2.0 <= k <= bars and Session._is_real_drop(a, frame):
                return start_bar + round(k)
        return None

    #: Round 4: a breath before a sung line is at least this far under the
    #: vocals stem's level around it ...
    LINE_BREATH_DB: float = 4.0
    #: ... measured over this hop, in the last this long before the word.
    LINE_BREATH_HOP_S: float = 0.025
    LINE_BREATH_LOOK_S: float = 0.1

    def _sung_share(self, track, f0: float, f1: float) -> float | None:
        """Share of ``[f0, f1)`` (original frames) the vocals stem is sounding."""
        act = stems_mod.vocal_activity(track.track_id, self.cache_dir)
        if act is None or f1 <= f0:
            return None
        active, hop = act
        k0, k1 = int(f0 / SAMPLE_RATE / hop), int(f1 / SAMPLE_RATE / hop)
        part = active[max(0, k0):max(0, k1)]
        return float(part.mean()) if part.size else None

    def _sparse_handoff(self, a, b, start_bar: float, a_move: dict, k: float, bars: float,
                        env, entry_frame_b: float, bar_b: float) -> float | None:
        """D40: the hand-over's new blend bar, deck A's exit moved there (in
        place), when deck B sings under HANDOFF_SPARSE_FRACTION of the time
        between bar ``k`` and deck A's fader falling under VOICE_BACK_UNDER
        and deck A sings more. None: unchanged."""
        if config.HANDOFF_SPARSE_FRACTION <= 0 or env is None or "fade" not in a_move:
            return None
        low = self._fader_under(env, bars, self.VOICE_BACK_UNDER)
        if low is None or low <= k + 1.0:
            return None
        sb = self._sung_share(b, entry_frame_b + k * bar_b, entry_frame_b + low * bar_b)
        sa = self._sung_share(a, float(phrase.frame_at_bar(a, start_bar + k)),
                              float(phrase.frame_at_bar(a, start_bar + low)))
        if sb is None or sa is None or sb >= config.HANDOFF_SPARSE_FRACTION or sa <= sb:
            return None
        bar_a = 4 * a.beat_period * SAMPLE_RATE
        g = stems_mod.voice_gap(a.track_id, self.cache_dir, float(phrase.frame_at_bar(a, start_bar + low)),
                                self.VOICE_QUIET_S, back_s=bar_a / SAMPLE_RATE, ahead_s=bar_a / SAMPLE_RATE)
        if g is None:
            return None
        fade = float(a_move["fade"][1])
        a_move["deck_frame"] = g - fade
        a_move["fade"] = [g - fade, fade]
        k_new = phrase.bar_at_frame(a, g) - start_bar
        a_move["reason"] = (f"vocal handoff: deck A's line ends where its fader is low, bar {k_new:.0f} "
                            "of the blend (deck B barely sings before)")
        return k_new

    def _close_handoff_gap(self, a, b, start_bar: float, a_move: dict, back_frame: float,
                           entry_frame_b: float, bar_b: float) -> float | None:
        """D40: deck B's voice frame where the two voices meet, moving deck
        A's exit (``a_move``, in place) to its last pause before it. None:
        the gap is already short, or no line start of deck B's closes it.

        :meth:`_voice_back` searches only after a fixed bar and waits up to 4
        bars for deck B's next line: Body Talk came in at its bar 34.75 with
        a line start at 31.5, where Without You's voice ended -- 6.5 s of no
        one singing. Candidates are deck B's line starts from
        HANDOFF_BACK_BARS before deck A's exit up to where deck B now comes
        in; the one nearest deck A's exit that brings the gap under
        HANDOFF_MAX_GAP_S wins, else the smallest gap.
        """
        if not config.HANDOFF_CLOSE_GAP or "fade" not in a_move:
            return None
        act = stems_mod.vocal_activity(b.track_id, self.cache_dir)
        if act is None:
            return None
        active, hop = act
        bar_s = 4.0 * a.beat_period  # one blend bar, at deck A's tempo
        fade = float(a_move["fade"][1])
        x_a = phrase.bar_at_frame(a, float(a_move["fade"][0]) + fade) - start_bar
        x_b = (float(back_frame) - entry_frame_b) / bar_b
        if (x_b - x_a) * bar_s <= config.HANDOFF_MAX_GAP_S:
            return None
        need = max(1, int(round(self.VOICE_QUIET_S / hop)))
        lo = entry_frame_b + max(1.0, x_a - config.HANDOFF_BACK_BARS) * bar_b
        floor_a = float(phrase.frame_at_bar(a, start_bar + 1.0)) + fade
        best = None
        for k in range(max(need, int(lo / SAMPLE_RATE / hop)),
                       min(len(active), int(float(back_frame) / SAMPLE_RATE / hop))):
            if not active[k] or active[k - need:k].any():
                continue
            c = (k - need / 2.0) * hop * SAMPLE_RATE  # in the silence before the line
            x_c = (c - entry_frame_b) / bar_b
            g = stems_mod.voice_gap(a.track_id, self.cache_dir,
                                    float(phrase.frame_at_bar(a, start_bar + x_c)),
                                    self.VOICE_QUIET_S, back_s=bar_s, ahead_s=0.0)
            if g is None or g < floor_a:
                continue
            gap = (x_c - (phrase.bar_at_frame(a, g) - start_bar)) * bar_s
            key = (gap > config.HANDOFF_MAX_GAP_S, abs(x_c - x_a) if gap <= config.HANDOFF_MAX_GAP_S else gap)
            if best is None or key < best[0]:
                best = (key, gap, c, g)
        if best is None or best[1] >= (x_b - x_a) * bar_s:
            return None
        _, _, c, g = best
        a_move["deck_frame"] = g - fade
        a_move["fade"] = [g - fade, fade]
        return max(entry_frame_b, c)

    def _voice_back(self, b, frame: float, bar_b: float, entry_frame_b: float) -> float:
        """Where deck B's voice comes back, near ``frame``: at the start of the
        sung line ``frame`` falls in, else between two words (:meth:`_word_gap_near`).

        djai-perform P1.2: with stems, never earlier than ``frame`` (deck A's
        voice is still there before it) and at a line start the vocals stem
        shows -- the singer silent for VOICE_QUIET_S before it -- within
        VOICE_BACK_BARS; the transcript's guesses only without stems.
        """
        start = stems_mod.line_start(b.track_id, self.cache_dir, frame, Session.VOICE_QUIET_S,
                                     ahead_s=Session.VOICE_BACK_BARS * bar_b / SAMPLE_RATE)
        if start is not None:
            return max(float(entry_frame_b), start)
        if stems_mod.vocal_activity(b.track_id, self.cache_dir) is not None:
            # Stems, but no line starts that near: the voice waits for the
            # far end of the window rather than coming in mid-line.
            later = stems_mod.line_start(b.track_id, self.cache_dir, frame, Session.VOICE_QUIET_S,
                                         ahead_s=4 * bar_b / SAMPLE_RATE)
            if later is not None:
                return later
        start = self._line_start_before(b, frame, bar_b)
        if start is not None and start >= entry_frame_b:
            return start
        return self._word_gap_near(b, frame, bar_b / 2.0)

    def _voice_safe_switches(self, live, b, plan, bars: float, env) -> str | None:
        """Keep a hard switch from cutting a singer. Returns a note, or None.

        djai-perform P1.2. Where deck A's fader falls 12 dB inside
        :data:`SWITCH_S` (a drop hand-over, a spin, a roll, the blend's last
        row) while its singer is mid-word, deck A's voice leaves first, at the
        last silence before it. Where deck B's fader jumps up while its singer
        is mid-line, deck B plays instrumental until its next line starts.
        Stem moves already planned that take the same voice away are left to
        do it. Stems only; without them nothing changes.
        """
        a = live.track.analysis if live.track is not None else None
        if a is None or env is None or bars <= 0 or len(env) < 2:
            return None
        n = int(env.shape[0])
        rows_per_s = n / (float(bars) * 4 * a.beat_period)
        look = max(1, int(round(self.SWITCH_S * rows_per_s)))
        bar_a = 4 * a.beat_period * SAMPLE_RATE
        bar_b = 4 * b.beat_period * SAMPLE_RATE
        quiet = self.VOICE_QUIET_S * SAMPLE_RATE
        notes = []

        def snap(col, falling):
            g = env[:, col]
            for i in range(1, n):
                w = g[max(0, i - look):i]
                if falling and g[i] < 0.125 <= g[i - 1] and w.max() >= 0.5:
                    return i
                if not falling and g[i] >= 0.5 > g[i - 1] and w.min() <= 0.125:
                    return i
            return None

        pending = self._pending_stem_moves
        i = snap(transition.FROM_GAIN, True)
        if i is not None and float(env[max(0, i - look):i, transition.LOOP_BEATS].max()) > 0:
            i = None  # deck A is rolling a sung word into the switch: the effect itself
        if i is not None and self.stems_ready(a):
            at = float(plan.start_frame) + i / n * float(bars) * bar_a
            voiceless = any(m["deck"] == self.live_deck and m["mix"] in ("instrumental", "drums_only")
                            and float(m["deck_frame"]) <= at for m in pending)
            if not voiceless and (stems_mod.voice_at(a.track_id, self.cache_dir, at)
                                  or stems_mod.voice_at(a.track_id, self.cache_dir, at + quiet)):
                gap = stems_mod.voice_gap(a.track_id, self.cache_dir, at, self.VOICE_QUIET_S,
                                          back_s=4 * bar_a / SAMPLE_RATE)
                if gap is not None and gap >= float(plan.start_frame):
                    fade = min(self.SWITCH_FADE_S * SAMPLE_RATE, max(1.0, gap - plan.start_frame))
                    pending.append({
                        "deck": self.live_deck, "mix": "instrumental",
                        "deck_frame": gap - fade, "fade": [gap - fade, fade],
                        "reason": "voice-safe switch: deck A's singer stops before its fader drops",
                    })
                    notes.append(f"deck A's voice leaves {(at - gap) / SAMPLE_RATE:.2f} s before "
                                 "its fader drops, where the singer stops")
        j = snap(transition.TO_GAIN, False)
        if j is not None and self.stems_ready(b):
            at = float(plan.entry_frame_b) + j / n * float(bars) * bar_b
            handled = any(m["deck"] == self.cued_deck() for m in pending)
            if not handled and (stems_mod.voice_at(b.track_id, self.cache_dir, at)
                                and stems_mod.voice_at(b.track_id, self.cache_dir, at - quiet)):
                back = stems_mod.line_start(b.track_id, self.cache_dir, at, self.VOICE_QUIET_S,
                                            ahead_s=4 * bar_b / SAMPLE_RATE)
                if back is not None:
                    pending.append({"deck": self.cued_deck(), "mix": "instrumental",
                                    "deck_frame": float(plan.entry_frame_b),
                                    "reason": "voice-safe switch: deck B lands mid-line"})
                    pending.append({"deck": self.cued_deck(), "mix": "original",
                                    "deck_frame": float(back),
                                    "reason": "voice-safe switch: deck B's voice at its next line"})
                    notes.append(f"deck B's voice waits {(back - at) / SAMPLE_RATE:.2f} s "
                                 "for its next line")
        return "; ".join(notes) or None

    #: A fader falling (or rising) 12 dB inside this is a switch, not a fade, s.
    SWITCH_S: float = 0.25
    #: The voice's own fade before a switch, in seconds: the end of a word's tail.
    SWITCH_FADE_S: float = 0.08

    #: A voice may end, or start, only next to this much silence in the
    #: vocals stem, in seconds (djai-perform P1.2; the eval's mid-word test).
    VOICE_QUIET_S: float = 0.06
    #: How far after its planned return deck B's voice may wait for a line
    #: start, in bars.
    VOICE_BACK_BARS: float = 1.5
    #: Deck B's voice returns over a short exit once deck A's fader is under
    #: this (was 0.5: deck A at half still sings over it).
    VOICE_BACK_UNDER: float = 0.25

    def _line_start_before(self, b, frame: float, bar_b: float) -> float | None:
        """Start of deck B's sung line that ``frame`` falls in, or None.

        Round 4 (#11, I'm Good: "the second track vocals come in mid
        sentence"). A singer who never pauses still breathes before a line:
        of the words starting in the bar before ``frame``, the one after the
        deepest dip in the vocals stem, :data:`LINE_BREATH_DB` under the bar's
        median at least. Whisper's own line breaks were no use there -- it
        made a 0.48 s pause inside "night of my life". None when ``frame`` is
        not inside a line (no word within :data:`LINE_END_GAP_S` before it),
        without words or stems, or with no breath that deep.
        ``config.TRANSITION_VOICE_AT_LINE_START`` off: None.

        ponytail: the deepest breath in one bar; I'm Good's "Baby" beat the
        comma before "for the ride" by 1.5 dB. A 2-bar line grid would tie-break.
        """
        if not config.TRANSITION_VOICE_AT_LINE_START:
            return None
        words = sorted(stems_mod.words(b.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        t = frame / SAMPLE_RATE
        before = [w for w in words if float(w["s"]) <= t]
        if not before or (self._word_across(words, frame) is None
                          and t - max(float(w["e"]) for w in before) >= self.LINE_END_GAP_S):
            return None
        return self._breath_line_start(b, words, t - bar_b / SAMPLE_RATE, t)

    def _line_start_after(self, b, frame: float, bar_b: float) -> float | None:
        """Start of deck B's next sung line within 1.5 bars after ``frame``, if
        ``frame`` falls inside a line; None otherwise.

        Round 10 (#11: the room heard I'm Good's voice come back on its drop
        mid-line, "...yeah, I'm feeling alright"). A voice that comes back at a
        drop cannot go earlier -- deck A is still singing -- so it waits for
        the next line's breath ("Baby, I'm gonna have...", a bar later).
        """
        if not config.TRANSITION_VOICE_AT_LINE_START:
            return None
        words = sorted(stems_mod.words(b.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        t = frame / SAMPLE_RATE
        before = [w for w in words if float(w["s"]) <= t]
        if not before or (self._word_across(words, frame) is None
                          and t - max(float(w["e"]) for w in before) >= self.LINE_END_GAP_S):
            return None
        return self._breath_line_start(b, words, t + 1e-3, t + 1.5 * bar_b / SAMPLE_RATE)

    def _breath_line_start(self, b, words, lo: float, hi: float) -> float | None:
        """Frame just before the word starting in ``[lo, hi]`` seconds that
        follows the deepest dip in deck B's vocals stem, :data:`LINE_BREATH_DB`
        under the window's median at least; None without one."""
        hop = self.LINE_BREATH_HOP_S
        n = int(round((hi - lo + self.LINE_BREATH_LOOK_S) / hop))
        bounds = [(lo - self.LINE_BREATH_LOOK_S + k * hop) * SAMPLE_RATE for k in range(n + 1)]
        try:
            levels = stems_mod.vocal_levels(b.track_id, self.cache_dir, bounds)
        except Exception:  # noqa: BLE001 - no stem, no breath to find
            levels = None
        if not levels:
            return None
        median = float(np.median(levels))
        best, depth = None, self.LINE_BREATH_DB
        for w in words:
            s = float(w["s"])
            if not lo <= s <= hi:
                continue
            i1 = int((s - (lo - self.LINE_BREATH_LOOK_S)) / hop)
            i0 = max(0, i1 - int(round(self.LINE_BREATH_LOOK_S / hop)))
            if i1 <= i0:
                continue
            dip = median - min(levels[i0:i1])
            if dip >= depth:
                best, depth = s, dip
        if best is None:
            return None
        return (best - self.VOICE_LEAD_S) * SAMPLE_RATE

    def _word_gap_near(self, b, frame: float, window: float) -> float:
        """``frame`` moved off a word of deck B's, if it falls in one: to just
        before the start of the next word after a gap between two words,
        whichever such point is nearest within ``window`` frames. ``frame``
        itself when it is not inside a word, or there is no gap that near, or
        deck B has no trusted words."""
        words = sorted(stems_mod.words(b.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        if not words or self._word_across(words, frame) is None:
            return frame
        points, latest = [], -1.0
        for w, nxt in zip(words, words[1:]):
            latest = max(latest, float(w["e"]))
            if float(nxt["s"]) - latest >= self.WORD_GAP_MIN_S:
                points.append((float(nxt["s"]) - self.VOICE_LEAD_S) * SAMPLE_RATE)
        near = [p for p in points if abs(p - frame) <= window]
        return min(near, key=lambda p: abs(p - frame)) if near else frame

    def _vocal_exit(self, a, exit_bar: float, fade: float) -> list[float]:
        """``[fade_start, fade]`` for deck A's voice to be gone by ``exit_bar``.

        Phase 7b step 3: never inside a word. A word the bar line would cut is
        dropped whole -- the fade ends in the gap before it -- unless that gap
        is more than a bar back (a note held over the line), when the word is
        let finish instead. Without words (no transcript, stale stems) the
        fade ends on the bar line, as in 7a.
        """
        end = float(phrase.frame_at_bar(a, exit_bar))
        words = stems_mod.words(a.track_id, self.cache_dir) or []
        earliest = end - 4 * a.beat_period * SAMPLE_RATE
        t = end
        while (w := self._word_across(words, t)) is not None and t >= earliest:
            t = w["s"] * SAMPLE_RATE
        if t < earliest:
            held = self._word_across(words, end)
            t = held["e"] * SAMPLE_RATE if held is not None else end
        # djai-perform P1.2: the transcript's word times are not to be trusted
        # (listening lessons); the vocals stem is. The fade ends where the
        # singer has stopped for VOICE_QUIET_S -- a beat back at most, else a
        # beat on -- not inside a sung word.
        return self._snap_voice_end(a, t - fade, fade)

    def _snap_voice_end(self, a, fade_start: float, fade: float) -> list[float]:
        """``[fade_start, fade]`` moved so the fade ends where deck A's singer
        has stopped for VOICE_QUIET_S in the vocals stem: up to a bar back,
        else a beat on. Unchanged without stems or such a silence."""
        end = float(fade_start) + float(fade)
        gap = stems_mod.voice_gap(a.track_id, self.cache_dir, end, self.VOICE_QUIET_S,
                                  back_s=a.beat_period * 4, ahead_s=a.beat_period)
        if gap is None:
            return [float(fade_start), float(fade)]
        return [gap - float(fade), float(fade)]

    def _vocal_rests(self, a, lines) -> tuple[list[int], list[float]]:
        """``(breath lines, last-beat level per line)`` in ``a``'s vocals stem.

        A breath: the :data:`VOCAL_BREATH_BEATS` beats before a bar line all
        :data:`VOCAL_BREATH_DB` under the window's level. Levels are -120 per
        line (no breaths) when the stem cannot be read.
        """
        if not lines:
            return [], []
        beat = a.beat_period * SAMPLE_RATE
        width = int(self.VOCAL_BREATH_BEATS)
        bounds = []
        for line in lines:
            f = float(phrase.frame_at_bar(a, line))
            bounds += [f - k * beat for k in range(width, -1, -1)]
        try:
            levels = stems_mod.vocal_levels(a.track_id, self.cache_dir, bounds)
        except Exception as exc:  # noqa: BLE001 - no breath found is the fallback
            log.warning("vocal levels for %s failed: %s", a.title, exc)
            levels = None
        if not levels:
            return [], [-120.0] * len(lines)
        window = float(np.median(levels))
        step = width + 1  # width beats before each line, then the gap to the next
        per_line = [levels[i * step:i * step + width] for i in range(len(lines))]
        # A word the line itself would cut is no phrase end (7b step 3): the
        # stem dips there, but the transcript says the singer is mid-word.
        words = stems_mod.words(a.track_id, self.cache_dir) or []
        breaths = [line for line, beats in zip(lines, per_line)
                   if beats and max(beats) <= window - self.VOCAL_BREATH_DB
                   and self._word_across(words, float(phrase.frame_at_bar(a, line))) is None]
        return breaths, [beats[-1] if beats else -120.0 for beats in per_line]

    def _swap_before_the_voice(self, params, b, entry_frame_b, bars: float,
                               total_frames: int, bpm: float):
        """Bring the bass swap forward to where deck B's singer is first heard.

        7a D10 (ear check #2, #3: "bass kicks from the first track mask up
        the vocals from the second track"). Deck A's kick can only leave once
        deck B's carries the beat -- the floor rule holds it until then -- so
        the low end changes hands on the bar the incoming voice starts, not
        several bars into it -- but not before the crossover: until deck B is
        the louder deck its voice is not what the room hears, and swapping
        earlier left 4 bars 8 dB down (#3) and deepened #6's dip to -15 dB.
        Blends of 8 bars or more, as for stem moves.
        """
        if bars < 8 or params.deck_a_hold_bars >= bars:
            return params, None  # held whole to the drop (D23): nothing moves early
        swap = params.low_swap_bar if params.low_swap_bar is not None else bars / 2
        entry_bar_b = phrase.bar_at_frame(b, entry_frame_b)
        sings = self._incoming_voice_bar(b, entry_bar_b, bars, self._pending_stem_moves,
                                         self.cued_deck())
        if sings is None:
            return params, None
        cross = self._crossover_bar(self._envelope_for(params, total_frames, bpm), bars)
        bar = max(1, int(math.ceil(sings - 1e-6)), int(math.ceil((cross or 0.0) - 1e-6)))
        if bar >= swap:
            return params, None
        params = dataclasses.replace(
            params, low_swap_bar=bar,
            deck_b_low_delay_bars=min(int(params.deck_b_low_delay_bars), bar))
        return params, f"bass swap at bar {bar}, where the incoming voice starts"

    @staticmethod
    def _incoming_voice_bar(b, entry_bar_b: float, bars: float, moves, idle_name) -> float | None:
        """Blend bar where deck B's singer is first heard, or None: its own
        vocal bars, or later when a handoff keeps its voice back until then."""
        held = [m for m in moves if m["deck"] == idle_name
                and m["mix"] == "original"]
        for start, end in (b.vocal_bars or []):
            if end > entry_bar_b and start < entry_bar_b + bars:
                first = max(float(start), entry_bar_b) - entry_bar_b
                if held:
                    back = min(m["deck_frame"] for m in held)
                    first = max(first, phrase.bar_at_frame(b, back) - entry_bar_b)
                return first if first < bars else None
        return None

    #: Phase 7b (#9): the window lengths a showy exit gesture is aligned in.
    #: At least the 8-bar run-up that puts deck B on a phrase line (7a D11);
    #: longer blends are blends, not gestures.
    GESTURE_ALIGN_BARS: tuple[float, float] = (8.0, 16.0)

    #: Phase 7b D30: the most bars deck B's entry moves later for its bass.
    BASS_ENTRY_MAX_BARS: int = 8

    #: Bars of deck B's audio kept after a blend ends, so its own playing
    #: and the next cue have somewhere to stand.
    BLEND_RUNWAY_BARS: int = 4

    def _room_on_deck_b(self, b, entry_frame_b: float, bpm: float) -> float:
        """Whole bars a blend may last given deck B's audio after its entry,
        less BLEND_RUNWAY_BARS (at the mix's tempo)."""
        if bpm <= 0:
            return float("inf")
        left_s = float(b.duration_s) - float(entry_frame_b) / SAMPLE_RATE
        return float(math.floor(left_s / (4 * 60.0 / bpm)) - self.BLEND_RUNWAY_BARS)

    def _floor_for_preset(self, params, live, b, start_frame, entry_frame_b, bars: float,
                          total_frames: int, bpm: float):
        """``(params, note)``: a blend preset whose envelope leaves bars where
        neither deck's music has bass under an open fader becomes the same
        preset as params, renamed ``<style>+floor``, with the floor repair
        applied -- when that leaves fewer such bars. Unchanged otherwise.
        """
        a = live.track.analysis
        design = float(params.length_bars)
        a_bass, b_bass = self._bass_bars(a, start_frame, b, entry_frame_b, bars, design)
        if not a_bass or not b_bass:
            return params, None
        env = transition.build_envelope(params.name, total_frames, self.engine.blocksize,
                                        bpm, SAMPLE_RATE)
        before = transition.floor_bars(env, design, a_bass=a_bass, b_bass=b_bass)
        if not before:
            return params, None
        a_level, b_level = self._floor_levels(a, start_frame, b, entry_frame_b, bars)
        as_params = dataclasses.replace(transition.preset_params(params.name),
                                        name=f"{params.name}+floor")
        fixed, _note = transition.repair_floor(
            as_params, total_frames, self.engine.blocksize, bpm, SAMPLE_RATE,
            a_level=a_level, b_level=b_level, a_bass=a_bass, b_bass=b_bass)
        env2 = transition.build_envelope_from_params(fixed, total_frames, self.engine.blocksize,
                                                     bpm, SAMPLE_RATE)
        after = transition.floor_bars(env2, design, a_bass=a_bass, b_bass=b_bass)
        if len(after) >= len(before):
            return params, None
        return fixed, (f"{params.name} would leave {len(before)} bar(s) with no bass; "
                       f"repaired to {len(after)}")

    def _bass_entry_shift(self, params, a, start_frame, b, entry_frame_b, bars: float,
                          total_frames: int | None = None, bpm: float = 0.0) -> int:
        """Whole bars to enter deck B later so its bass arrives on the swap
        (0: it already does, or cannot).

        The swap that will play: the design's, or earlier where the floor rule
        brings it forward (:func:`transition.repair_floor`: deck A's fader is
        too far down to carry the floor past it -- Animals at bar 12 of 24,
        the design's swap at 18, ear check #2, #3). Generated designs with a
        managed swap only. Deck B's bass arriving after that -- two bars
        running, :func:`analysis.bass_present` -- moves the entry by the
        difference in real bars, up to :data:`BASS_ENTRY_MAX_BARS`, keeping
        the usual runway.
        """
        if not str(getattr(params, "name", "")).startswith("gen_") or params.low_swap_bar is None:
            return 0
        swap = int(params.low_swap_bar)
        if total_frames:
            # The swap that will play: D10 moves it to deck B's voice, the
            # floor rule brings it forward -- Animals' swap was designed at 18
            # and played at 12 (ear check #2, #3).
            voiced, _n = self._swap_before_the_voice(params, b, entry_frame_b, bars,
                                                      int(total_frames), float(bpm))
            # The same inputs the armed repair gets (djai-perform P1.1), so
            # the swap predicted here is the one that plays.
            a_level, b_level = self._floor_levels(a, start_frame, b, entry_frame_b, bars)
            a_bass, b_bass_now = self._bass_bars(a, start_frame, b, entry_frame_b, bars,
                                                 float(params.length_bars))
            kept, _note = transition.repair_floor(voiced, int(total_frames), self.engine.blocksize,
                                                  float(bpm), SAMPLE_RATE, a_level=a_level,
                                                  b_level=b_level, a_bass=a_bass, b_bass=b_bass_now)
            for p in (voiced, kept):
                if p.low_swap_bar is not None:
                    swap = min(swap, int(p.low_swap_bar))
        design = float(params.length_bars)
        _a_bass, b_bass = self._bass_bars(a, start_frame, b, entry_frame_b, bars, design)
        if not b_bass:
            return 0
        b_from = next((k for k in range(len(b_bass))
                       if b_bass[k] and (k + 1 >= len(b_bass) or b_bass[k + 1])), None)
        if b_from is None or b_from <= swap:
            return 0
        later = int(math.ceil((b_from - swap) * float(bars) / max(1e-6, design) - 1e-6))
        if later > self.BASS_ENTRY_MAX_BARS:
            return 0
        bar_frames = 4 * b.beat_period * SAMPLE_RATE
        # Not in the middle of one of deck B's sung lines: Club Can't Handle
        # Me started on "...handling me right / now" (ear check #4, #3). A few
        # bars later still lands its bass by the swap, sooner if anything.
        for extra in range(0, 5):
            entry = entry_frame_b + (later + extra) * bar_frames
            if not transition.entry_has_runway(b, entry / SAMPLE_RATE):
                break
            if not self._mid_line(b, entry):
                return later + extra
        entry = entry_frame_b + later * bar_frames
        return later if transition.entry_has_runway(b, entry / SAMPLE_RATE) else 0

    def _mid_line(self, b, frame: float) -> bool:
        """Does ``frame`` fall inside one of deck B's sung lines -- in a word, or
        with words less than :data:`LINE_END_GAP_S` either side? False without
        trusted words."""
        words = stems_mod.words(b.track_id, self.cache_dir) or []
        if not words:
            return False
        t = frame / SAMPLE_RATE
        before = [float(w["e"]) for w in words if float(w["s"]) < t]
        after = [float(w["s"]) for w in words if float(w["s"]) >= t]
        if self._word_across(words, frame) is not None:
            return True
        near_before = bool(before) and t - max(before) < self.LINE_END_GAP_S
        near_after = bool(after) and min(after) - t < self.LINE_END_GAP_S
        return near_before and near_after

    #: Phase 7b D29: a showy exit this short keeps deck A whole.
    SHORT_EXIT_BARS: float = 8.0

    #: Round 3 (#9): the most bars a short exit slides toward a vocal pause.
    EXIT_SLIDE_MAX_BARS: int = 3

    def _slide_to_pause(self, a, start_frame: float, bars: float, params,
                        total_frames: int, bpm: float) -> int:
        """Whole bars to move a short exit so it cuts between deck A's words.

        The cut-out is where deck A's fader first falls under half. 0 when it
        already falls between words, deck A has no trusted words, no slide up
        to :data:`EXIT_SLIDE_MAX_BARS` finds a gap, or the window would run
        past deck A's mix-out. ``config.TRANSITION_EXIT_ON_PAUSE`` off: 0.
        """
        if not config.TRANSITION_EXIT_ON_PAUSE or a.bpm <= 0 or not total_frames:
            return 0
        words = sorted(stems_mod.words(a.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        if not words:
            return 0
        env = self._envelope_for(params, int(total_frames), float(bpm))
        under = np.nonzero(env[:, transition.FROM_GAIN] < 0.5)[0]
        if not under.size:
            return 0
        at = lambda row: float(start_frame) + float(row) / env.shape[0] * float(total_frames)
        points = [at(under[0])]
        # Round 4 (operator, Wild Ones: "backspin timing doesn't make any
        # sense"): the spin set off inside Sia's "wild ... ones". Where deck A
        # leaves normal play -- its rate or fader moves -- is between words too.
        moved = np.nonzero((np.abs(env[:, transition.RATE_A] - 1.0) > 1e-3)
                           | (env[:, transition.FROM_GAIN] < 0.99))[0]
        if moved.size and moved[0] < under[0]:
            points.append(at(moved[0]))
        bar_frames = 4 * 60.0 / a.bpm * SAMPLE_RATE
        end = float(start_frame) + float(total_frames)
        mix_out = float(a.mix_out) * SAMPLE_RATE if a.mix_out else float("inf")
        for k in range(self.EXIT_SLIDE_MAX_BARS + 1):
            if end + k * bar_frames > mix_out:
                return 0
            if all(self._word_across(words, p + k * bar_frames) is None for p in points):
                return k
        return 0

    #: Round 11: the hand-over trim -- the most it lifts deck B, the least
    #: difference it acts on, the bars measured either side, the bars it eases back over.
    TRIM_MAX_DB: float = 3.0
    TRIM_MIN_DB: float = 1.0
    TRIM_MEASURE_BARS: int = 4
    TRIM_EASE_BARS: int = 16

    def _hand_over_trim_db(self, live_track, start_frame: float, bars: float, incoming,
                           entry_frame_b: float, rate_b: float, moves=(), decks=("a", "b")) -> float:
        """dB to lift deck B by at the hand-over, 0 for none.

        Round 11 (#11, a DJ's-ear review: "the emotional peak of the lyric is
        also the dynamic low point ... a soft landing right where the track
        should be hitting hardest"). Tracks are matched on their whole-track
        loudness, and I'm Good's drop sits 3 dB under Rock My Body's. A DJ
        trims the incoming channel to meet it: deck A's last
        :data:`TRIM_MEASURE_BARS` before the hand-over against deck B's first
        that many after it, both as loaded (normalised), the difference if
        deck B is at least :data:`TRIM_MIN_DB` quieter, at most
        :data:`TRIM_MAX_DB`. ``config.TRANSITION_HAND_OVER_TRIM`` off: 0.
        """
        if not config.TRANSITION_HAND_OVER_TRIM or live_track is None or incoming is None:
            return 0.0
        a, b = live_track.analysis, incoming.analysis
        if a.beat_period <= 0 or b.beat_period <= 0:
            return 0.0
        start_bar = phrase.bar_at_frame(a, start_frame)
        b_bar = phrase.bar_at_frame(b, entry_frame_b) + float(bars)
        n = self.TRIM_MEASURE_BARS

        def level(track, an, lo_bar, hi_bar, deck=None):
            lo = max(0, int(phrase.frame_at_bar(an, lo_bar)))
            hi = max(0, int(phrase.frame_at_bar(an, hi_bar)))
            if hi <= lo:
                return None
            # What the deck plays there: its stem moves split the window,
            # each part the mix that is in by then (round 12).
            mine = sorted((m for m in moves if m.get("deck") == deck), key=lambda m: m["deck_frame"])
            cuts = [lo] + [int(m["deck_frame"]) for m in mine if lo < m["deck_frame"] < hi] + [hi]
            energy, count = 0.0, 0
            for p0, p1 in zip(cuts, cuts[1:]):
                mix = next((m["mix"] for m in reversed(mine) if int(m["deck_frame"]) <= p0), "original")
                seg = self._mix_window(track, mix, p0, p1)
                energy += float(np.sum(seg.astype(np.float64) ** 2))
                count += seg.size
            return 10.0 * math.log10(energy / count + 1e-12) if count else None

        # What the room had from deck A: the louder of its last bars before
        # the blend and before the hand-over -- #11's last two bars before the
        # hand-over are Rock My Body's bass-less build, its drop is before it.
        ends = [v for v in (level(live_track, a, start_bar - n, start_bar, decks[0]),
                            level(live_track, a, start_bar + float(bars) - n, start_bar + float(bars),
                                  decks[0]))
                if v is not None]
        la = max(ends) if ends else None
        lb = level(incoming, b, b_bar, b_bar + n, decks[1])
        if la is None or lb is None:
            return 0.0
        gap = la - lb
        return round(min(self.TRIM_MAX_DB, gap), 2) if gap >= self.TRIM_MIN_DB else 0.0

    def _mix_window(self, track, mix: str, lo: int, hi: int):
        """``track``'s ``mix`` over frames ``lo``..``hi``, as loaded (normalised).

        The full track for "original" or a mix without stems on disk; else the
        named stems summed, at the track's loudness gain like load_mix."""
        names = stems_mod.MIXES.get(mix)
        if mix in ("original", "full") or not names or stems_mod.cached(
                track.analysis.track_id, self.cache_dir) is None:
            return track.audio[lo:hi]
        import soundfile as sf

        out = None
        for name in names:
            data, _sr = sf.read(str(stems_mod.stems_dir(track.analysis.track_id, self.cache_dir)
                                    / f"{name}.flac"), start=lo, stop=hi, dtype="float32",
                                always_2d=True)
            out = data if out is None else out[:len(data)] + data[:len(out)]
        gain = float(getattr(track.analysis, "track_gain_db", 0.0) or 0.0)
        return out * np.float32(10.0 ** (gain / 20.0)) if out is not None else track.audio[lo:hi]

    #: Phase 7c: the most of deck B's intro a hook entry skips, and how far past
    #: the hand-over its entry is judged for a voice or a drop.
    HOOK_SKIP_MAX_BARS: int = 32
    HOOK_LOOK_AFTER_BARS: int = 8

    def _hook_entry_frame(self, b, entry_frame_b: float, bars: float) -> int | None:
        """Deck B's frame to enter on so its hook is the hand-over, or None.

        Phase 7c (operator Q3, after 7b's D27 hook entries were reverted).
        Only when the entry as placed brings nothing: no sung bar and no drop
        from the entry to :data:`HOOK_LOOK_AFTER_BARS` past the hand-over --
        an intro handing over into more intro. The first of deck B's hook bars
        (``vocal_cues["hook_bars"]``) it can reach by skipping at most
        :data:`HOOK_SKIP_MAX_BARS` of it. ``config.TRANSITION_HOOK_ENTRY``
        off, or no hook bars: None.
        """
        if not config.TRANSITION_HOOK_ENTRY:
            return None
        hooks = sorted(float(h) for h in (getattr(b, "vocal_cues", None) or {}).get("hook_bars") or [])
        if not hooks:
            return None
        eb = phrase.bar_at_frame(b, entry_frame_b)
        end = eb + float(bars) + self.HOOK_LOOK_AFTER_BARS
        drops = [float(s["start_bar"]) for s in sections_mod.drop_entries(b.sections or [])]
        if b.has_vocals_between(eb, end) or any(eb <= d < end for d in drops):
            return None
        for h in hooks:
            at = phrase.bar_at_frame(b, h * SAMPLE_RATE) - float(bars)
            if eb < at <= eb + self.HOOK_SKIP_MAX_BARS:
                return int(round(phrase.frame_at_bar(b, at)))
        return None

    #: Round 12: deck B this much calmer (intensity, 0..1) than deck A turns a
    #: drop hand-over into a cool-down, with deck A's last bars echoed out.
    COOL_DOWN_DELTA: float = 0.1
    COOL_DOWN_ECHO_BARS: int = 2

    @staticmethod
    def _calmer_by(a, b) -> float | None:
        """How much calmer deck B's track is than deck A's (intensity), or None.
        ``config.TRANSITION_COOL_DOWN`` off: None."""
        ia, ib = getattr(a, "intensity", None), getattr(b, "intensity", None)
        if not config.TRANSITION_COOL_DOWN or ia is None or ib is None:
            return None
        return float(ia) - float(ib)

    #: Round 8: deck A's bass gone this many bars running is a break to end before.
    BREAK_RUN_BARS: int = 4
    #: ... and deck B may skip this much of its intro to land its drop on the hand-over.
    BREAK_INTRO_SKIP_BARS: int = 16
    #: Round 9: how long the two overlap before that hand-over.
    BREAK_BLEND_BARS: int = 4

    def _end_before_the_break(self, a, start_frame: float, bars: float, b,
                              entry_frame_b: float) -> int:
        """Bars to shorten a blend to, so it ends before deck A's music loses
        its bass; 0 to leave it.

        Round 8 (#11, Rock My Body -> I'm Good: "the transition needs to happen
        faster in order for no gap to exist"). The 24-bar blend ran on through
        16 bars of Rock My Body's build, its bass gone and nearly all voice.
        Where deck A's bass is gone :data:`BREAK_RUN_BARS` bars running inside
        the blend, and deck B's music has bass from there, the blend ends on
        the 4-bar line at or after the break starts -- at least
        :data:`phrase.MIN_TRANSITION_BARS` -- and deck A's break is skipped.
        ``config.TRANSITION_END_BEFORE_BREAK`` off, or without bass bars: 0.
        """
        if not config.TRANSITION_END_BEFORE_BREAK:
            return 0
        n = int(math.floor(bars))
        a_bass = an.bass_present(a, phrase.bar_at_frame(a, start_frame), n)
        b_bass = an.bass_present(b, phrase.bar_at_frame(b, entry_frame_b), n + self.BREAK_RUN_BARS)
        if not a_bass or not b_bass:
            return 0
        run = self.BREAK_RUN_BARS
        gap = next((k for k in range(1, n - run + 1) if not any(a_bass[k:k + run])), None)
        if gap is None:
            return 0
        end = max(int(phrase.MIN_TRANSITION_BARS), int(math.ceil(gap / 4.0) * 4))
        if end >= n or not all(b_bass[max(0, end - 1):end + run]):
            return 0
        return end

    #: How far either side of a beat a word may start and still count as on it.
    ROLL_WORD_SLACK_BEATS: float = 0.125

    #: Round 5: the beats a word loop may wait into the window for its word.
    ROLL_WORD_SEARCH_BEATS: int = 8

    def _roll_on_a_word(self, a, start_frame: float) -> tuple[int, float]:
        """``(beats into the window, slice in beats)`` for the loop roll.

        Round 4 (operator: "looped words do also need to make sense"): the
        roll loops from the beat it engages on, so that beat is what the room
        hears stuttered. Round 5 ("enter the loop and not play anything after
        it ... loop a specific word"): its first loops were a bar long and
        carried the three beats sung after the word. Now the first beat in
        the window's first :data:`ROLL_WORD_SEARCH_BEATS` on which one of deck
        A's words starts, with no word running over it and nothing new sung
        before the next beat -- Whisper's overlapping second reading of the
        same word does not count -- is looped one beat long: that word. Else
        round 4's beat, where a word starts, with the roll's own lengths
        (slice 0). ``(0, 0.0)`` without trusted words.
        """
        words = sorted(stems_mod.words(a.track_id, self.cache_dir) or [], key=lambda w: w["s"])
        if not words or a.beat_period <= 0:
            return 0, 0.0
        beat = a.beat_period * SAMPLE_RATE
        slack = self.ROLL_WORD_SLACK_BEATS * beat
        fallback = None
        for k in range(self.ROLL_WORD_SEARCH_BEATS):
            on = float(start_frame) + k * beat
            starts = [w for w in words if abs(float(w["s"]) * SAMPLE_RATE - on) <= slack]
            if not starts or self._word_across(words, on - slack) is not None:
                continue
            if fallback is None and k < 4:
                fallback = k
            # The word and every reading overlapping it, as one sung word.
            end = max(float(w["e"]) for w in starts) * SAMPLE_RATE
            for w in words:
                if on - slack <= float(w["s"]) * SAMPLE_RATE < end:
                    end = max(end, float(w["e"]) * SAMPLE_RATE)
            nxt = [w for w in words if end <= float(w["s"]) * SAMPLE_RATE < on + beat - slack]
            if end <= on + beat and not nxt:
                return k, 1.0
        return (fallback or 0), 0.0

    def _short_exit(self, params, bars: float) -> bool:
        """A generated showy exit gesture of at most :data:`SHORT_EXIT_BARS`,
        or the backspin preset (round 4: the operator's named spin cut Sia
        mid-word)?"""
        name = str(getattr(params, "name", ""))
        return ((name == "backspin" or (name.startswith("gen_")
                                        and transition.FAMILIES.get(name[4:]) == "showy"))
                and float(bars) <= self.SHORT_EXIT_BARS and params.double_drop_bars <= 0)

    def _gesture_entry(self, params, track_b, bars: float):
        """``(entry frame, what)`` putting deck B's strong bar at a showy exit
        gesture's end, or None.

        Every showy family's gesture is at the window's end (a spin, a brake,
        an echo, a stutter, a riser); deck B's strongest real drop lands there
        (:meth:`_drop_entry_frame`, which also keeps its run-up and runway),
        else its hook. Generated designs only: an operator's named style and a
        double drop place themselves.
        """
        name = str(getattr(params, "name", ""))
        family = name[4:] if name.startswith("gen_") else None
        lo, hi = self.GESTURE_ALIGN_BARS
        if (family is None or transition.FAMILIES.get(family) != "showy"
                or params.double_drop_bars > 0 or not lo <= float(bars) <= hi):
            return None
        entry = Session._drop_entry_frame(track_b, float(bars))
        if entry is not None:
            return int(entry), "its strongest drop"
        vc = getattr(track_b, "vocal_cues", None) or {}
        if vc.get("hook") is None or track_b.bpm <= 0:
            return None
        bar_frames = 4 * 60.0 / track_b.bpm * SAMPLE_RATE
        entry = int(round(float(vc["hook"]) * SAMPLE_RATE - float(bars) * bar_frames))
        if entry < 0 or not transition.entry_has_runway(track_b, entry / SAMPLE_RATE):
            return None
        return entry, f"its {vc.get('hook_label') or 'hook'}"

    #: Phase 7b D25: the most a blend runs past its planned end waiting for
    #: deck B's music.
    HAND_OFF_WAIT_MAX_BARS: int = 8

    @staticmethod
    def _bar_level(track, bar: float) -> float:
        """A track's music in bar ``bar`` (phrase numbering), 0..1 of its median
        beat, as :func:`transition.bar_levels` measures it. 1.0 unmeasured."""
        rms = np.asarray(getattr(track, "beat_rms", None) or [], dtype=float)
        if rms.size == 0:
            return 1.0
        beat = int(round(phrase.beat_at_frame(track, phrase.frame_at_bar(track, bar))))
        seg = rms[max(0, beat):max(0, beat) + 4]
        median = float(np.median(rms)) or 1.0
        return min(1.0, float(seg.mean()) / median) if seg.size else 1.0

    def _hand_off_wait(self, a, start_frame, bars: float, b, entry_frame_b) -> int:
        """Bars to run a blend past its end so deck A leaves into deck B's music.

        Deck B's two bars after the planned end at or over
        :data:`transition.ARRIVED_LEVEL`: none. Otherwise the first bar from
        which two are, within :data:`HAND_OFF_WAIT_MAX_BARS` and before deck
        A's own mix-out. A deck B that stays quiet longer is its music, not a
        dip, and holding deck A would not help: none then either.
        """
        arrived = transition.ARRIVED_LEVEL
        end_b = phrase.bar_at_frame(b, entry_frame_b) + bars
        levels = [self._bar_level(b, end_b + j) for j in range(self.HAND_OFF_WAIT_MAX_BARS + 2)]
        if levels[0] >= arrived and levels[1] >= arrived:
            return 0
        back = next((j for j in range(1, self.HAND_OFF_WAIT_MAX_BARS + 1)
                     if levels[j] >= arrived and levels[j + 1] >= arrived), None)
        if back is None:
            return 0
        room = float(a.mix_out_bar) - (phrase.bar_at_frame(a, start_frame) + bars)
        return back if back <= room else 0

    @staticmethod
    def _floor_levels(a, start_frame, b, entry_frame_b, bars):
        """Each deck's music per blend bar (7a D9): deck A from where the blend
        starts, deck B from where it enters."""
        return (transition.bar_levels(a, phrase.bar_at_frame(a, start_frame), bars),
                transition.bar_levels(b, phrase.bar_at_frame(b, entry_frame_b), bars))

    def _envelope_for(self, params, total_frames: int, bpm: float):
        """The envelope the engine will run for these params. Control thread."""
        if params.name in transition.STYLES:
            return transition.build_envelope(
                params.name, int(total_frames), self.engine.blocksize, bpm, SAMPLE_RATE
            )
        return transition.build_envelope_from_params(
            params, int(total_frames), self.engine.blocksize, bpm, SAMPLE_RATE
        )

    # --- transition preview (PRE-ROLL WORKER THREAD) -------------------------

    #: Where a transition's shape came from, for the ones the preview leaves
    #: alone: a style the operator named is theirs, and a safety cut is not a
    #: transition to improve.
    PREVIEW_SKIP_SOURCES = ("operator", "safety")

    def _on_pre_roll(self, cmd: Any) -> None:
        """Preview the armed transition, then commit what the preview decided.

        PRE-ROLL WORKER THREAD, handed a command by the scheduler some seconds
        before it is due. Never the tick, never the audio thread. Whatever
        happens in here -- a slow render, a dead model, an exception -- the
        commands already in the scheduler fire on time; the most this can do
        is swap them for better ones while there is still time to.
        """
        if not isinstance(cmd, StartTransition):
            return
        armed = self._armed_preview
        if armed is None or armed["swap"] is not cmd or armed["previewed"]:
            return  # a manual or superseded transition, or already previewed
        armed["previewed"] = True
        params = armed["params"]
        if (
            params.name == "cut"
            or armed["bars"] <= 0
            or armed["source"] in self.PREVIEW_SKIP_SOURCES
        ):
            return
        live = self.engine.deck(cmd.from_deck)
        load = armed["load"]
        if live.track is None or load.track is None:
            return

        self._preview_event("started", params.name)
        # A drop-aligned entry was placed to line the drops up; the preview
        # renders it where it was placed, and nothing it decides may move it.
        preview_params = (
            dataclasses.replace(params, entry_point="mix_in")
            if armed["drop_aligned"] else params
        )
        state = preview_mod.DeckAState(
            analysis=live.track.analysis,
            loaded=live.track,
            transition_at_frame=float(armed["start_frame"]),
        )
        outcome = revise_mod.run_preview(
            state, load.track.analysis, load.track, float(load.start_frame),
            preview_params,
            intent_engine=self.intent_engine,
            supervisor=self.supervisor,
            session_log=self.session_log,
            blocksize=self.engine.blocksize,
            weights=self.critic_weights or None,
        )
        try:
            note = self._commit_preview(cmd, armed, outcome, live)
        except Exception as exc:  # noqa: BLE001 - the armed transition stands
            note = f"commit failed ({type(exc).__name__}: {exc}); armed transition stands"
        outcome.events.append(note)
        self.last_preview = outcome
        self.session_log.write(
            "preview_commit", trigger=f"preview {outcome.status}", action=note,
            elapsed_ms=round(outcome.elapsed_ms, 1),
        )
        self.notify(f"[preview] {outcome.status} in {outcome.elapsed_ms:.0f} ms - {note}")
        self._preview_event("finished", outcome)

    def _commit_preview(self, cmd, armed: dict, outcome, live) -> str:
        """Swap the queued transition for the previewed one, if it is safe to.

        Returns a one-line account of what happened, for the log and the UI.
        """
        margin_s = (cmd.execute_at - self.engine.frames_played) / SAMPLE_RATE
        if margin_s < config.PREVIEW_COMMIT_MARGIN_S:
            return (f"{margin_s:.1f} s to the hand-off is too close to change "
                    f"anything; armed transition stands")
        if outcome.force_cut:
            return self._preview_force_cut(cmd, armed, live)
        if not outcome.changed:
            return "armed transition stands"

        original = armed["params"]
        new = outcome.params
        load = armed["load"]
        notes: list[str] = []

        # A revised preset is no longer the preset, and the arm path builds a
        # named preset from its own builder -- which would quietly throw the
        # revision away. So it is renamed and armed through the params path.
        # A generated shape (SPEC §4) already arms by params; it is renamed
        # too, so the log says the preview changed it.
        if new.name in transition.STYLES or new.name.startswith("gen_"):
            new = dataclasses.replace(new, name=f"{new.name}+preview")
        if armed["drop_aligned"]:
            new = dataclasses.replace(new, entry_point=original.entry_point)

        # Length. Placement was worked back from mix-out for the ARMED length,
        # so a revision may make the blend shorter -- it then ends early, which
        # is safe -- but never longer, which would run past mix-out.
        # Scaled, not subtracted: placement may already have shortened the
        # design to fit before mix-out (measured in a soak: a 24-bar design
        # armed as 9 bars), and taking the revision's bar count off the armed
        # length then went negative.
        armed_bars = float(armed["bars"])
        ratio = float(new.length_bars) / max(float(original.length_bars), 1e-9)
        bars = armed_bars * ratio
        if bars <= 0.0:
            new = dataclasses.replace(new, length_bars=original.length_bars)
            bars = armed_bars
            notes.append("kept the armed length")
        if bars > armed_bars + 1e-9:
            new = dataclasses.replace(new, length_bars=original.length_bars)
            bars = float(armed["bars"])
            notes.append("kept the armed length (a longer blend would pass mix-out)")
        total_frames = transition.transition_frames(
            armed["bpm"], SAMPLE_RATE, transition_bars=bars
        )

        # Entry. Only a real cue, with runway, that does not start a vocal
        # clash the supervisor would refuse.
        entry_frame = load.start_frame
        if new.entry_point != original.entry_point and not armed["drop_aligned"]:
            candidate = preview_mod.resolve_entry_frame(
                load.track.analysis, new, load.start_frame
            )
            env = self._envelope_for(new, total_frames, armed["bpm"])
            clash = self._clash(live, load.track, armed["start_frame"], candidate,
                                bars, env, new.name, log=False)
            if (
                candidate != load.start_frame
                and transition.entry_has_runway(load.track.analysis, candidate / SAMPLE_RATE)
                and clash is None
            ):
                entry_frame = int(round(candidate))
            else:
                new = dataclasses.replace(new, entry_point=original.entry_point)
                notes.append("kept the armed entry (no usable later cue)")

        a_level, b_level = self._floor_levels(
            live.track.analysis, armed["start_frame"], load.track.analysis, entry_frame, bars)
        a_bass, b_bass = self._bass_bars(live.track.analysis, armed["start_frame"],
                                         load.track.analysis, entry_frame, bars, new.length_bars)
        new, floor_note = transition.repair_floor(
            new, int(total_frames), self.engine.blocksize, armed["bpm"], SAMPLE_RATE,
            a_level=a_level, b_level=b_level, a_bass=a_bass, b_bass=b_bass,
            a_voice_until=self._a_voice_exit(live.track.analysis, armed["start_frame"],
                                             bars, new.length_bars),
        )
        if armed["drop_aligned"]:
            new, _held = self._hold_to_the_drop(new, bars)
        if floor_note:
            notes.append(floor_note)
        new_load = dataclasses.replace(load, start_frame=int(entry_frame))
        new_swap = dataclasses.replace(cmd, total_frames=int(total_frames))
        why = self._replace_armed(cmd, load, new_load, new_swap, armed,
                                  lambda: self.engine.arm_transition_params(
                                      new, total_frames, armed["bpm"]))
        if why:
            return why
        armed.update(params=new, bars=bars)
        changed = ", ".join(
            f"{r.field} {r.before!r}->{r.after!r}" for r in outcome.revisions
        )
        self.last_transition_choice = (new.name, self.last_transition_choice[1])
        return "revised: " + changed + ("; " + "; ".join(notes) if notes else "")

    def _preview_force_cut(self, cmd, armed: dict, live) -> str:
        """The grids do not agree: a cut where the blend would have finished.

        Same shape as the vocal-clash fallback in :meth:`arm_transition` -- the
        hand-off stays where it was planned, just without the overlap.
        """
        analysis_a = live.track.analysis
        end_bar = phrase.bar_at_frame(analysis_a, armed["start_frame"]) + armed["bars"]
        cut_frame = int(round(phrase.frame_at_bar(analysis_a, math.floor(end_bar))))
        execute_at = self._engine_frame_at(live, cut_frame
        )
        if (execute_at - self.engine.frames_played) / SAMPLE_RATE < config.PREVIEW_COMMIT_MARGIN_S:
            return "grid clash, but too close to the hand-off to cut; armed transition stands"
        load = armed["load"]
        new_load = dataclasses.replace(
            load, execute_at=execute_at,
            start_frame=int(round(load.track.analysis.mix_in * SAMPLE_RATE)),
            anchor_deck=None,  # a cut has no phase to hold
        )
        new_swap = dataclasses.replace(
            cmd, execute_at=execute_at, total_frames=self.engine.blocksize,
            drop_aligned=False,
        )
        why = self._replace_armed(cmd, load, new_load, new_swap, armed,
                                  lambda: self.engine.arm_transition_plan(
                                      "cut", self.engine.blocksize, armed["bpm"]))
        if why:
            return why
        cut = transition.preset_params("cut")
        armed.update(params=cut, bars=0.0, drop_aligned=False)
        self.last_transition_choice = ("cut", "preview: grids disagree, forced cut")
        self.session_log.write(
            "preview_forced_cut", trigger="phase coherence below threshold",
            action="hard cut at the planned hand-off",
        )
        return "grids disagree: forced a cut at the planned hand-off"

    def _replace_armed(self, cmd, load, new_load, new_swap, armed: dict, arm) -> str | None:
        """Atomically swap the queued pair for a new pair. None on success.

        Validated first, like every command arm_transition queues. Then both
        originals are taken out together; if either has already gone -- fired,
        cancelled by a panic, superseded by a re-arm -- whatever was taken is put
        straight back and nothing changes. The envelope is armed before the new
        StartTransition is queued, so the command can never run an old shape.
        """
        for c in (new_load, new_swap):
            rejection = self.supervisor.validate(c)
            if rejection is not None:
                return f"supervisor refused the revision ({rejection}); armed transition stands"
        with self._preview_lock:
            if self._armed_preview is not armed:
                return "a new transition was armed meanwhile; left alone"
            taken = self.scheduler.cancel_matching(lambda c: c is cmd or c is load)
            if len(taken) != 2:
                for c in taken:
                    self.scheduler.submit(c)
                return "the transition changed underneath the preview; armed transition stands"
            arm()
            armed.update(load=new_load, swap=new_swap)
            self.scheduler.submit(new_load)
            self.scheduler.submit(new_swap)
        return None

    def _clash(self, live, incoming, start_frame, entry_frame_b, bars, env,
               style: str, log: bool) -> str | None:
        """The supervisor's vocal-clash verdict for one placement."""
        a, b = live.track.analysis, incoming.analysis
        return self.supervisor.check_vocal_clash(
            a, b,
            phrase.bar_at_frame(a, start_frame),
            phrase.bar_at_frame(b, entry_frame_b),
            bars, env, style=style, log=log,
        )

    #: Moves tried to get two vocals apart, in bars: deck A earlier, deck B
    #: later, then both. Every one keeps the grid and the transition's length.
    VOCAL_MOVES: tuple[tuple[int, int], ...] = (
        (-8, 0), (0, 8), (-16, 0), (0, 16), (-8, 8), (-16, 16),
    )

    def _avoid_vocal_clash(self, live, incoming, start_frame, entry_frame_b, bars,
                           env, style: str, drop_aligned: bool):
        """A nearby placement with no vocal clash, or None.

        Returns ``(start_frame, entry_frame_b, note)``. Every candidate obeys the
        rules the original did: deck A's start is ahead of the playhead and past
        the supervisor's early-start guard, and deck B keeps its runway.
        """
        from djai.supervisor import (
            DROP_ALIGNED_MIN_START_FRACTION,
            MIN_TRANSITION_START_FRACTION,
        )

        a, b = live.track.analysis, incoming.analysis
        guard = DROP_ALIGNED_MIN_START_FRACTION if drop_aligned else MIN_TRANSITION_START_FRACTION
        total_a = a.duration_s * SAMPLE_RATE
        start_bar = phrase.bar_at_frame(a, start_frame)
        entry_bar = phrase.bar_at_frame(b, entry_frame_b)
        now_bar = phrase.bar_at_frame(a, live.position)
        for move_a, move_b in self.VOCAL_MOVES:
            new_start_bar = start_bar + move_a
            if new_start_bar <= now_bar + 1:
                continue
            new_start = phrase.frame_at_bar(a, new_start_bar)
            if total_a > 0 and new_start / total_a < guard:
                continue
            new_entry = phrase.frame_at_bar(b, entry_bar + move_b)
            if new_entry < 0 or not transition.entry_has_runway(b, new_entry / SAMPLE_RATE):
                continue
            if self._clash(live, incoming, new_start, new_entry, bars, env, style,
                           log=False) is None:
                parts = []
                if move_a:
                    parts.append(f"deck A starts {-move_a} bars earlier")
                if move_b:
                    parts.append(f"deck B enters {move_b} bars later")
                return (int(round(new_start)), int(round(new_entry)),
                        "vocal clash avoided: " + " and ".join(parts))
        return None

    def bars_until(self, execute_at: int) -> float:
        live = self.engine.deck(self.live_deck)
        return phrase.bars_until(live, self.engine.frames_played, execute_at)

    # --- autopilot -----------------------------------------------------------

    def autopilot_lead_seconds(self) -> float:
        """How much of the live track must remain before arming a transition."""
        bpm = self.engine.master_bpm
        if bpm <= 0:
            bpm = 128.0
        phrase_s = transition.transition_frames(bpm, SAMPLE_RATE) / SAMPLE_RATE
        extra_bars = self.hold_extra_bars
        if extra_bars:
            phrase_s *= 1.0 + extra_bars / transition.TRANSITION_BARS
        return phrase_s * AUTOPILOT_LEAD_PHRASES + AUTOPILOT_MARGIN_SECONDS

    @staticmethod
    def _seconds_to_mix_out(deck) -> float:
        """Real seconds until ``deck`` reaches where its blend ends: the
        outro's start, else mix-out (7a D13) -- what the autopilot's lead is
        counted back from."""
        analysis = deck.track.analysis
        mix_out_frame = phrase.frame_at_bar(analysis, phrase.blend_end_bar(analysis))
        return (mix_out_frame - deck.position) / SAMPLE_RATE / max(deck.rate, 1e-6)

    def _autopilot_loop(self) -> None:
        """Keep music playing: cue ahead, then arm the transition."""
        while not self._stop.wait(AUTOPILOT_TICK):
            try:
                with self.control_lock:
                    self._autopilot_tick()
            except Exception as exc:
                self.notify(f"[autopilot] error: {type(exc).__name__}: {exc}")
                log.exception("autopilot tick raised")
                try:
                    self._report_no_cue(
                        f"the autopilot tick raised {type(exc).__name__}: {exc}"
                    )
                except Exception:
                    pass  # reporting must never be what kills the loop

    def _release_first_track(self) -> None:
        """Drop the opening track once it is no longer the only copy.

        `_first_track` exists so the safety net can be armed from whatever
        opened the set, before anything else is decoded. Once deck A holds that
        audio -- or the fallback has copied it -- this reference is redundant,
        and keeping it pinned a whole decoded track (84.7 MB, measured) for the
        length of the session.
        """
        first = self._first_track
        if first is None:
            return
        if self.watchdog is not None or self.engine.deck_a.track is first:
            self._first_track = None

    def _release_stretches(self) -> None:
        """Free stretched copies the finished transition left unused.

        Only the tracks the decks hold and the one that is cued are kept.
        """
        keep = {
            deck.track.analysis.track_id
            for deck in (self.engine.deck_a, self.engine.deck_b)
            if deck.track is not None
        }
        if self._cued is not None:
            keep.add(self._cued.analysis.track_id)
        released = self.engine.release_stretches(keep)
        if released:
            self.session_log.write(
                "stretch_released",
                trigger="transition complete",
                action=f"freed {released} stretched copy(ies) no deck uses",
            )

    def _recover_from_silence(self) -> None:
        """Nothing is playing: hard-start the next track on the idle deck."""
        if not self.has_cued_track():
            self.cue_next(origin="recovery")
            return

        incoming = self._cued
        if incoming is None:
            return
        idle = self.cued_deck()
        self.engine.submit(
            LoadTrack(
                deck=idle,
                track=incoming,
                start_frame=int(incoming.analysis.mix_in * SAMPLE_RATE),
                rate=1.0,
                play=True,
                master=True,
                execute_at=IMMEDIATE,
                origin="recovery",
            )
        )
        self.engine.deck(idle).gain.jump(0.0)
        self.engine.deck(idle).set_gain(1.0)
        self.live_deck = idle
        self._cued = None
        self._transition_armed = False
        self.session_log.write(
            "recovered_from_silence",
            deck=idle,
            track=incoming.title,
            trigger="live deck ended with no transition in flight",
            action="started the cued track immediately at the master tempo",
        )
        self.notify(f"[autopilot] deck ran out - starting {incoming.title} now")

    #: Real seconds of audio left at which a deck about to run dry is covered:
    #: a tick to cue, a tick to arm, the next bar line and a one-bar blend.
    RUN_DRY_S: float = 10.0

    def _run_dry(self, live) -> bool:
        """The live deck's audio is about to stop with no blend to cover it.

        A truncated or damaged file ends long before its analysed mix-out, or a
        blend never armed. Waiting for ``ended`` cost a tick to cue and a tick
        to start: 518 ms of dead air, measured. Instead the cued track comes in
        on the next bar line through the play-now path -- a real transition, so
        the hand-over bookkeeping is the ordinary one. Returns True when it
        acted, so nothing else runs this tick.
        """
        if (self.frozen or self.engine.transition_active or live.loop_active or live.ended
                or live.transport is not TransportState.PLAYING or live.track is None):
            return False
        left_s = live.remaining_frames / SAMPLE_RATE / max(live.rate, 1e-6)
        if left_s > self.RUN_DRY_S:
            return False
        end_at = self.engine.frames_played + left_s * SAMPLE_RATE
        bar = 4.0 * SAMPLE_RATE * 60.0 / max(self.engine.master_bpm or 120.0, 1.0)
        if self._transition_armed:
            starts = [c.execute_at for c in self.scheduler.pending()
                      if isinstance(c, StartTransition)]
            if starts and min(starts) + bar < end_at:
                return False          # the armed blend starts in time
            cued = self._cued
            self.abort_armed_transition(trigger="live deck runs dry before the blend")
            self._cued = cued
        if not self.has_cued_track():
            self.cue_next(origin="recovery")   # lands on the deck next block
            return True
        at = self.arm_transition(origin="recovery", at_bars=1)
        if at is None:
            return False   # silence recovery covers the end
        self.session_log.write(
            "run_dry", track=self._cued.title if self._cued else None,
            trigger=f"live deck's audio ends in {left_s:.1f} s, before its mix-out",
            action=f"blend on the next bar line, {self.bars_until(at):.2f} bars out",
        )
        self.notify(f"[autopilot] {live.track.analysis.title} is running out - "
                    "bringing the next track in on the bar")
        return True

    def _complete_handover(self) -> bool:
        """Bring the bookkeeping up to date with a hand-over the engine made.

        Returns True if one was completed. Called from the autopilot tick and
        at the top of everything that reads ``live_deck`` to decide where the
        next track goes -- a cue or an arm between the engine finishing a blend
        and the next tick otherwise acts on the deck that just stopped, and
        loads over the one the room is hearing (Phase 2.3 fuzz, three routes).
        """
        live = self.engine.deck(self.live_deck)
        if live.track is None:
            return False
        # The transition finished: the incoming deck is now live. Also when no
        # blend was armed but the other deck is the one the room hears -- a
        # cancel that raced the blend's own ending, or a hand-over by hand.
        # The bookkeeping follows the audio, never the other way round.
        if not self.engine.transition_active and (
            self._transition_armed
            or self.engine.deck(self.cued_deck()).gain.target > 0.0
        ):
            other = self.cued_deck()
            incoming = self.engine.deck(other)
            if (
                incoming.transport is TransportState.PLAYING
                and live.transport is not TransportState.PLAYING
            ):
                self.live_deck = other
                self._transition_armed = False
                self.hold_extra_bars = 0
                self._cued = None
                incoming_deck = self.engine.deck(other)
                ratio = float(getattr(incoming_deck, "metric_ratio", 1.0))
                metric = abs(ratio - 1.0) > 1e-6
                # The beat clock follows the deck that is now the mix. Whatever
                # tempo the set arrived at through this hand-over -- a ride, a
                # half-time count, or simply the track's own speed -- is the
                # tempo the next one is planned from. Leaving the clock on the
                # track that just ended pins the whole night to what it opened
                # at and quietly undoes every journey: the next track is
                # stretched back and eventually cut for being too far away.
                # The engine hands the clock over in the callback as the
                # crossfade ends, so by now it has usually already moved: the
                # tempo the set was *at* is the one recorded when this
                # transition was armed, and that is what this compares against.
                before = self._clock_at_arm or self.engine.master_bpm
                if metric:
                    for name in ("a", "b"):
                        self.engine.deck(name).metric_ratio = 1.0
                for name in ("a", "b"):
                    self.supervisor.forget_baseline(name)
                after = self.engine.hand_master_to(other)
                if self._cue_decision is not None:
                    # The window over the cue closes here: the blend it was
                    # taken for has finished, so there is now an outcome.
                    self.session_log.outcome(
                        self._cue_decision,
                        self.engine.features.latest(),
                        trigger="transition finished",
                        action=f"handed over to deck {other}",
                    )
                    self._cue_decision = None
                # Everything this transition was holding goes now. Each of
                # these pins a whole decoded track -- 70-120 MB -- and none of
                # them was ever cleared, only overwritten by the next
                # transition. Measured over a 40-minute set: 31 LoadedTracks
                # alive holding 2.4 GB while two tracks had been played, which
                # is what drove the machine into paging and put 40 blocks over
                # the callback budget in the 4-hour soak.
                #
                # `_armed_preview` is identity-compared under `_preview_lock`
                # (see _replace_armed), and None correctly reads there as "a
                # new transition was armed meanwhile", so dropping it is safe
                # as well as necessary.
                with self._preview_lock:
                    self._armed_preview = None
                self._stem_origin.clear()
                self.stem_moves = []
                self._pending_stem_moves = []
                # The ride that belonged to the outgoing deck goes first: it
                # cancels by the shared ride token, and dropping it after the
                # glide below was scheduled cancelled the glide too -- every
                # glide was logged and none ever played (found in Phase 6b).
                self._drop_unlanded_ride()
                # The hand-over alone cannot move the clock -- it adopts the
                # tempo this deck was already matched to. The glide is what
                # actually takes the set to the incoming track's own BPM.
                self._schedule_master_glide(other)
                if self.room is not None:
                    self.room.handover()
                    self._room_deferred = False
                if metric or abs(after - before) > 0.05:
                    self.session_log.write(
                        "metric_handover" if metric else "tempo_handover",
                        deck=other,
                        track=(
                            incoming_deck.track.analysis.title
                            if incoming_deck.track is not None else None
                        ),
                        from_bpm=round(before, 2),
                        to_bpm=round(after, 2),
                        trigger=(
                            f"x{ratio:g} counted mix finished" if metric
                            else "mix finished at a new tempo"
                        ),
                        action=f"beat clock now {after:.1f} BPM",
                    )
                self._release_stretches()
                new = self.engine.deck(self.live_deck).track
                if new is not None:
                    self.notify(f"[autopilot] now playing {new.analysis.title}")
                    self.session_log.write(
                        "transition_complete",
                        deck=self.live_deck,
                        track=new.analysis.title,
                        trigger="transition finished",
                        action="deck is now live",
                    )
                return True
        return False

    def _autopilot_tick(self) -> None:
        if self.engine.stop_requested:
            return

        # Before anything looks at the tempo: the clock follows a ride in
        # flight, so what the cue and the arm measure is where the mix is.
        self._follow_ride()
        self._advance_tempo_curve()
        self._expire_phase()
        try:
            self._room_tick()
        except Exception as exc:  # noqa: BLE001 - the loop is never worth the set
            log.warning("closed loop tick raised: %s", exc)

        # Arm the safety net as soon as there is decoded audio to fall back to.
        # On an idle start nothing is decoded at launch, so a deck reaching
        # PLAYING is the first moment a fallback can exist at all.
        if self.autoarm_fallback and self.watchdog is None and self.fallback_enabled:
            for name in ("a", "b"):
                deck = self.engine.deck(name)
                if deck.transport is TransportState.PLAYING and deck.track:
                    if self.arm_fallback(deck.track):
                        self.notify(f"[fallback] armed: {deck.track.title}")
                    break

        # The fallback player owns the output. The engine runs on under it,
        # unheard, so a cue still lands; the room hears it once released.
        watchdog = self.watchdog
        if watchdog is not None and watchdog.tripped:
            self._report_no_cue(
                f"the fallback player has the output ({watchdog.reason}); the "
                "mix runs on unheard until it is released"
            )

        self._release_first_track()

        live = self.engine.deck(self.live_deck)

        # Follow the deck the room actually hears. On an idle start the operator
        # picks which deck opens the set; later they may hand the mix over by
        # hand, pausing the live deck and starting the other one. Either way the
        # autopilot has to count down on the deck that is PLAYING. Watching the
        # paused one left it waiting on a deck that never reaches mix-out while
        # the playing deck ran out uncued -- the 2026-09-16 "never cues the next
        # song" regression.
        # Nothing is started here, so a pause is still never read as a hand-off
        # cue. Not while a transition is armed or running: both decks are
        # PLAYING then, and the hand-off below is what moves `live_deck`.
        if (
            (live.transport is not TransportState.PLAYING or live.ended)
            and not self._transition_armed
            and not self.engine.transition_active
        ):
            other_name = self.cued_deck()
            other = self.engine.deck(other_name)
            if other.transport is TransportState.PLAYING and not other.ended:
                handed_over = live.track is not None
                self.live_deck = other_name
                live = other
                # Whatever was cued was cued onto the deck that is now live.
                self._cued = None
                if handed_over:
                    self.notify(
                        f"[autopilot] following deck {other_name.upper()}: "
                        f"{live.track.analysis.title} is the one playing"
                    )

        if live.track is None:
            return

        if self._complete_handover():
            return

        if self._run_dry(live):
            return

        if self.engine.transition_active or self._transition_armed:
            # Armed, yet nothing queued and nothing running: the hand-off this
            # tick waits for will never come, and silence recovery below is
            # never reached. Reported, not repaired -- see STUCK_ARM_S.
            if (
                self._transition_armed
                and not self.engine.transition_active
                and not any(
                    isinstance(c, StartTransition) for c in self.scheduler.pending()
                )
            ):
                now = time.monotonic()
                if self._stuck_arm_since is None:
                    self._stuck_arm_since = now
                elif now - self._stuck_arm_since >= STUCK_ARM_S:
                    self._report_no_cue(
                        "a transition is armed but nothing is queued or running; "
                        "the autopilot is waiting on a hand-off that will not come"
                    )
            else:
                self._stuck_arm_since = None
            return
        self._stuck_arm_since = None

        # "Play now" was cued last tick; its LoadTrack has landed, so arm it on
        # the next 4-bar line with a glue swell on the way out. The operator's
        # own request, so it runs even while automation is held.
        if self._play_now is not None and self.has_cued_track():
            landed = self.engine.deck(self.cued_deck()).track
            if landed is not None and landed.analysis.track_id == self._play_now:
                self._arm_play_now(live)
            return

        # Held automation gates the scheduler itself, not just the banner in
        # the UI. It comes first so that nothing below it -- cueing, arming, or
        # silence recovery -- can route around it. Recovery used to run even
        # when frozen, on the reasoning that freezing meant "stop choosing" and
        # not "let the room go quiet"; holding now means the automation makes
        # no move at all, and `cut` and `stop` remain the deliberate ways to
        # silence a room.
        if self.frozen:
            if not self.has_cued_track() and (
                live.ended
                or (
                    live.transport is TransportState.PLAYING
                    and self._seconds_to_mix_out(live) <= self.autopilot_lead_seconds()
                )
            ):
                self._report_no_cue(
                    "automation is held, and the live deck is inside its cue "
                    "window; nothing will be cued until `resume`"
                )
            return

        # Paused and ended are different events and get different handlers.
        # Collapsing them into "the deck is not advancing" is what let a pause
        # be read as a hand-off cue and start the other deck.
        transport = live.transport
        if transport is TransportState.PAUSED:
            return

        # The live deck ran out with no transition in flight -- the mix is
        # silent. Waiting for the next 32-bar boundary of a stopped deck would
        # extend that silence indefinitely, so start the next track now.
        if live.ended:
            self._recover_from_silence()
            return

        # Cued-and-waiting, or anything else that is not advancing: not a
        # transition candidate.
        if transport is not TransportState.PLAYING:
            return

        # djai-perform 5.4: tease, breathe or release.
        if config.NARRATIVE_ENABLED and not self.frozen and not self.manual_held:
            self._tension_tick(live)
            if self._early_cut:
                if not self.has_cued_track():
                    self.cue_next()
                    return
                b = self._cued.analysis if self._cued is not None else None
                if b is None or self._landing_confidence(b) < narrative.landing_floor(self.aggression()):
                    self.session_log.write("tension", trigger="early_cut",
                                           action="early cut dropped: deck B has no sure drop")
                    self._early_cut = None
                else:
                    bar_now = phrase.bar_at_frame(live.track.analysis, live.position)
                    at = self._early_cut_bar
                    if at is not None and bar_now < at - 8.0:
                        return  # the release is the drop's end: nothing arms before it
                    reason, self._early_cut = self._early_cut, None
                    if self.arm_transition(origin="narrative", at_bars=8) is not None:
                        self.session_log.write("early_cut", trigger="narrative", action=reason)
                    return

        # Count down to mix-out, not to the end of the file. Placement is
        # anchored to mix-out, so waking on the file's end would arm late on any
        # track with a long outro and force plan_transition to shorten or cut a
        # blend that had plenty of room.
        if self._seconds_to_mix_out(live) > self.autopilot_lead_seconds():
            return

        if not self.has_cued_track():
            # Cue, then stop. The LoadTrack is applied by the audio thread, so
            # the track is not on the deck yet and arming now would always
            # fail; the next tick sees it and arms.
            self.cue_next()
            return

        # A design is still being written and there is room to wait for it.
        # Nothing blocks: the next tick asks again.
        if self.design_pending():
            return

        if self._arm_held(live):
            return

        execute_at = self.arm_transition()
        if execute_at is not None:
            bars = self.bars_until(execute_at)
            title = self._cued.title if self._cued else "?"
            armed = self._armed_preview
            move = technique_name(armed["params"]).replace("_", " ") if armed else "blend"
            self.notify(f"[autopilot] {move} into {title} in {bars:.0f} bars")

    # --- state blobs ---------------------------------------------------------

    def model_state(self) -> dict[str, Any]:
        """The minimal state the local model needs to pick an action.

        Deliberately five fields. llama3.1:8b degrades when given a large
        object to read past -- deck gains, EQ positions, queued command
        descriptions and the played-track titles were all noise it could not
        use, since it may not name tracks and cannot set gains. What is left is
        only what distinguishes one action from another.
        """
        live = self.engine.deck_state(self.live_deck)
        return {
            "bpm": round(self.engine.master_bpm, 1),
            "key": live.camelot,
            "bars_in": round(live.position_bars, 1),
            "transition": self.engine.transition_active,
            "played": len(self.played),
        }

    def state_blob(self) -> dict[str, Any]:
        """Full state, for the human-facing `state` command. Not sent to the model."""
        decks = {}
        for name in ("a", "b"):
            st = self.engine.deck_state(name)
            decks[name] = {
                "title": st.title,
                "playing": st.playing,
                "live": name == self.live_deck,
                "bpm_playing": st.bpm,
                "bpm_native": st.native_bpm,
                "key": st.key,
                "camelot": st.camelot,
                "position_bars": st.position_bars,
                "remaining_seconds": st.remaining_seconds,
                "gain": st.gain,
                "eq_low_mid_high": list(st.eq),
            }
        pending = self.scheduler.pending()
        return {
            "decks": decks,
            "master_bpm": round(self.engine.master_bpm, 2),
            "transition_active": self.engine.transition_active,
            "transition_progress_bars": round(
                self.engine.transition_progress_bars, 1
            ),
            "queued_commands": [
                {
                    "command": c.describe(),
                    "bars_until": round(self.bars_until(c.execute_at), 1),
                }
                for c in pending[:8]
            ],
            "played_this_session": [
                t.title for t in self.crate if t.track_id in self.played
            ],
            "crate_size": len(self.crate),
            # Gain staging at a glance: what the DJM's master meter and CLIP
            # light say (docs/controller_gap_analysis.md, mixer).
            "levels": {
                "master_level_db": round(20.0 * math.log10(max(self.master_level, 1e-6)), 1),
                "peak_in_dbfs": round(20.0 * math.log10(max(self.engine.master_peak_in, 1e-6)), 1),
                "limiter_gain_db": round(20.0 * math.log10(max(self.engine.limiter_gain, 1e-6)), 1),
            },
            "harmonic": self.harmonic,
            "key_shift_request": self.key_shift_request,
            "crowd": self.crowd_state(),
            "gig": (self.gig.describe(self.played, len(self.crate))
                    if self.gig is not None else None),
            "set_phase": self.set_phase,
            "phase_minutes_left": (
                round(max(0.0, self._phase_until[0] - time.monotonic()) / 60.0, 1)
                if self._phase_until else None
            ),
            "underruns": self.engine.underruns,
            "supervisor_interventions": self.supervisor.interventions,
            "frozen": self.frozen,
            "forced_next": self._forced_next.title if self._forced_next else None,
            "cue_deck": self.engine.cue_deck,
            "cue_mode": self.engine.cue_mode,
            "recording": (
                {
                    "path": str(self.recorder.path),
                    "seconds": round(self.recorder.seconds_written, 1),
                    "dropped_frames": self.recorder.dropped_frames,
                    "error": self.recorder.error,
                }
                if self.recorder is not None
                else None
            ),
            "fallback": (
                {
                    "armed": self.watchdog is not None,
                    "active": bool(self.watchdog and self.watchdog.tripped),
                    "reason": self.watchdog.reason if self.watchdog else None,
                    "track": self.watchdog.player.title if self.watchdog else None,
                }
            ),
        }

    def format_state(self) -> str:
        blob = self.state_blob()
        lines = [f"master {blob['master_bpm']:.1f} BPM"]
        for name, d in blob["decks"].items():
            if d["title"] is None:
                lines.append(f"  deck {name}: empty")
                continue
            flag = "LIVE" if d["live"] else "cued" if not d["playing"] else "playing"
            lines.append(
                f"  deck {name} [{flag}]: {d['title']} | "
                f"{d['bpm_playing']} BPM ({d['bpm_native']} native) | "
                f"{d['camelot']} | bar {d['position_bars']:.0f} | "
                f"gain {d['gain']:.2f} | eq {d['eq_low_mid_high']} | "
                f"{d['remaining_seconds']:.0f}s left"
            )
        if blob["transition_active"]:
            lines.append(
                f"  transition running, bar {blob['transition_progress_bars']:.0f}"
                f" of {transition.TRANSITION_BARS:.0f}"
            )
        for q in blob["queued_commands"]:
            lines.append(f"  queued: {q['command']} in {q['bars_until']:.0f} bars")

        flags = []
        if blob["frozen"]:
            flags.append("AUTOMATION FROZEN")
        if blob["forced_next"]:
            flags.append(f"forced next: {blob['forced_next']}")
        if blob["cue_deck"]:
            flags.append(f"cue: deck {blob['cue_deck']} ({blob['cue_mode']})")
        fb = blob["fallback"]
        if fb["active"]:
            flags.append(f"FALLBACK ACTIVE ({fb['reason']})")
        if flags:
            lines.append("  " + " | ".join(flags))

        rec = blob["recording"]
        if rec is not None:
            note = f"  recording {rec['seconds']:.0f}s -> {rec['path']}"
            if rec["dropped_frames"]:
                note += f" [{rec['dropped_frames']} frames dropped]"
            if rec["error"]:
                note += f" [STOPPED: {rec['error']}]"
            lines.append(note)

        lv = blob["levels"]
        hot = " (limiter working: turn down)" if lv["limiter_gain_db"] < -1.0 else ""
        phase = blob["set_phase"]
        if blob["phase_minutes_left"] is not None:
            phase = f"{phase} ({blob['phase_minutes_left']:.0f} min left)"
        lines.append(
            f"  master {lv['master_level_db']:+.0f} dB | peak {lv['peak_in_dbfs']:+.1f} dBFS | "
            f"limiter {lv['limiter_gain_db']:+.1f} dB{hot} | phase {phase} | "
            f"key {blob['harmonic']}"
        )
        lines.append(
            f"  underruns {blob['underruns']} | "
            f"supervisor interventions {blob['supervisor_interventions']}"
        )
        crowd = blob["crowd"]
        if crowd["reading"] or blob["gig"]:
            floor = (f"floor {crowd['reading']} ({crowd['minutes_left']:.0f} min left)"
                     if crowd["reading"] else "floor not read")
            lines.append(f"  {floor} | {blob['gig'] or 'no gig'}")
        return "\n".join(lines)


# --- panic path --------------------------------------------------------------


def handle_panic(session: Session, word: str) -> bool:
    """Dispatch a panic command immediately. Returns True if the REPL should exit.

    Deliberately the first thing the REPL checks and the shortest path in the
    program: text -> command -> engine queue, no LLM, no scheduler, no
    validation. The next audio callback picks it up.
    """
    word = word.strip().lower()
    if word == "cut":
        session.engine.submit(Cut(deck="master", execute_at=IMMEDIATE, origin="panic"))
        session.session_log.write(
            "panic", trigger="cut", action="master gain to 0 immediately"
        )
        print("cut.")
        return False
    if word in ("killbass", "kill bass"):
        session.engine.submit(
            KillBass(deck="master", killed=True, execute_at=IMMEDIATE, origin="panic")
        )
        session.session_log.write(
            "panic", trigger="killbass", action="low band to 0 on both decks"
        )
        print("bass killed.")
        return False
    if word in ("stop", "quit", "exit"):
        session.engine.submit(Stop(execute_at=IMMEDIATE, origin="panic"))
        session.session_log.write("panic", trigger="stop", action="both decks stopped")
        # Audio first, bookkeeping second: the command is already on the engine
        # queue by the time anything below runs.
        session.after_stop()
        print("stopping.")
        return True
    return False


# --- REPL --------------------------------------------------------------------


def cue_intent(session: Session, intent: Intent) -> str:
    """A chat song request: the model's search text, looked up in code."""
    query = intent.params.get("query")
    if not isinstance(query, str) or not query.strip():
        return "I did not catch a song name. Say `cue <song>`."
    mode = intent.params.get("mode")
    after = intent.params.get("after")
    after = after if isinstance(after, int) and not isinstance(after, bool) else 0
    return session.cue_song(query, mode if isinstance(mode, str) else "next",
                            max(0, min(after, 50)))


def _number(value: Any) -> float | None:
    """A model-supplied number, or None for anything else (bools included)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def apply_intent(session: Session, intent: Intent) -> None:
    """Turn a parsed intent into scheduled commands, printing what happens.

    Under the session's control lock: the autopilot decides on its own
    thread, and an intent must not cue over it (or it over the intent)."""
    with session.control_lock:
        _apply_intent(session, intent)


def _apply_intent(session: Session, intent: Intent) -> None:
    action = intent.action

    if action == "describe_state":
        print(session.format_state())
        return

    if action == "skip_queued":
        dropped = session.scheduler.cancel_all()
        session._transition_armed = False
        session.session_log.write(
            "commands_skipped",
            trigger="user skip_queued",
            action=f"dropped {len(dropped)} queued command(s)",
        )
        print(f"Dropped {len(dropped)} queued command(s).")
        return

    if action == "hold_blend":
        session.hold_extra_bars = intent.hold_bars
        print(f"Holding the blend {intent.hold_bars} bars longer.")
        return

    if action == "set_transition_style":
        print(session.set_transition_style(str(intent.params.get("style", ""))))
        return

    if action == "set_phase":
        minutes = _number(intent.params.get("minutes"))
        print(session.set_set_phase(str(intent.params.get("phase", "")),
                                    minutes if minutes and minutes > 0 else None))
        return

    if action == "set_harmonic":
        print(session.set_harmonic(str(intent.params.get("key", ""))))
        return

    if action == "set_volume":
        db, change = _number(intent.params.get("db")), _number(intent.params.get("change_db"))
        if change is not None:
            # A model's "a bit quieter" is a few dB, not fifty.
            print(session.set_master_level(step_db=max(-12.0, min(12.0, change))))
        elif db is not None:
            print(session.set_master_level(db=db))
        else:
            print("Say `volume -3`, `volume up` or `volume down`.")
        return

    if action == "set_tempo":
        bpm = _number(intent.params.get("bpm"))
        if bpm is None:
            print("Say a tempo, e.g. `tempo 128`.")
        else:
            print(_handle_tempo(session, "off" if bpm <= 0 else f"{bpm:g}"))
        return

    if action == "set_persona":
        print(session.set_persona(str(intent.params.get("persona", "")).lower()))
        return

    if action == "feedback":
        verdict = str(intent.params.get("verdict", ""))
        try:
            print(session.record_feedback(verdict))
        except ValueError as exc:
            print(f"Not noted: {exc}")
        return

    if action == "cue_track":
        print(cue_intent(session, intent))
        return

    if action in energy_mod.ENERGY_TOOLS:
        applied, reply = session.energy_tool(action, intent.params)
        print(reply)
        if applied and session.has_cued_track():
            # Re-cue: the queued choice was made under the old target.
            session.scheduler.cancel_matching(lambda c: isinstance(c, LoadTrack))
            session.cue_next(origin="user")
        return

    if action in ("next_track", "set_energy"):
        direction = intent.energy_direction
        # Remembered so the transition designer knows which way the operator
        # wants the set to go, not just which track to play next.
        session.energy_direction = direction
        session.nudge_aggression(direction)
        # The room hears it now, not a track from now.
        now = session.energy_correction(direction)
        if now:
            print(now)
        if action == "set_energy" and session.has_cued_track():
            # Re-cue: the queued choice was made under the old direction.
            session.scheduler.cancel_matching(lambda c: isinstance(c, LoadTrack))
        if not session.cue_next(direction, origin="user"):
            print("Could not find a compatible track for that.")
            return
        cued = session._cued
        if cued is not None:
            print(f"Cued: {cued.title} ({cued.analysis.bpm:.1f} BPM)")
        if action == "next_track" and not session._transition_armed:
            execute_at = session.arm_transition(origin="user", at_next_phrase=True)
            if execute_at is not None:
                bars = session.bars_until(execute_at)
                print(f"Bass swap fires in {bars:.0f} bars.")
        return

    # "none" and anything unhandled: nothing is scheduled.


#: Manual override words. Like the panic words, these are matched before the
#: model ever sees the line: they are the controls an operator reaches for when
#: the automation is doing the wrong thing, so routing them through the thing
#: that is doing the wrong thing would be a poor design.
OVERRIDE_WORDS = {
    "freeze", "hold", "resume", "unfreeze", "go", "now", "force", "cue", "transitions",
    "suggest", "queue", "bridge", "plan", "persona",
    # Back out of the blend in flight (Phase 2.1).
    "cancel",
    # The action language (Phase 2.3): `act <request>` or `act {json plan}`.
    "act",
    # `hotcue` is a stored marker in a track; `cue` above is the headphone
    # output. Two different things, two different words, deliberately.
    "hotcue", "style",
    # Where to take the tempo: `tempo 128`, or `tempo off` to stop steering it.
    "tempo",
    # Phase 4: `feedback <label>` and the stable model (`model learn|rollback`).
    "feedback", "model",
    # Key rules (`harmonic strict|boost|free|auto`) and the master level
    # (`volume -3`, `volume up|down`, `volume 0` for full).
    "harmonic", "volume",
    # The operator's key shift for the next incoming track (`key +1`).
    "key",
}


def _tempo_bpm(word: str) -> float | None:
    try:
        bpm = float(word)
    except (TypeError, ValueError):
        return None
    return bpm


def _handle_tempo(session: Session, rest: str) -> str:
    """How the set's tempo moves (Phase 7c tempo modes).

    ``tempo ride`` (or ``off``): the clock glides to each track's own tempo.
    ``tempo hold``: the clock stays where it is and every track is matched to
    it; one too far to match plays at its own tempo and becomes the held one.
    ``tempo home 126`` (or ``tempo 126``): the journey steers toward 126 a
    track at a time. ``tempo curve 124 128 60`` (or ``tempo curve 128 60``,
    from where the set is): the target moves there over 60 minutes.

    The journey rides toward a target across tracks rather than jumping: a set
    at 100 reaches 128 over several mixes, each one blendable, which is the
    whole point of the planner.
    """
    text = (rest or "").strip().lower()
    words = text.split()
    now = session.engine.master_bpm

    def ride() -> None:
        session.tempo_target = None
        session.tempo_curve = None
        if session.master_tempo_locked:
            session.set_master_tempo_lock(False)

    if not text or text in ("?", "what"):
        mode = session.tempo_mode
        if mode == "hold":
            return f"Holding the set at {now:.0f} BPM."
        if mode == "curve":
            a, b, _start, frames = session.tempo_curve
            return (f"Tempo curve {a:.0f} -> {b:.0f} BPM over {frames / SAMPLE_RATE / 60:.0f} min; "
                    f"heading for {session.tempo_target:.0f} now.")
        if session.tempo_target:
            return f"Heading for {session.tempo_target:.0f} BPM."
        return "No tempo target; riding each track's own tempo. Say `tempo 128` to set one."
    if text in ("off", "none", "stop", "clear"):
        ride()
        session.session_log.write("tempo_target", trigger="operator", action="no tempo target")
        return "Tempo target cleared."
    if words[0] == "ride":
        ride()
        session.session_log.write("tempo_mode", trigger="operator", action="ride")
        return "Riding: the clock glides to each track's own tempo."
    if words[0] == "hold":
        session.tempo_target = None
        session.tempo_curve = None
        session.session_log.write("tempo_mode", trigger="operator", action=f"hold at {now:.1f} BPM")
        session.set_master_tempo_lock(True)
        where = f"at {now:.0f} BPM" if now > 0 else "at the first track's tempo"
        return (f"Holding the set {where}: every track matched to it; one more than "
                f"{config.MAX_STRETCH_RATIO:.0%} away becomes the new held tempo.")
    if words[0] == "curve":
        nums = [_tempo_bpm(w) for w in words[1:]]
        if len(nums) not in (2, 3) or any(n is None for n in nums):
            return "Say `tempo curve 124 128 60` or `tempo curve 128 60` (BPM, BPM, minutes)."
        start, end, minutes = (nums if len(nums) == 3 else [now] + nums)
        bad = next((b for b in (start, end) if not 60.0 <= b <= 200.0), None)
        if bad is not None:
            return f"{bad:.0f} BPM is outside 60-200."
        if not 1.0 <= minutes <= 600.0:
            return "A tempo curve runs 1-600 minutes."
        if session.master_tempo_locked:
            session.set_master_tempo_lock(False)
        session.tempo_curve = (float(start), float(end), int(session.engine.frames_played),
                               int(minutes * 60 * SAMPLE_RATE))
        session.tempo_target = round(float(start), 1)
        session.session_log.write("tempo_curve", trigger="operator",
                                  action=f"{start:.1f} -> {end:.1f} BPM over {minutes:g} min")
        return f"Tempo curve: {start:.0f} -> {end:.0f} BPM over {minutes:g} minutes, a track at a time."
    if words[0] == "home":
        words = words[1:]
        if not words:
            return "Say `tempo home 126`."
    target = _tempo_bpm(words[0])
    if target is None:
        return f"Say `tempo 128`, not `tempo {text}`."
    if not 60.0 <= target <= 200.0:
        return f"{target:.0f} BPM is outside 60-200."
    session.tempo_curve = None
    if session.master_tempo_locked:
        session.set_master_tempo_lock(False)
    session.tempo_target = target
    session.session_log.write(
        "tempo_target",
        trigger=f"operator: {target:.1f} BPM",
        action=f"riding from {now:.1f} BPM toward {target:.1f} across the set",
    )
    return f"Heading for {target:.0f} BPM, a track at a time (now {now:.0f})."


def handle_override(session: Session, text: str) -> str | None:
    """Run a manual-override command under the session's control lock; see
    :func:`_handle_override`. PANIC words never come through here."""
    with session.control_lock:
        return _handle_override(session, text)


def _handle_override(session: Session, text: str) -> str | None:
    """Run a manual-override command. Returns the reply, or None if not one.

    Shared by the REPL and the web UI so both surfaces behave identically and
    neither depends on the LLM being alive.
    """
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return None
    word = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    # "That worked", "too early", "more like this": the operator's word on
    # what just happened, matched on the whole line before the model sees it.
    from djai import feedback as feedback_mod

    label = feedback_mod.parse_phrase(text)
    if label is not None:
        return session.record_feedback(label)
    if word == "feedback":
        label = rest.lower().replace(" ", "_").replace("'", "")
        if label not in feedback_mod.VERDICTS:
            return "Say `feedback` with one of: " + ", ".join(feedback_mod.VERDICTS) + "."
        return session.record_feedback(label)
    if word == "model":
        return session.model_text(rest.lower())

    if word in ("freeze", "hold") and not rest:
        return session.freeze(True)
    if word in ("resume", "unfreeze") and not rest:
        return session.freeze(False)
    if word == "cancel" and not rest:
        return session.cancel_transition()
    if word == "act":
        if not rest:
            return "Say `act <request>` or `act {json plan}`."
        return actions_mod.act(session, rest, session.intent_engine).summary()
    if word in ("explain", "why") and not rest:
        return session.explain()
    if word == "mode":
        return session.set_mode(rest.lower())
    if word in ("mc", "mic"):
        if rest.lower() not in ("", "on", "off"):
            return "Say `mc on` or `mc off`."
        return session.set_mc(rest.lower() == "on" if rest else not session.mc)
    if word in ("go", "now") and not rest:
        return session.force_transition()
    if word == "force":
        if not rest:
            return "Say `force <track>` - a title, an id, or part of one."
        return session.force_next(rest)
    if word == "cue":
        target = rest.lower()
        if target in ("off", "none", ""):
            return session.set_cue(None)
        if target in ("a", "b"):
            return session.set_cue(target)
        query, mode, after = _parse_cue_request(rest)
        return session.cue_song(query, mode, after)
    if word == "floor":
        reading = crowd_mod.parse(rest)
        if reading is None:
            return session.set_crowd("?")
        return session.set_crowd(reading)
    if word == "tag":
        query, words = _split_tag_request(rest)
        if not query:
            return ("Say `tag <song> hit|anthem|explicit|clean era=<era> block=<genre> "
                    "rating=<0-5>` (`-hit` clears one, `clear` clears all).")
        return session.tag_song(query, words)
    if word == "tags":
        return session.tag_song(rest, []) if rest else session.tags_text()
    if word == "gig":
        return _handle_gig(session, rest)
    if word == "suggest":
        n = int(rest) if rest.isdigit() else 5
        rows = session.suggest(n)
        if not rows:
            return "Nothing to suggest: every eligible track has played."
        return "\n".join(r.line() for r in rows)
    if word == "queue":
        return _handle_queue(session, rest)
    if word == "bridge":
        return session.resolve_bridge(rest.lower())
    if word == "plan":
        if rest:
            try:
                session.set_minutes = max(10.0, min(480.0, float(rest)))
            except ValueError:
                return "Say `plan` or `plan <minutes>`."
        plan = session.replan("planned" if session.set_plan is None else "operator asked")
        return plan.summary() if plan else "No plan."
    if word == "persona":
        if not rest:
            return f"Persona: {session.persona}. Choose from {', '.join(planner.PERSONAS)}."
        return session.set_persona(rest.lower())
    if word == "hotcue":
        return _handle_hotcue(session, rest)
    if word == "tempo":
        return _handle_tempo(session, rest)
    if word == "style":
        return _handle_style(session, rest)
    if word == "transitions":
        mode = rest.lower()
        if mode not in transition.MODES + ("auto",):
            return (f"Transitions are {session.transition_mode}. "
                    "Say `transitions invisible`, `showy` or `auto`.")
        session.transition_mode = mode
        return f"Transitions: {mode}."
    if word == "grid":
        return _handle_grid(session, rest)
    if word in ("loop", "roll", "jump", "pitch", "sync", "quantize"):
        reply = _handle_performance(session, word, rest)
        if reply is not None:
            return reply
    if word == "phase":
        if not rest:
            return (
                f"Set phase is {session.set_phase}. "
                "Say `phase <warmup|build|peak|cooldown|auto> [for <minutes>]`."
            )
        m = re.fullmatch(r"(\w+)(?:\s+for)?\s+(\d+(?:\.\d+)?)\s*(?:m|min|mins|minutes?)?",
                         rest.strip().lower())
        if m:
            return session.set_set_phase(m.group(1), float(m.group(2)))
        return session.set_set_phase(rest)
    # `harmonic`, `key` and `volume` claim the line only when it parses as
    # the command. "key boost please" or "volume down a bit" is a sentence,
    # and goes on to the chat layer, which knows those too.
    arg = rest.strip().lower()
    if word == "harmonic" and (not arg or arg in selector_mod.HARMONIC_MODES):
        return session.set_harmonic(arg)
    if word == "key" and re.fullmatch(r"([+-]?\d+(st)?|reset|auto|off|\?)?", arg):
        return session.set_key_shift(arg)
    if word == "volume":
        if arg in ("up", "+"):
            return session.set_master_level(step_db=session.MASTER_STEP_DB)
        if arg in ("down", "-"):
            return session.set_master_level(step_db=-session.MASTER_STEP_DB)
        if arg in ("full", "max"):
            return session.set_master_level(db=0.0)
        if not arg:
            now = 20.0 * math.log10(max(session.master_level, 1e-6))
            return (f"Master is at {now:+.0f} dB. Say `volume -3`, `volume up`, "
                    "`volume down` or `volume 0` (full).")
        try:
            return session.set_master_level(db=float(arg.removesuffix("db").strip()))
        except ValueError:
            pass
    if word == "keylock":
        return _handle_keylock(session, rest)
    if word == "filter":
        return _handle_filter(session, rest)
    return None


_CUE_MODE_RE = re.compile(
    r"\s+(?:(?P<now>now|play now)|(?P<next>next|play next)|"
    r"after\s+(?P<n>\d+)(?:\s+tracks?)?)\s*$", re.IGNORECASE)


def _split_tag_request(text: str) -> tuple[str, list[str]]:
    """``<song> <tags...>`` -> (song, tag words). A colon separates them when
    a title ends in a tag word ("tag hit the road: anthem"); otherwise the
    trailing words that read as tags are the tags."""
    if ":" in text:
        query, _, tags = text.partition(":")
        return query.strip(), tags.split()
    words = text.split()
    split = len(words)
    while split > 1:
        try:
            gig_mod.parse_changes([words[split - 1]])
        except ValueError:
            break
        split -= 1
    return " ".join(words[:split]).strip(), words[split:]


def _handle_gig(session: Session, rest: str) -> str:
    """``gig`` / ``gig load <file>`` / ``gig off`` / ``gig must|never|allow <song>``."""
    verb, _, arg = rest.strip().partition(" ")
    verb, arg = verb.lower(), arg.strip()
    if not verb:
        if session.gig is None:
            return ("No gig loaded: the whole crate, no lists. Say `gig load <file>`, "
                    "or `gig must <song>` / `gig never <song>`.")
        return session.gig.describe(session.played, len(session.crate)) + "."
    if verb == "load" and arg:
        return session.load_gig(arg.strip('"'))
    if verb in ("off", "clear", "none"):
        return session.load_gig(None)
    if verb in ("must", "never", "allow") and arg:
        return session.gig_edit(verb, arg)
    return "Say `gig`, `gig load <file>`, `gig off`, or `gig must|never|allow <song>`."


def _parse_cue_request(text: str) -> tuple[str, str, int]:
    """``<query> [next|now|after N]`` -> (query, mode, after)."""
    m = _CUE_MODE_RE.search(" " + text)
    if not m:
        return text.strip(), "next", 0
    query = (" " + text)[: m.start()].strip()
    if m.group("now"):
        return query, "now", 0
    if m.group("n"):
        return query, "after", int(m.group("n"))
    return query, "next", 0


def _handle_queue(session: Session, rest: str) -> str:
    parts = rest.split()
    if not parts:
        return session.queue_text()
    try:
        if parts[0] == "remove" and len(parts) == 2:
            return session.queue_remove(int(parts[1]))
        if parts[0] == "move" and len(parts) == 3:
            return session.queue_move(int(parts[1]), int(parts[2]))
    except ValueError:
        pass
    return "Say `queue`, `queue remove <n>` or `queue move <from> <to>`."


def _bars_text(bars: float) -> str:
    fractions = {0.125: "1/8 bar", 0.25: "1/4 bar", 0.5: "1/2 bar", 1.0: "1 bar"}
    return fractions.get(bars, f"{bars:g} bars")


def _parse_bars(word: str) -> float | None:
    """``1/8``, ``0.5``, ``2`` -> bars."""
    try:
        if "/" in word:
            num, den = word.split("/", 1)
            return float(num) / float(den)
        return float(word)
    except (ValueError, ZeroDivisionError):
        return None


def _handle_performance(session: Session, word: str, rest: str) -> str | None:
    """Loops, rolls, jumps, pitch, sync and quantize from the REPL.

    `loop [a|b] in|out|exit|halve|double|<beats>`, `roll [a|b] <1/8..4>|off`,
    `jump [a|b] <+-1|4|8|16>`, `pitch [a|b] <+-pct>|reset`, `sync [a|b]`,
    `quantize on|off`. Anything that does not parse returns None, so a
    sentence such as "loop roll it out" still reaches the model.
    """
    words = rest.lower().split()
    if word == "quantize":
        if len(words) == 1 and words[0] in ("on", "off"):
            return session.set_quantize(words[0] == "on")
        if not words:
            return f"Quantize is {'on' if session.quantize else 'off'}. Say `quantize on` or `quantize off`."
        return None
    deck = session.live_deck
    if words and words[0] in ("a", "b"):
        deck = words.pop(0)
    if word == "sync":
        return session.sync(deck) if not words else None
    if len(words) != 1:
        return None
    arg = words[0]
    if word == "loop":
        if arg == "in":
            return session.loop_in(deck)
        if arg == "out":
            return session.loop_out(deck)
        if arg in ("exit", "off"):
            return session.loop_exit(deck)
        if arg == "halve":
            return session.loop_resize(deck, 0.5)
        if arg == "double":
            return session.loop_resize(deck, 2.0)
        beats = _parse_bars(arg)
        return None if beats is None else session.auto_loop(deck, beats)
    if word == "roll":
        if arg == "off":
            return session.roll_off(deck)
        bars = _parse_bars(arg)
        return None if bars is None else session.roll(deck, bars)
    if word == "jump":
        try:
            bars = int(arg)
        except ValueError:
            return None
        return session.beat_jump(deck, bars)
    if word == "pitch":
        if arg in ("reset", "0"):
            return session.set_pitch(deck, 0.0)
        try:
            return session.set_pitch(deck, float(arg.rstrip("%")))
        except ValueError:
            return None
    return None


def _handle_keylock(session: Session, rest: str) -> str:
    """`keylock [a|b] on|off`, or no argument to report both decks."""
    words = rest.lower().split()
    deck = session.live_deck
    if words and words[0] in ("a", "b"):
        deck = words.pop(0)
    if not words:
        states = ", ".join(
            f"{name.upper()} {'on' if session.engine.deck(name).key_lock else 'off'}"
            for name in ("a", "b")
        )
        return f"Key lock: {states}. Say `keylock [a|b] on` or `keylock [a|b] off`."
    if len(words) == 1 and words[0] in ("on", "off"):
        return session.set_key_lock(deck, words[0] == "on")
    return "Say `keylock [a|b] on` or `keylock [a|b] off`."


def _handle_filter(session: Session, rest: str) -> str | None:
    """`filter [a|b] <-1..1> [res <0..1>]`, or `filter [a|b] off`.

    Anything that does not parse returns None, so a sentence such as "filter
    this one out" still reaches the model instead of a usage message.
    """
    words = rest.lower().split()
    deck = session.live_deck
    if words and words[0] in ("a", "b"):
        deck = words.pop(0)
    if words == ["off"]:
        return session.set_filter(deck, 0.0)
    if not words:
        return None
    try:
        position = float(words[0])
    except ValueError:
        return None
    resonance = None
    if len(words) == 3 and words[1] in ("res", "resonance"):
        try:
            resonance = float(words[2])
        except ValueError:
            return None
    elif len(words) != 1:
        return None
    return session.set_filter(deck, position, resonance)


def _handle_hotcue(session: Session, rest: str) -> str:
    """`hotcue [set|clear] [a|b] <n>` -- jump by default."""
    words = rest.lower().split()
    if not words:
        return (
            "Say `hotcue <n>` to jump, `hotcue set <n>` to store the playhead, "
            "or `hotcue clear <n>`. Add `a` or `b` to pick a deck."
        )
    action = "jump"
    if words[0] in ("set", "clear", "jump"):
        action = words.pop(0)
    deck = session.live_deck
    if words and words[0] in ("a", "b"):
        deck = words.pop(0)
    if not words:
        return f"Say which hot cue: `hotcue {action} <1-{an.MAX_HOT_CUES}>`."
    try:
        index = int(words[0])
    except ValueError:
        return f"`{words[0]}` is not a hot cue number."
    if action == "set":
        return session.set_hot_cue(deck, index, " ".join(words[1:]))
    if action == "clear":
        return session.clear_hot_cue(deck, index)
    return session.jump_to_hot_cue(deck, index)


def _handle_grid(session: Session, rest: str) -> str:
    """`grid [a|b] halve|double|nudge <ms>|tap|downbeat <seconds>`."""
    words = rest.lower().split()
    deck = session.live_deck
    if words and words[0] in ("a", "b"):
        deck = words.pop(0)
    usage = (
        "Say `grid [a|b] halve`, `grid [a|b] double`, `grid [a|b] nudge <ms>`, "
        f"`grid [a|b] tap` ({an.MIN_TAPS}+ times, on the beat) or "
        "`grid [a|b] downbeat <seconds>`."
    )
    if not words:
        return usage
    op, args = words[0], words[1:]
    if op == "halve":
        return session.grid_halve(deck)
    if op == "double":
        return session.grid_double(deck)
    if op == "tap":
        return session.grid_tap(deck)
    if op in ("nudge", "downbeat"):
        try:
            value = float(args[0])
        except (IndexError, ValueError):
            return usage
        if op == "nudge":
            return session.grid_nudge(deck, value)
        return session.grid_set_downbeat(deck, value)
    return usage


def _handle_style(session: Session, rest: str) -> str:
    """`style <name|auto>` -- what the next transition should be."""
    name = rest.strip().lower()
    if not name:
        return (
            f"Transition style is {session.transition_style}. "
            f"Say `style <{'|'.join(transition.STYLE_CHOICES)}>`."
        )
    return session.set_transition_style(name)


def repl(session: Session, intent_engine: IntentEngine) -> None:
    print(BANNER)
    while True:
        for line in session.drain_notices():
            print(line)

        try:
            text = input("djai> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            handle_panic(session, "stop")
            return

        for line in session.drain_notices():
            print(line)

        if not text:
            continue

        lowered = text.lower()
        if lowered in PANIC_WORDS:
            if handle_panic(session, lowered):
                return
            continue

        if lowered in ("state", "status"):
            print(session.format_state())
            continue
        if lowered in ("help", "?"):
            print(BANNER)
            continue

        # Manual override, before the model: these must work when it is down.
        reply = handle_override(session, text)
        if reply is not None:
            print(reply)
            continue

        intent = intent_engine.interpret(text, session.model_state())
        session.session_log.write(
            "intent",
            trigger=text,
            action=f"{intent.action} {intent.params}",
            ok=intent.ok,
            error=intent.error,
            fallback=intent.fallback,
            raw=intent.raw,
            latency_s=round(intent.latency_s, 2),
        )

        if intent.fallback:
            # Not an error path: the local model failed, the keyword chain
            # answered, and the session carries on.
            print(f"[local model unavailable: {intent.fallback} - used keywords]")

        if intent.reply:
            print(intent.reply)
        apply_intent(session, intent)


# --- subcommands -------------------------------------------------------------


def _free_the_gpu() -> None:
    """Unload the Ollama model before a GPU batch job (7a step 10). A set keeps
    it loaded for good; the separator and the beat tracker want that VRAM."""
    engine = IntentEngine()
    try:
        ok, detail = engine.unload()
        if ok:
            print(f"[model] {detail} to free the GPU")
    finally:
        engine.close()


def cmd_stems(args: argparse.Namespace) -> int:
    """Precompute stems for the crate. Offline, slow, and never during a set."""
    from djai import stems as stems_mod

    _free_the_gpu()

    if not stems_mod.available():
        print(
            "Stem separation needs PyTorch and torchaudio: pip install .[beats]",
            file=sys.stderr,
        )
        return 1
    crate = load_crate(Path(args.cache))
    if not crate:
        print("No tracks in the cache. Run `python -m djai analyze <folder>` first.")
        return 1
    if args.only:
        wanted = [t for t in crate if args.only.lower() in t.title.lower()]
        if not wanted:
            print(f"No cached track matches {args.only!r}", file=sys.stderr)
            return 1
        crate = wanted

    started = time.time()
    done = skipped = failed = 0
    written = 0
    for i, track in enumerate(crate, 1):
        if not args.force and stems_mod.cached(track.track_id, Path(args.cache)):
            skipped += 1
            print(f"[{i}/{len(crate)}] cached   {track.title}")
            continue
        t0 = time.time()
        try:
            manifest = stems_mod.precompute(track, Path(args.cache), force=args.force)
        except Exception as exc:  # one bad file must not stop the crate
            failed += 1
            log.error("stem separation failed for %s: %s", track.path, exc)
            print(f"[{i}/{len(crate)}] FAILED   {track.title}: {exc}", file=sys.stderr)
            continue
        size = sum(s["bytes"] for s in manifest["stems"].values())
        written += size
        done += 1
        print(
            f"[{i}/{len(crate)}] stems    {track.title}  "
            f"{time.time() - t0:.1f}s  {size / 2**20:.0f} MB  gain {manifest['gain']:.3f}"
        )
    print(
        f"\n{done} separated, {skipped} already cached, {failed} failed; "
        f"{written / 2**30:.2f} GB written in {(time.time() - started) / 60:.1f} min"
    )
    return 1 if failed else 0


def cmd_analyze(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.exists():
        print(f"No such folder: {folder}", file=sys.stderr)
        return 1
    _free_the_gpu()
    an.BEAT_TRACKER = args.tracker
    started = time.time()
    results, analyzed, skipped = analyze_folder(
        folder, Path(args.cache), force=args.force
    )
    print(
        f"\n{len(results)} track(s) in the crate: "
        f"{analyzed} analyzed, {skipped} already cached "
        f"({time.time() - started:.1f}s)"
    )
    _measure_energy(args.cache, force=args.force)
    return 0


def _measure_energy(cache: str, force: bool = False) -> None:
    """The 1-10 energy for every track in the crate not measured yet, as the
    last step of bringing songs in (`analyze`, `import`). Same as running
    `analyze-energy`: measured tracks are skipped."""
    print("\nEnergy:")
    energy_mod.cmd_analyze(argparse.Namespace(
        folder=None, cache=cache, workers=energy_mod.default_workers(), force=force))


def cmd_annotations(args: argparse.Namespace) -> int:
    from djai import annotation as annotations

    if args.action == "provisional":
        written = annotations.write_provisional(args.tracks, Path(args.folder), Path(args.cache))
        for path in written:
            print(f"wrote {path} (provisional)")
        return 0
    report = annotations.compare(Path(args.folder), Path(args.cache))
    for row in report["tracks"]:
        if "error" in row:
            print(f"{row['file']}: {row['error']}")
            continue
        parts = [f"{k} {row[k]['hits']}/{row[k]['n']}" for k in annotations.KINDS if k in row]
        print(f"{row['track'][:34]:34} {'(provisional) ' if row['provisional'] else ''}"
              + ", ".join(parts))
    print(f"\nwithin {report['tolerance_beats']} beat(s):")
    for k, s in report["summary"].items():
        rate = "n/a" if s["hit_rate"] is None else f"{s['hit_rate'] * 100:.0f}%"
        print(f"  {k:<12} {s['hits']}/{s['n']}  {rate}")
    if report["provisional"]:
        print("\n[!] Some annotations are provisional (program-made): these numbers "
              "are a stand-in until a person's marks replace them.")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"Wrote {args.report}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from djai import evalset

    tag = args.tag or time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else Path("renders") / "eval" / tag
    summary = evalset.run(Path(args.pairs), out, Path(args.cache), only=args.only,
                          realtime=not args.fast, tag=tag, remeasure=args.remeasure)
    print(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"Wrote {out / 'report.json'} and {out / 'scorecard.md'}")
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    """Measure agreement with a person's structure annotations (SPEC §2).

    One JSON file per track in the folder: ``{"track": <title or id>,
    "sections": [{"label", "start_bar", "end_bar"}, ...], "vocal_bars":
    [[start, end], ...]}``, bars counted from the first downbeat, ends
    exclusive. Agreement is always measured first, against what analysis
    produced; ``--apply`` then records the annotations as authoritative
    corrections, which re-analysis never overwrites.
    """
    folder = Path(args.folder)
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if not files:
        print(f"No annotation files (*.json) in {folder}", file=sys.stderr)
        return 1
    cache = Path(args.cache)
    crate = an.load_crate(cache)
    reports: list[dict] = []
    for f in files:
        try:
            ann = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"{f.name}: unreadable ({exc})")
            continue
        needle = str(ann.get("track") or f.stem)
        ta = _resolve_track(crate, needle)
        if ta is None:
            print(f"{f.name}: no cached track matches {needle!r}")
            continue
        reason = understanding.validate_structure(ann.get("sections"), ann.get("vocal_bars"))
        if reason is not None:
            print(f"{f.name}: {reason}")
            continue
        report = understanding.structure_agreement(ta, ann)
        report["already_corrected"] = bool(ta.structure_manually_corrected)
        reports.append(report)

        def pct(key: str) -> str:
            v = report.get(key)
            return "  n/a" if v is None else f"{v:5.0%}"

        print(
            f"{ta.title[:40]:40}  labels {pct('label_accuracy')}  "
            f"bounds found {pct('boundary_recall')} real {pct('boundary_precision')}  "
            f"vocals P {pct('vocal_precision')} R {pct('vocal_recall')}"
            + ("  (already corrected: compares with itself)" if report["already_corrected"] else "")
        )
        for d in report["label_disagreements"]:
            print(f"    bars {d['start_bar']}-{d['end_bar']}: ours {d['ours']}, yours {d['theirs']}")
        if report["missed_boundaries"] or report["false_boundaries"]:
            print(
                f"    missed boundaries {report['missed_boundaries']}, "
                f"false {report['false_boundaries']}"
            )
        if args.apply:
            understanding.correct_structure(
                ta, ann.get("sections"), ann.get("vocal_bars") if "vocal_bars" in ann else None
            )
            an.write_sidecar(ta, cache)

    fresh = [r for r in reports if not r["already_corrected"]]
    bars = sum(r["bars_compared"] for r in fresh)
    agree = sum(r["bars_compared"] * (r["label_accuracy"] or 0.0) for r in fresh)
    few = " (SPEC §2 asks for 10 or more)" if len(fresh) < 10 else ""
    if bars:
        print(f"\n{len(fresh)} track(s) compared{few}; "
              f"bar-label accuracy {agree / bars:.1%} over {bars} bars")
    else:
        print(f"\n{len(fresh)} track(s) compared{few}; no overlapping bars to score")
    if args.apply:
        print(f"Recorded {len(reports)} annotation(s) as manual structure corrections.")
    if args.report:
        Path(args.report).write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Report written to {args.report}")
    return 0


def _resolve_track(crate: list[TrackAnalysis], needle: str) -> TrackAnalysis | None:
    """Find a cached track by id, exact title, path, or unique substring."""
    for t in crate:
        if needle in (t.track_id, t.title) or Path(t.path) == Path(needle):
            return t
    matches = [t for t in crate if needle.lower() in t.title.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(sorted(t.title for t in matches)[:6])
        print(f"{needle!r} matches {len(matches)} tracks: {names} ...", file=sys.stderr)
    return None


def run_shutdown_steps(*steps) -> list[str]:
    """Run every teardown step, whatever happens to the ones before it.

    Each step stands on its own. A Ctrl+C during the first one used to skip
    the rest, and the step it skipped was the one that closes the session --
    and with it the recording. Losing a set's recording to an impatient
    keypress at the end of the night is not a trade worth making.

    ``KeyboardInterrupt`` is caught deliberately, not by accident: every step
    passed here is bounded, so there is nothing left worth interrupting.

    Returns the names of the steps that did not close cleanly.
    """
    failed: list[str] = []
    for what, close in steps:
        if close is None:
            continue
        try:
            close()
        except BaseException as exc:  # noqa: BLE001 - see the docstring
            failed.append(what)
            print(
                f"  [!] {type(exc).__name__} while closing {what}; "
                f"carrying on with the rest of the shutdown",
                file=sys.stderr,
            )
    return failed


def cmd_render(args: argparse.Namespace) -> int:
    from djai.render import render_transition

    crate = load_crate(Path(args.cache))
    if not crate:
        print(f"No analysed tracks in {args.cache}.", file=sys.stderr)
        return 1

    track_a = _resolve_track(crate, args.track_a)
    track_b = _resolve_track(crate, args.track_b)
    if track_a is None or track_b is None:
        missing = args.track_a if track_a is None else args.track_b
        print(f"No cached track matching {missing!r}.", file=sys.stderr)
        return 1

    styles = (
        list(transition.STYLES) if args.style == "all" else [args.style]
    )
    print(f"A: {track_a.title}  {track_a.bpm:.2f} BPM  {track_a.camelot}")
    print(f"B: {track_b.title}  {track_b.bpm:.2f} BPM  {track_b.camelot}")

    import os
    import shutil

    stem = f"{track_a.title}__{track_b.title}"
    temp_dir: Path | None = None
    if args.out:
        base = Path(args.out)  # an explicit destination is always kept
    elif args.keep_renders:
        base = Path("renders") / stem
    else:
        # Renders are for inspection, and 25 left behind had grown to 254 MB.
        # By default they go to a scratch folder inside renders/ that is
        # removed when this command exits; --keep-renders keeps them.
        temp_dir = Path("renders") / (
            f"{RENDER_TEMP_PREFIX}{os.getpid()}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        base = temp_dir / stem
    try:
        for style in styles:
            out = base if len(styles) == 1 else Path(f"{base}__{style}")
            print(f"\n[{style}]")
            started = time.time()
            result = render_transition(
                track_a, track_b, out, blocksize=args.blocksize,
                transition_bars=args.bars, style=style,
                key_lock=False if args.no_key_lock else None,
            )
            elapsed = time.time() - started
            print(
                f"Rendered {result.duration_s:.1f}s of audio in {elapsed:.1f}s "
                f"({result.duration_s / max(elapsed, 1e-9):.0f}x realtime), "
                f"deck B rate {result.rate_b:.5f}"
            )
            if getattr(result, "drop_aligned", False):
                print(f"  drops aligned: A from {result.placement['start_s']:.1f}s, "
                      f"B from {result.placement['in_entry_s']:.1f}s")
            print(f"  {result.wav_path}")
            print(f"  {result.envelope_path}")
            print(f"  {result.grid_path}")
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"\nRemoved {temp_dir}. Pass --keep-renders to keep the files.")
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    from djai.reference import analyze_sets, write_profile

    sets_dir = Path(args.sets)
    markers = Path(args.markers)
    if not sets_dir.is_dir():
        print(f"No such folder: {sets_dir}", file=sys.stderr)
        return 1
    if not markers.exists():
        print(f"No such markers file or folder: {markers}", file=sys.stderr)
        return 1
    if markers.is_dir() and not sorted(markers.glob("*.txt")):
        print(f"No .txt markers files in {markers}", file=sys.stderr)
        return 1

    started = time.time()
    measurements, profile = analyze_sets(sets_dir, markers)
    if not measurements:
        print(f"No markers parsed from {markers}.", file=sys.stderr)
        return 1

    out = write_profile(profile, Path(args.out))
    m = profile["measures"]
    print(
        f"\n{profile['n_transitions']} transition(s) measured across "
        f"{profile['n_sets']} set(s), {profile['n_rejected']} rejected "
        f"({time.time() - started:.1f}s)"
    )
    for key in ("length_bars", "bpm_delta_pct", "level_change_db", "low_dip_db"):
        s = m.get(key, {})
        if s.get("n"):
            print(
                f"  {key:<16} median {s['median']:>8.2f}   "
                f"IQR [{s['iqr'][0]:.2f}, {s['iqr'][1]:.2f}]   n={s['n']}"
            )
    print(f"  grid alignment   {profile['grid_alignment']}")

    # Per set as well as pooled. Different DJs in different genres blend at
    # different lengths, and a pooled median across them can land in the gap
    # between the two and describe neither.
    if len(profile.get("by_set", {})) > 1:
        print("\n  per set:")
        for name, s in profile["by_set"].items():
            lb = s["measures"].get("length_bars", {})
            if not lb.get("n"):
                continue
            print(
                f"    {name[:44]:<46} n={s['n']:<3} {s['median_bpm']:>6.1f} BPM  "
                f"length {lb['median']:>6.2f} bars "
                f"[{lb['iqr'][0]:.1f}-{lb['iqr'][1]:.1f}]"
            )

    print(f"\nWrote {out}")
    if profile["n_transitions"] < 30:
        print(
            f"\n[!] Only {profile['n_transitions']} usable transitions. "
            "At least 30 are needed before these medians should move any "
            "config default.",
            file=sys.stderr,
        )
    return 0


#: Scratch folders `render` creates inside renders/ start with this, so `clean`
#: can recognise one a crashed run left behind.
RENDER_TEMP_PREFIX = "_tmp_"


def cmd_clean(args: argparse.Namespace) -> int:
    """List what can be deleted, with sizes, and delete it only on a typed yes."""
    from djai import housekeeping as hk
    from djai.supervisor import LOG_ROTATE_KEEP

    items = hk.find_reclaimable(
        renders_dir=Path(args.renders),
        record_dir=Path(args.record_dir),
        log_dir=Path(args.logs),
        cache_dir=Path(args.cache),
        keep_recordings=config.RECORD_RETENTION,
        keep_logs=LOG_ROTATE_KEEP,
    )
    if not items:
        print("Nothing to clean.")
        return 0

    total = sum(item.size for item in items)
    print(f"clean would delete {len(items)} item(s), {total / 2**20:,.1f} MB in all:\n")
    for item in items:
        print(f"  {item.size / 2**20:9.1f} MB  {item.path}  ({item.reason})")
    print(
        "\nNot touched: your music, reference sets, current cache entries, "
        "current session logs and the newest recordings."
    )
    try:
        answer = input("Type 'yes' to delete these: ")
    except EOFError:
        answer = ""
    if answer.strip().lower() != "yes":
        print("Nothing deleted.")
        return 0

    deleted, freed, failed = hk.delete(items)
    print(f"Deleted {deleted} item(s), freed {freed / 2**20:,.1f} MB.")
    for path, error in failed:
        print(f"  [!] could not delete {path}: {error}", file=sys.stderr)
    return 1 if failed else 0


def cmd_import(args: argparse.Namespace) -> int:
    """Import grids, cues and playlists from a Rekordbox XML export or Serato."""
    from collections import Counter as _Counter

    from djai import library_import as li

    rules: list[tuple[str, str]] = []
    for rule in args.relocate:
        if "=" not in rule:
            print(f"--relocate wants OLD=NEW, got {rule!r}", file=sys.stderr)
            return 2
        old, new = rule.split("=", 1)
        rules.append((old, new))
    source = Path(args.path)
    if not source.exists():
        print(f"No such file or folder: {source}", file=sys.stderr)
        return 1
    if args.source == "rekordbox":
        tracks = li.parse_rekordbox_xml(source)
    else:
        tracks = li.parse_serato(source, Path(args.root) if args.root else None)
    print(f"{len(tracks)} track(s) in {source}")
    summaries = li.apply_import(
        tracks, Path(args.cache), analyze_missing=not args.no_analyze,
        relocate_rules=rules,
    )
    for summary in summaries:
        print(summary.line())
    counts = _Counter(s.status for s in summaries)
    print(
        f"\n{len(summaries)} file(s): "
        + ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    )
    if not args.no_analyze:
        _measure_energy(args.cache)
    return 1 if counts.get("failed") else 0


def cmd_score(args: argparse.Namespace) -> int:
    """Score djai's key, BPM and downbeat against Rekordbox or Serato's (to-do 3.2)."""
    from djai import library_import as li

    rules = [tuple(r.split("=", 1)) for r in args.relocate if "=" in r]
    source = Path(args.path)
    if not source.exists():
        print(f"No such file or folder: {source}", file=sys.stderr)
        return 1
    tracks = (li.parse_rekordbox_xml(source) if args.source == "rekordbox"
              else li.parse_serato(source, Path(args.root) if args.root else None))
    rows = li.score_reference(tracks, Path(args.cache), relocate_rules=rules)
    for r in rows:
        parts = [f"{r['status']:12s} {r['title'][:40]:40s}"]
        if "key_ref" in r:
            mark = "=" if r["key_exact"] else ("~" if r["key_compatible"] else "x")
            parts.append(f"key {r['key']:>3s}{mark}{r['key_ref']:<3s}")
        if "bpm_kind" in r:
            parts.append(f"bpm {r['bpm']:.2f}/{r['bpm_ref']:.2f} {r['bpm_kind']}")
        if "downbeat_ms" in r:
            parts.append(f"downbeat {r['downbeat_ms']:.1f} ms {'ok' if r['downbeat_ok'] else 'off'}")
        if r["skipped"]:
            parts.append(f"[{'; '.join(r['skipped'])}]")
        print("  ".join(parts))
    t = li.score_totals(rows)

    def pct(pair):
        right, n = pair
        return f"{right}/{n} ({100.0 * right / n:.0f}%)" if n else "none scored"

    print(f"\nkey exact          {pct(t['key_exact'])}")
    print(f"key compatible     {pct(t['key_compatible'])}")
    print(f"bpm within {li.SCORE_BPM_TOLERANCE}    {pct(t['bpm'])}")
    print(f"bpm octave errors  {pct(t['bpm_octave'])}   kinds: {t['bpm_kinds'] or '-'}")
    print(f"downbeat <= {li.SCORE_DOWNBEAT_MS:.0f} ms  {pct(t['downbeat'])}")
    print(f"constant offset    {t['downbeat_offset_ms']:+.1f} ms (djai minus reference; a "
          f"decoder delay, not an analysis error)")
    print(f"downbeat, offset taken out  {pct(t['downbeat_after_offset'])}")
    return 0


def cmd_devices(_: argparse.Namespace) -> int:
    for index, name, api, channels in list_output_devices():
        print(f"{index:3d}  {name[:52]:52s} [{api}]  {channels}ch")
    return 0


def _parse_cue_channels(raw: str | None) -> tuple[int, int] | None:
    """``"3,4"`` -> ``(3, 4)``. 1-based, as every audio interface labels them."""
    if not raw:
        return None
    parts = [p.strip() for p in raw.replace(":", ",").split(",")]
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"--cue-channels wants two channel numbers, got {raw!r}")
    lo, hi = int(parts[0]), int(parts[1])
    if hi != lo + 1 or lo < 1:
        raise ValueError(
            f"--cue-channels wants an adjacent 1-based pair like 3,4; got {raw!r}"
        )
    return (lo, hi)


def cmd_preflight(args: argparse.Namespace) -> int:
    recording = (args.record or config.RECORD_ENABLED) and not args.no_record
    record_dir = Path(args.record_dir) if recording else None

    def progress(i: int, total: int, title: str) -> None:
        if i == 1 or i % 10 == 0 or i == total:
            print(f"      decoding {i}/{total}: {title[:48]}", flush=True)

    print(f"Pre-flight: cache {args.cache}, logs {args.logs}")
    report = run_preflight(
        cache_dir=Path(args.cache),
        log_dir=Path(args.logs),
        blocksize=args.blocksize,
        require_ollama=not args.no_llm,
        record_dir=record_dir,
        decode_limit=args.decode_limit,
        progress=progress if args.verbose else None,
    )

    print()
    for check in report.checks:
        print(check)
        for warning in check.warnings:
            print(f"       [!] {warning}")

    print()
    if report.ok:
        print("PREFLIGHT PASSED - ready to play.")
        return 0
    print(f"PREFLIGHT FAILED - {len(report.failures)} problem(s):")
    for check in report.failures:
        print(f"  {check.name}: {check.detail}")
    return 1


def cmd_tag(args: argparse.Namespace) -> int:
    """Tag one song, show its tags, or list every tagged song. Offline."""
    cache = Path(args.cache)
    crate = load_crate(cache)
    tags = gig_mod.load_tags(cache)
    by_id = {t.track_id: t for t in crate}
    if not args.song:
        rows = sorted((by_id[tid].title, t.describe()) for tid, t in tags.items()
                      if tid in by_id and not t.empty)
        if not rows:
            print("No tracks are tagged.")
        for title, text in rows:
            print(f"{title}: {text}")
        return 0
    found = songs.lookup(crate, args.song)
    if found.status != "match":
        if found.status == "ambiguous":
            print(f"{args.song!r} could be any of:")
            for t in found.tracks:
                print(f"  - {t.title}")
        else:
            print(f"No track matches {args.song!r}.")
        return 1
    track = found.track
    try:
        changes = gig_mod.parse_changes(args.tags)
    except ValueError as exc:
        print(f"Not tagged: {exc}.")
        return 1
    if changes:
        gig_mod.apply_changes(tags, track.track_id, changes)
        gig_mod.save_tags(cache, tags)
    print(f"{track.title}: {tags.get(track.track_id, gig_mod.Tags()).describe()}")
    return 0


def cmd_gig(args: argparse.Namespace) -> int:
    """Read a gig file against the crate and say what it resolves to."""
    cache = Path(args.cache)
    crate = load_crate(cache)
    try:
        gig = gig_mod.load_gig(args.path, crate, cache)
    except ValueError as exc:
        print(f"Gig not loaded: {exc}")
        return 2
    tags = gig_mod.load_tags(cache)
    print(gig.describe(set(), len(crate)))
    by_id = {t.track_id: t for t in crate}
    for tid in gig.must:
        print(f"  must-play: {by_id[tid].title}")
    for tid in sorted(gig.never, key=lambda i: by_id[i].title):
        print(f"  do-not-play: {by_id[tid].title}")
    pool = len(crate) - len(gig.excluded(crate, tags))
    print(f"  the autopilot chooses from {pool} track(s)")
    for line in gig.unresolved:
        print(f"  [!] {line}")
    return 1 if gig.unresolved else 0


def cmd_play(args: argparse.Namespace) -> int:
    crate = load_crate(Path(args.cache))
    if not crate:
        print(
            f"No analysed tracks in {args.cache}. "
            "Run `python -m djai analyze <folder>` first.",
            file=sys.stderr,
        )
        return 1
    print(f"Crate: {len(crate)} track(s) from {args.cache}")
    # Before the model starts loading, which takes several GB on its own.
    memory = check_memory()
    for warning in memory.warnings:
        print(f"[!] {warning}")

    try:
        cue_channels = _parse_cue_channels(args.cue_channels)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if cue_channels is not None and args.cue_device is not None:
        print(
            "--cue-device and --cue-channels are alternatives: the first opens a "
            "second stream, the second routes within one device.",
            file=sys.stderr,
        )
        return 1

    intent_engine = IntentEngine()
    if args.no_llm:
        # The documented switch for this: with `available` false, every
        # interpret() returns from the keyword chain without touching HTTP.
        intent_engine.available = False
        print("Model disabled (--no-llm): commands are matched by keyword only.")
    else:
        # Warm the model on its own thread, and open the audio stream without
        # waiting for it. A cold 8B load off disk measured 62 s on this machine
        # -- past the 60 s warmup budget -- and warming before the stream opened
        # meant a minute in which the room could not be played at all. Nothing
        # downstream waits on this: the autopilot's cueing and selection are
        # rule-based, and a transition design that is not back in time runs as
        # the preset instead.
        print(
            f"Loading model in the background... "
            f"({intent_engine.model} at {intent_engine.base_url})"
        )

        def warm() -> None:
            ok, detail = intent_engine.warmup()
            if ok:
                print(f"[model] {detail}")
            elif intent_engine.available:
                print(f"[model] [!] {detail}")
            else:
                print(
                    f"[model] [!] {detail}\n"
                    "[model] Continuing in fallback-only mode: typed commands are "
                    "matched by keyword instead.\n"
                    f"[model] Start Ollama at any time and it is picked up "
                    f"(expected at {intent_engine.base_url})."
                )
                intent_engine.reload(down=True)

        threading.Thread(target=warm, name="djai-model-warmup", daemon=True).start()

    record_path = None
    # Off unless asked for. `--no-record` is still accepted and still wins, so
    # a script written when recording was the default keeps working.
    if (args.record or config.RECORD_ENABLED) and not args.no_record:
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        record_path = Path(args.record_dir) / f"set_{stamp}.flac"

    session = Session(
        crate,
        device=args.device,
        blocksize=args.blocksize,
        log_dir=Path(args.logs),
        cue_device=args.cue_device,
        cue_channels=cue_channels,
        record_path=record_path,
        fallback_enabled=not args.no_fallback,
        cache_dir=Path(args.cache),
    )
    session.session_log.write("memory_check", trigger="set starting",
                              action="; ".join(memory.warnings) or memory.detail)
    # Used only to design transitions during the pre-roll, on its own thread.
    session.intent_engine = intent_engine

    def on_model(detail: str) -> None:
        session.notify(f"[model] {detail}")
        session.session_log.write("model", trigger="no answer mid-set", action=detail)

    intent_engine.on_model = on_model
    # Crash-safe set state (Phase 3.2/3.3): a killed set resumes here.
    print(session.attach_set_state(Path(args.logs) / "set_state.json"))
    if args.gig:
        # Before the plan: tonight's crate and lists shape it.
        reply = session.load_gig(args.gig)
        print(reply)
        if reply.startswith("Gig not loaded"):
            return 2
    # SPEC §6: the set is planned and critic-scored, and both are logged,
    # before anything plays.
    plan = session.replan("planned")
    if plan is not None:
        print(plan.summary())
    try:
        session.start()
    except Exception as exc:
        print(f"Could not start audio: {exc}", file=sys.stderr)
        print("Try `python -m djai devices` and pass --device <index>.", file=sys.stderr)
        return 1

    print(f"Audio device {session.engine.device}, blocksize {args.blocksize}")
    if session.engine.cue_mode == "none":
        if args.cue_device is not None or cue_channels is not None:
            print("  [!] cue output unavailable - running MASTER ONLY")
        else:
            print("  Cue output: none configured - master only")
    else:
        print(f"  Cue output: {session.engine.cue_mode} (say `cue a` / `cue b`)")
    if record_path is not None:
        print(f"Recording: {record_path}")
    print(f"Session log: {session.session_log.path}")

    ui = None
    if args.ui:
        from djai.ui_server import UIServer

        ui = UIServer(session, intent_engine, host=args.ui_host, port=args.ui_port)
        try:
            ui.start()
            print(f"UI: {ui.url}   (the terminal below stays live)")
        except Exception as exc:
            print(f"Could not start the UI: {exc}", file=sys.stderr)
            ui = None

    try:
        if args.autostart:
            if not session.start_first_track():
                return 1
            if session.arm_fallback():
                print(f"Fallback armed: {session.watchdog.player.title}")
        else:
            # Idle by default. Nothing is selected, decoded or scheduled until
            # an operator loads a deck: no selector call, no transition plan and
            # no model call happens while both decks are EMPTY.
            print(
                "Idle: both decks empty. Load a deck from the UI, or type "
                "`play <track>` here. Use --autostart to open with a track."
            )
            # The safety net needs decoded audio, and nothing is decoded yet, so
            # it arms itself once the first track is actually playing.
            session.autoarm_fallback = True
            print("Fallback: arms once the first track starts.")
        repl(session, intent_engine)
    finally:
        run_shutdown_steps(
            ("the web UI", ui.stop if ui is not None else None),
            ("the session", session.shutdown),
            # Given back to the GPU when the set is over (7a step 10): during
            # it the model stays loaded for good.
            ("the model", None if args.no_llm else intent_engine.unload),
            ("the model client", intent_engine.close),
        )
        print(
            f"Session over. {session.engine.frames_played / SAMPLE_RATE:.0f}s played, "
            f"{session.engine.underruns} underrun(s), "
            f"{session.supervisor.interventions} supervisor intervention(s)."
        )
        if session.recorder is not None:
            rec = session.recorder
            note = f"Recording: {rec.path} ({rec.seconds_written:.0f}s)"
            if rec.dropped_frames:
                note += f", {rec.dropped_frames} frames dropped by the writer"
            if rec.error:
                note += f", STOPPED EARLY: {rec.error}"
            print(note)
        if session.watchdog is not None and session.watchdog.tripped:
            print(f"[!] The fallback player took over: {session.watchdog.reason}")
        print(f"Log: {session.session_log.path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="djai", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser(
        "analyze", help="analyse a folder of tracks, energy included (offline)")
    p_analyze.add_argument("folder", help="folder of audio files, searched recursively")
    p_analyze.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_analyze.add_argument(
        "--force", action="store_true", help="re-analyse even if cached"
    )
    p_analyze.add_argument(
        "--tracker", choices=an.BEAT_TRACKERS, default=an.BEAT_TRACKER,
        help="beat tracker: Beat This! when installed (auto), required "
             "(beat_this), or the original librosa detector",
    )
    p_analyze.set_defaults(func=cmd_analyze)

    p_energy = sub.add_parser(
        "analyze-energy", help="measure each track's 1-10 energy (offline, cached)")
    p_energy.add_argument("folder", nargs="?",
                          help="audio folder; default: every track in the cache")
    p_energy.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_energy.add_argument("--workers", type=int, default=energy_mod.default_workers())
    p_energy.add_argument("--force", action="store_true", help="re-measure cached tracks")
    p_energy.set_defaults(func=energy_mod.cmd_analyze)

    p_ereport = sub.add_parser("energy-report", help="energy histogram and tracks by energy")
    p_ereport.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_ereport.set_defaults(func=energy_mod.cmd_report)

    p_eset = sub.add_parser("energy-set", help="pin a track's energy by hand (wins over the score)")
    p_eset.add_argument("track", help="audio file or track id")
    p_eset.add_argument("energy", help="1-10, or `clear`")
    p_eset.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_eset.set_defaults(func=energy_mod.cmd_set)

    p_ecal = sub.add_parser(
        "calibrate-energy", help="fit the energy weights to reference tracklists")
    p_ecal.add_argument("tracklists", nargs="+",
                        help="text/.m3u files, one audio path per line, in play order")
    p_ecal.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_ecal.add_argument("--workers", type=int, default=energy_mod.default_workers())
    p_ecal.add_argument("--weights", default=str(energy_mod.WEIGHTS_PATH))
    p_ecal.add_argument("--report-dir", default="calibration")
    p_ecal.add_argument("--dry-run", action="store_true", help="report only, keep the weights")
    p_ecal.set_defaults(func=energy_mod.cmd_calibrate)

    p_annotate = sub.add_parser(
        "annotate",
        help="compare analysed structure with your annotations; --apply keeps them",
    )
    p_annotate.add_argument("folder", help="folder of per-track annotation .json files")
    p_annotate.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_annotate.add_argument(
        "--apply", action="store_true",
        help="after reporting, record the annotations as manual corrections",
    )
    p_annotate.add_argument("--report", help="also write the full report as JSON here")
    p_annotate.set_defaults(func=cmd_annotate)

    p_eval = sub.add_parser(
        "eval", help="render the eval pairs through a live session and measure them"
    )
    p_eval.add_argument("--pairs", default="eval/pairs.json")
    p_eval.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_eval.add_argument("--out", default=None, help="output folder (default renders/eval/<tag>)")
    p_eval.add_argument("--tag", default=None)
    p_eval.add_argument("--only", type=int, nargs="*", help="pair ids to run")
    p_eval.add_argument(
        "--fast", action="store_true",
        help="do not pace in real time (workers may lag what a live set does)",
    )
    p_eval.add_argument(
        "--remeasure", action="store_true",
        help="measure the renders already in the output folder again; render nothing",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_ann = sub.add_parser(
        "annotations",
        help="score drop/breakdown/phrase/vocal-line detection against annotations",
    )
    p_ann.add_argument("action", choices=["compare", "provisional"])
    p_ann.add_argument("tracks", nargs="*", help="provisional: titles to write stand-ins for")
    p_ann.add_argument("--folder", default="eval/annotations")
    p_ann.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_ann.add_argument("--report", default=None, help="compare: also write the report here")
    p_ann.set_defaults(func=cmd_annotations)

    p_play = sub.add_parser("play", help="start the engine and the REPL")
    p_play.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_play.add_argument("--logs", default=str(DEFAULT_LOG_DIR))
    p_play.add_argument("--device", type=int, default=None, help="output device index")
    p_play.add_argument("--blocksize", type=int, default=DEFAULT_BLOCKSIZE)
    p_play.add_argument(
        "--ui", action="store_true", help="also serve the web UI (REPL stays live)"
    )
    p_play.add_argument("--ui-host", default="127.0.0.1")
    p_play.add_argument("--ui-port", type=int, default=8765)
    p_play.add_argument(
        "--cue-device", type=int, default=None,
        help="second output device for pre-listen (see `djai devices`)",
    )
    p_play.add_argument(
        "--cue-channels", default=None, metavar="LO,HI",
        help="pre-listen on this 1-based channel pair of the master device, "
             "e.g. 3,4 (alternative to --cue-device)",
    )
    p_play.add_argument(
        "--no-llm", action="store_true",
        help="never call Ollama; keyword matching only",
    )
    p_play.add_argument(
        "--record-dir", default=config.RECORD_DIR,
        help="where to write the session recording",
    )
    p_play.add_argument(
        "--record", action="store_true",
        help="record the master output to FLAC (off by default)",
    )
    p_play.add_argument(
        "--no-record", action="store_true",
        help="never record, even if RECORD_ENABLED is set",
    )
    p_play.add_argument(
        "--no-fallback", action="store_true",
        help="do not arm the fallback player (not recommended in a club)",
    )
    p_play.add_argument(
        "--autostart", action="store_true",
        help="pick a track and start playing at launch (default: start idle)",
    )
    p_play.add_argument(
        "--gig", default=None, metavar="FILE",
        help="tonight's gig file: crate, must-play, do-not-play, clean (JSON; see docs/how-to.md)",
    )
    p_play.set_defaults(func=cmd_play)

    p_render = sub.add_parser(
        "render", help="render one A->B transition offline for inspection"
    )
    p_render.add_argument("track_a", help="cached track: id, title, or substring")
    p_render.add_argument("track_b", help="cached track: id, title, or substring")
    p_render.add_argument("--out", default=None, help="output path stem")
    p_render.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_render.add_argument(
        "--style", default="bass_swap",
        choices=list(transition.STYLES) + ["all"],
        help="transition style to render, or `all` for one render per style",
    )
    p_render.add_argument("--blocksize", type=int, default=None)
    p_render.add_argument(
        "--bars", type=float, default=None, help="transition length in bars"
    )
    p_render.add_argument(
        "--keep-renders", action="store_true",
        help="keep the rendered files in renders/ (default: removed on exit)",
    )
    p_render.add_argument(
        "--no-key-lock", action="store_true",
        help="resample deck B to tempo instead of stretching it at original pitch",
    )
    p_render.set_defaults(func=cmd_render)

    p_ref = sub.add_parser(
        "reference", help="measure transitions in recorded sets you supply"
    )
    p_ref.add_argument("sets", help="folder of recorded DJ sets")
    p_ref.add_argument(
        "markers",
        help="markers .txt file, or a folder of them (one per set)",
    )
    p_ref.add_argument("--out", default="reference_profile.json")
    p_ref.set_defaults(func=cmd_reference)

    p_pre = sub.add_parser(
        "preflight", help="check everything needed to play, before the doors open"
    )
    p_pre.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_pre.add_argument("--logs", default=str(DEFAULT_LOG_DIR))
    p_pre.add_argument("--blocksize", type=int, default=DEFAULT_BLOCKSIZE)
    p_pre.add_argument(
        "--no-llm", action="store_true",
        help="do not require Ollama (the set will run rule-based)",
    )
    p_pre.add_argument("--record-dir", default=config.RECORD_DIR)
    p_pre.add_argument(
        "--record", action="store_true",
        help="also check space for a recording (recording is off by default)",
    )
    p_pre.add_argument(
        "--no-record", action="store_true", help="do not check recording space"
    )
    p_pre.add_argument(
        "--decode-limit", type=int, default=None, metavar="N",
        help="decode only the first N tracks (0 = all; default from config)",
    )
    p_pre.add_argument(
        "-v", "--verbose", action="store_true", help="print decode progress"
    )
    p_pre.set_defaults(func=cmd_preflight)

    p_import = sub.add_parser(
        "import",
        help="import beat grids, hot cues and playlists from Rekordbox XML or Serato",
    )
    p_import.add_argument("source", choices=["rekordbox", "serato"])
    p_import.add_argument(
        "path", help="a Rekordbox XML export, or a _Serato_ folder or .crate file"
    )
    p_import.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_import.add_argument(
        "--root", default=None,
        help="Serato: where its relative track paths start (default: the _Serato_ folder's drive)",
    )
    p_import.add_argument(
        "--relocate", action="append", default=[], metavar="OLD=NEW",
        help="rewrite a path prefix, for a library that has moved (repeatable)",
    )
    p_import.add_argument(
        "--no-analyze", action="store_true",
        help="only update tracks already in the cache; do not analyse new ones",
    )
    p_import.set_defaults(func=cmd_import)

    p_score = sub.add_parser(
        "score",
        help="score djai's key, BPM and downbeat against Rekordbox XML or Serato (read-only)",
    )
    p_score.add_argument("source", choices=["rekordbox", "serato"])
    p_score.add_argument("path", help="a Rekordbox XML export, or a _Serato_ folder or .crate file")
    p_score.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_score.add_argument("--root", default=None, help="Serato: where its relative track paths start")
    p_score.add_argument("--relocate", action="append", default=[], metavar="OLD=NEW",
                         help="rewrite a path prefix, for a library that has moved (repeatable)")
    p_score.set_defaults(func=cmd_score)

    p_tag = sub.add_parser(
        "tag", help="tag a song (hit, anthem, explicit, era, genre block, rating), or list tags",
    )
    p_tag.add_argument("song", nargs="?", default="",
                       help="the song, as at the prompt (fuzzy title/artist); omit to list")
    p_tag.add_argument("tags", nargs="*",
                       help="hit anthem explicit clean era=2000s block=reggaeton rating=4; "
                            "-hit clears one, clear clears all")
    p_tag.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_tag.set_defaults(func=cmd_tag)

    p_gig = sub.add_parser("gig", help="check a gig file against the crate (read-only)")
    p_gig.add_argument("path", help="the gig file (JSON)")
    p_gig.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_gig.set_defaults(func=cmd_gig)

    p_stems = sub.add_parser(
        "stems", help="precompute drum/bass/vocal/other stems (offline, GPU)"
    )
    p_stems.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_stems.add_argument(
        "--force", action="store_true", help="re-separate even if cached"
    )
    p_stems.add_argument(
        "--only", default="", metavar="TITLE",
        help="only tracks whose title contains this",
    )
    p_stems.set_defaults(func=cmd_stems)

    p_clean = sub.add_parser(
        "clean", help="report reclaimable disk space; delete it on confirmation"
    )
    p_clean.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    p_clean.add_argument("--logs", default=str(DEFAULT_LOG_DIR))
    p_clean.add_argument("--record-dir", default=config.RECORD_DIR)
    p_clean.add_argument("--renders", default="renders")
    p_clean.set_defaults(func=cmd_clean)

    p_dev = sub.add_parser("devices", help="list usable audio output devices")
    p_dev.set_defaults(func=cmd_devices)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
