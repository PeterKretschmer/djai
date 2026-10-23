/* djai booth screen. Vanilla JS + Canvas, no build step, no framework.
 *
 * Three channels, deliberately separate:
 *   - plain HTTP POSTs for PANIC / CUT / STOP
 *   - plain HTTP POSTs for the overrides (lock, skip, redo, resume, queue)
 *   - a WebSocket carrying 20 Hz state, chat, and the takeover gestures
 *
 * The panic buttons never touch the socket, so they still work when the model
 * is wedged, the socket is dead, and the numbers on screen are stale.
 *
 * This file decides nothing musical. Every button names an existing server
 * command; there is no scheduling, transition or selection logic here.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const DECKS = ["a", "b"];
const CSSV = getComputedStyle(document.documentElement);
const COLOUR = { a: CSSV.getPropertyValue("--a").trim(), b: CSSV.getPropertyValue("--b").trim() };
const BAND = ["--band-low", "--band-mid", "--band-high"].map((v) => CSSV.getPropertyValue(v).trim());
const AI_C = CSSV.getPropertyValue("--ai").trim();
// Canvas labels use the mono face, so a label's width is its length times
// one fixed advance (in em) and never needs measuring.
const MONO_ADVANCE = 0.632;
const monoFonts = {};
const monoFont = (px, dpr) => monoFonts[px * dpr] || (monoFonts[px * dpr] = `700 ${px * dpr}px "Atkinson Mono", monospace`);
const OTHER = { a: "b", b: "a" };

let state = null;
let ws = null;
let stateAt = 0;        // when the last state frame arrived, on this page's clock
let saidAt = 0;         // when the status line last showed a reply
const waves = { a: null, b: null };   // waveform payload per deck
const wanted = { a: null, b: null };  // track_id the payload belongs to
const bands = { a: null, b: null };   // coloured band levels per deck
const takeover = { a: false, b: false };
let library = [];

/* ---------------- status line: one line, the latest word ---------------- */

function say(text, kind = "") {
  const s = $("status");
  s.textContent = text;
  s.className = kind;
  if (kind !== "quiet") saidAt = performance.now();
}

/* Engine notices are written for the terminal. The booth line keeps the ones a
 * DJ acts on -- trouble, and what is cued, armed or now playing -- without the
 * [tag]. Preview maths and design notes stay in the terminal and the log. */
const NOTICE_ALARM = /^\[(fallback|audio|engine)\]|warning|error|refused|failed|set aside|ran out|running out|no compatible/i;
// "[fallback] armed" is news, not trouble, and it is what replaces an earlier
// "safety net NOT armed" warning once that has had its moment.
const NOTICE_NEWS = /^\[(cue|copilot)\]|^\[fallback\] armed|^\[autopilot\] (now playing|last call|timed phase)|^\[autopilot\] [\w ]+ into .+ in \d+ bars$/i;
function boothNotice(notice) {
  const alarm = NOTICE_ALARM.test(notice) && !/^\[fallback\] armed/i.test(notice);
  if (!alarm && !NOTICE_NEWS.test(notice)) return null;
  return { text: notice.replace(/^\[[^\]]+\]\s*/, ""), kind: alarm ? "err" : "quiet" };
}

function flash(btn) {
  if (!btn) return;
  btn.classList.add("flash");
  setTimeout(() => btn.classList.remove("flash"), 250);
}

/* ---------------- formatting ---------------- */

function fmt(s) {
  if (s === null || s === undefined || !isFinite(s)) return "-:--";
  s = Math.max(0, Math.round(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/* A number in fixed-width digit cells, rebuilt only when it changes. The text
 * is always our own formatting (digits, ":", ".", "-"), never track data. */
function setNum(el, text) {
  if (el.dataset.v === text) return;
  el.dataset.v = text;
  el.innerHTML = text.replace(/\d/g, (d) => `<span class="dg">${d}</span>`);
}

/* ================================================================
 * Actions: PANIC, overrides, takeover, the command bar
 * ================================================================ */

/* ---------------- panic: HTTP only, never the socket ---------------- */

async function panic(action, btn) {
  flash(btn);
  try {
    const r = await fetch(`/panic/${action}`, { method: "POST" });
    const data = await r.json();
    say(data.ok ? { hold: "PANIC: holding this track.", cut: "Cut.", stop: "Stopped." }[action]
                : data.error, data.ok ? "" : "err");
  } catch (e) {
    say(`Panic did not reach the server: ${e}`, "err");
  }
}
$("btn-cut").onclick = (e) => panic("cut", e.currentTarget);
$("btn-stop").onclick = (e) => panic("stop", e.currentTarget);
$("btn-panic").onclick = (e) => panic("hold", e.currentTarget);

/* ---------------- overrides: also HTTP, also not the model ---------------- */

async function override(action, arg, btn) {
  flash(btn);
  try {
    const q = arg ? `?arg=${encodeURIComponent(arg)}` : "";
    const r = await fetch(`/override/${action}${q}`, { method: "POST" });
    const data = await r.json();
    say(data.text || data.error || action, data.ok ? "" : "err");
  } catch (e) {
    say(`Override failed: ${e}`, "err");
  }
}
// Locked means Lock was pressed: frozen, and not by a takeover or PANIC,
// which hold the AI too and say so in their own banner.
const lockedByLock = () => !!(state && state.frozen && !state.automation_held);
$("btn-lock").onclick = (e) => override(lockedByLock() ? "resume" : "freeze", "", e.currentTarget);
$("btn-skip").onclick = (e) => override("skip", "", e.currentTarget);
$("btn-redo").onclick = (e) => override("redo", "", e.currentTarget);
$("btn-resume-auto").onclick = (e) => override("resume", "", e.currentTarget);

/* ---------------- takeover: the socket ---------------- */

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  else say("Not connected to djai", "err");
}

DECKS.forEach((d) => {
  $(`take-${d}`).onclick = () => {
    takeover[d] = !takeover[d];
    // Taking a deck holds the AI; handing it back leaves the hold to Resume AI.
    if (takeover[d]) send({ type: "automation", held: true });
    if (state) render();
  };
  $(`play-${d}`).onclick = () => {
    const deck = state && state.decks[d];
    if (deck && deck.title) send({ type: "transport", deck: d, playing: !deck.playing });
  };
  $(`cuept-${d}`).onclick = () => send({ type: "cue_point", deck: d });
  $(`fader-${d}`).oninput = (e) => send({ type: "level", deck: d, gain: +e.target.value });
});

/* ---------------- command bar ---------------- */

/* Requests waiting for the model, oldest first. The socket answers them in
 * order, so each reply is labelled with the request it answers, and news
 * cannot push "Asking the AI" off the line while the model is still thinking. */
const asking = [];
function command(text, label = text) {
  text = text.trim();
  if (!text) return;
  send({ type: "text", text });
  asking.push(label.trim());
  say(`Asking the AI: ${label.trim()}…`, "pending");
}
$("cmd-form").onsubmit = (e) => {
  e.preventDefault();
  command($("cmd").value);
  $("cmd").value = "";
};
document.querySelectorAll(".chip").forEach((c) => {
  c.onclick = () => command(c.dataset.cmd || c.textContent, c.textContent);
});

/* ================================================================
 * Socket and render: state at the 20 Hz feed
 * ================================================================ */

/* ---------------- socket ---------------- */

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => say("Connected", "quiet");
  ws.onclose = () => {
    asking.length = 0;  // their replies went with the socket
    say("Lost the connection to djai. Retrying. PANIC still works.", "err");
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "reply") {
      const asked = asking.shift();
      const to = asked ? `${asked}: ` : "";
      if (msg.parse_failure) say(`${to}not understood (${msg.parse_failure})`, "err");
      else say(`${to}${msg.text || "Done"}`);
      if (asking.length) say(`Asking the AI: ${asking[0]}…`, "pending");
      return;
    }
    if (msg.type === "ack") {
      if (!msg.ok) say(msg.error || msg.text || "Refused", "err");
      return;
    }
    if (msg.type === "library") return;
    state = msg;
    stateAt = performance.now();
    // Trouble takes the line at once; news only when no reply is fresh on it
    // and nothing is waiting on the model. While the AI is held, its "nothing
    // will be cued" warnings repeat the banner, so they stay off the line.
    const held = msg.automation_held || msg.frozen;
    const notes = (msg.notices || []).map(boothNotice)
      .filter((n) => n && !(held && /automation is held|until .?resume/i.test(n.text)));
    const alarm = notes.filter((n) => n.kind === "err").pop();
    const news = notes.pop();
    if (alarm) say(alarm.text, "err");
    else if (news && !asking.length && performance.now() - saidAt > 6000) say(news.text, "quiet");
    render();
  };
}

let wasHeld = false;
function render() {
  // Resuming the AI hands every deck back. Only on the change: a takeover
  // pressed a moment ago is waiting for the feed to say the AI is held.
  const held = state.automation_held || state.frozen;
  if (wasHeld && !held) takeover.a = takeover.b = false;
  wasHeld = held;
  DECKS.forEach(renderDeck);
  renderMixer();
  renderTimeline();
  renderQueue();

  const llm = $("s-llm");
  llm.textContent = state.llm.available ? `Model ${state.llm.model}` : "Model offline";
  llm.classList.toggle("down", !state.llm.available);

  const drift = state.drift_ms[OTHER[state.live_deck]];
  const el = $("s-drift");
  el.textContent = drift === null || drift === undefined ? "Drift --" : `Drift ${drift.toFixed(1)} ms`;
  el.className = "drift" + (drift === null || drift === undefined ? "" : Math.abs(drift) < 10 ? "" : Math.abs(drift) < 30 ? " warn" : " bad");
}

/* ================================================================
 * Deck
 * ================================================================ */

function initials(title) {
  return (title || "").split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
}

function renderDeck(d) {
  const deck = state.decks[d];
  $(`deck-${d}`).classList.toggle("live", !!deck.live && deck.playing);
  $(`title-${d}`).textContent = deck.title || "Empty";
  $(`artist-${d}`).textContent = deck.artist || "";
  setNum($(`bpm-${d}`), deck.title ? deck.bpm.toFixed(1) : "--");
  $(`key-${d}`).textContent = deck.camelot || deck.key || "--";
  // Tempo against the track's own BPM, and the deck's clock and key-lock state.
  const pct = deck.title ? deck.pitch_percent || 0 : null;
  $(`tempo-${d}`).textContent = pct === null ? "" : `${pct >= 0 ? "+" : "−"}${Math.abs(pct).toFixed(1)}%`;
  $(`master-${d}`).classList.toggle("on", !!deck.title && !!deck.master);
  $(`keylock-${d}`).classList.toggle("on", !!deck.title && !!deck.key_lock);
  $(`stretch-${d}`).classList.toggle("on", !!deck.title && !!deck.stretched);
  // On air is the deck the room hears; the glyph carries it without colour.
  const lamp = $(`transport-${d}`);
  const ts = !deck.title ? "empty" : deck.playing ? "playing" : "paused";
  lamp.dataset.state = ts;
  lamp.textContent = ts === "empty" ? "Empty" : ts === "paused" ? "❚❚ Paused" : deck.live ? "▶ On air" : "▶ Playing";
  const left = $(`left-${d}`);
  setNum(left, deck.title ? `−${fmt(deck.remaining_s)}` : "-:--");
  // Red only when the room is about to run out with nothing armed: an armed
  // or running mix is the AI handling it, not trouble.
  const handled = deck.live && ["armed", "mixing"].includes(phase());
  left.classList.toggle("low", deck.playing && deck.remaining_s < 30 && !handled);

  const e = $(`energy-${d}`);
  const lvl = deck.energy_level || 0;
  if (e.dataset.lvl !== String(lvl)) {
    e.dataset.lvl = String(lvl);
    e.innerHTML = `<span class="lbl">Energy ${lvl || "--"}</span>` +
      Array.from({ length: 10 }, (_, i) => `<i class="${i < lvl ? "on" : ""}"></i>`).join("");
  }

  // Artwork once per track; a track without any keeps the tile.
  const art = $(`art-${d}`);
  if (art.dataset.track !== String(deck.track_id)) {
    art.dataset.track = String(deck.track_id);
    art.querySelector(".art-tile").textContent = initials(deck.title) || d.toUpperCase();
    const img = art.querySelector("img");
    img.hidden = true;
    if (deck.track_id) {
      img.onload = () => { img.hidden = false; };
      img.onerror = () => { img.hidden = true; };
      img.src = `/api/artwork/${encodeURIComponent(deck.track_id)}`;
    }
  }

  $(`ctl-${d}`).hidden = !takeover[d];
  $(`take-${d}`).setAttribute("aria-pressed", String(takeover[d]));
  $(`play-${d}`).textContent = deck.playing ? "Pause" : "Play";
  // CUE stops the deck and parks it at its mix-in. On the deck the room is
  // hearing that is one tap from silence, so it is off until the deck is not.
  const cue = $(`cuept-${d}`);
  cue.disabled = !!(deck.live && deck.playing);
  cue.title = cue.disabled ? "Cue is off on the live deck while it plays" : "";
  const fader = $(`fader-${d}`);
  if (document.activeElement !== fader) fader.value = deck.gain;

  if (deck.track_id !== wanted[d]) {
    wanted[d] = deck.track_id;
    waves[d] = null;
    bands[d] = null;
    if (deck.track_id) fetchWave(d);
  }
}

/* Bar 1-8 of the phrase, in the number and the row of cells. */
function drawPhrase(d) {
  const wave = waves[d];
  const bar = wave && state.decks[d].title
    ? WaveMath.phraseBar(wave.downbeats || [], wave.first_downbeat, playheadNow(d)) : 0;
  const box = $(`phrase-${d}`);
  if (box.dataset.bar === String(bar)) return;
  box.dataset.bar = String(bar);
  setNum($(`bar-${d}`), `${bar || "-"}/8`);
  box.querySelectorAll(".cells i").forEach((cell, i) => {
    cell.className = i + 1 === bar ? "on" : i + 1 < bar ? "past" : "";
  });
}

/* ================================================================
 * Mixer
 * ================================================================ */

/* The mixer, as the AI is moving it: EQ and filter knobs, the channel fader,
 * and level meters. Peaks arrive at 20 Hz; the meters fall back at a steady
 * rate between them and hold the highest peak for a moment, like hardware. */
const METER_FLOOR_DB = -36;   // the bottom of the meter
const METER_FALL_DB_S = 24;   // fall-back speed
const METER_HOLD_S = 1.5;     // how long the peak-hold line waits
const meters = {};
/* A CSS variable, written only when it changed: most knobs sit still for
 * minutes, and a style write each frame would still cost a style pass. */
function setVar(el, name, value) {
  if (el[name] === value) return;
  el[name] = value;
  el.style.setProperty(name, value);
}
const toFrac = (peak) => {
  const db = peak > 0 ? 20 * Math.log10(peak) : -Infinity;
  return Math.max(0, Math.min(1, (db - METER_FLOOR_DB) / -METER_FLOOR_DB));
};
function drawMeter(id, peak, now) {
  const m = meters[id] || (meters[id] = { shown: 0, hold: 0, holdAt: 0, at: now });
  const target = toFrac(peak);
  const fallen = m.shown - (METER_FALL_DB_S / -METER_FLOOR_DB) * ((now - m.at) / 1000);
  m.shown = Math.max(target, fallen, 0);
  m.at = now;
  if (m.shown >= m.hold || now - m.holdAt > METER_HOLD_S * 1000) { m.hold = m.shown; m.holdAt = now; }
  const el = $(id);
  setVar(el, "--lvl", m.shown.toFixed(3));
  setVar(el, "--hold", m.hold.toFixed(3));
}

/* A knob's pointer angle: -135 deg is fully left, 0 is the centre detent. EQ
 * gains are linear (1 flat, 0 kill, a little over 1 a boost); the filter runs
 * -1 (low-pass) to 1 (high-pass). */
const EQ_FULL_BOOST = 2;  // +6 dB at the right stop
const eqAngle = (g) => (g <= 1 ? -135 * (1 - Math.max(0, g)) : 135 * Math.min(1, (g - 1) / (EQ_FULL_BOOST - 1)));
function setKnob(id, angle, active) {
  const k = $(id);
  // A knob in the operator's hand is not written by the feed, as with the fader.
  if (document.activeElement !== k) showKnob(k, angle, active);
}
/* Pointer angle, and the lit arc from the centre detent out to it. */
function showKnob(k, angle, active) {
  k.angle = angle;
  setVar(k, "--ang", `${angle.toFixed(1)}deg`);
  setVar(k, "--a0", `${Math.min(0, angle).toFixed(1)}deg`);
  setVar(k, "--aw", `${Math.abs(angle).toFixed(1)}deg`);
  k.classList.toggle("moved", active);
  const now = (angle / 135).toFixed(2);
  if (k.now !== now) { k.now = now; k.setAttribute("aria-valuenow", now); }
}

function drawMixer(now) {
  for (const d of DECKS) {
    const deck = state.decks[d];
    const [low, mid, high] = deck.eq || [1, 1, 1];
    for (const [band, g] of [["low", low], ["mid", mid], ["high", high]]) {
      setKnob(`k-${band}-${d}`, eqAngle(g), Math.abs(g - 1) > 0.02);
    }
    const f = Math.max(-1, Math.min(1, deck.filter || 0));
    setKnob(`k-filter-${d}`, 135 * f, Math.abs(f) > 0.02);
    setVar($(`vf-${d}`), "--g", Math.max(0, Math.min(1, deck.gain)).toFixed(3));
    drawMeter(`meter-${d}`, deck.level || 0, now);
  }
  drawMeter("meter-m", state.engine.peak || 0, now);
  $("limit").classList.toggle("on", (state.engine.limiter_gain ?? 1) < 0.995);
}

/* ---------------- hands on: the mixer under a takeover ---------------- */

/* The mixer always shows the AI's moves. A channel's knobs and fader become
 * operable when its deck is taken over, the crossfader when either is, so a
 * stray touch never holds the AI mid-set. Every drag is the value at grab
 * plus the pointer's travel since (DragMath), never the cursor's position:
 * a control must not jump when it is touched. */
const KNOB_SWEEP_PX = 200;  // pointer travel, up or down, for a knob's full sweep

function dragControl(el, opts) {
  el.addEventListener("pointerdown", (e) => {
    if (el.disabled || el.getAttribute("aria-disabled") === "true") return;
    e.preventDefault();  // no native jump to the cursor
    el.focus();
    try { el.setPointerCapture(e.pointerId); } catch (_) { /* pointer already gone */ }
    const rect = opts.sweepPx ? { width: opts.sweepPx, height: opts.sweepPx } : el.getBoundingClientRect();
    const grab = Object.assign({ grabValue: opts.read(), originX: e.clientX, originY: e.clientY, rect }, opts);
    const move = (ev) => opts.write(DragMath.valueFromDrag(Object.assign(grab, { clientX: ev.clientX, clientY: ev.clientY })));
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  });
}

/* Knob position -1..1 to what the server takes: EQ as a linear gain (the
 * inverse of eqAngle), the filter as its position. */
function sendKnob(d, band, p) {
  if (band === "filter") send({ type: "filter", deck: d, position: p });
  else send({ type: "eq", deck: d, [band]: p <= 0 ? 1 + p : 1 + p * (EQ_FULL_BOOST - 1) });
}

DECKS.forEach((d) => {
  const fader = $(`fader-${d}`);
  dragControl(fader, {
    vertical: true, min: 0, max: 1, step: 0.01,
    read: () => +fader.value,
    write: (v) => { fader.value = v; send({ type: "level", deck: d, gain: v }); },
  });
  for (const k of document.querySelectorAll(`.strip[data-deck="${d}"] .knob`)) {
    const band = k.dataset.band;
    const turn = (p) => {
      p = Math.max(-1, Math.min(1, Math.round(p * 100) / 100));
      showKnob(k, 135 * p, Math.abs(p) > 0.02);
      sendKnob(d, band, p);
    };
    dragControl(k, { vertical: true, min: -1, max: 1, step: 0.01, sweepPx: KNOB_SWEEP_PX, thumb: 0,
                     read: () => (k.angle || 0) / 135, write: turn });
    k.onkeydown = (e) => {
      if (k.getAttribute("aria-disabled") === "true") return;
      const p = (k.angle || 0) / 135;
      const to = { ArrowUp: p + 0.05, ArrowRight: p + 0.05, ArrowDown: p - 0.05, ArrowLeft: p - 0.05,
                   Home: -1, End: 1, Delete: 0, Backspace: 0 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      turn(to);
    };
    // Back to the centre detent, as a double-click resets a knob on most decks.
    k.ondblclick = () => { if (k.getAttribute("aria-disabled") !== "true") turn(0); };
  }
});

const xfader = $("xfader");
xfader.oninput = () => send({ type: "crossfader", x: +xfader.value });
dragControl(xfader, {
  vertical: false, min: 0, max: 1, step: 0.005,
  read: () => +xfader.value,
  write: (v) => { xfader.value = v; send({ type: "crossfader", x: v }); },
});

/* Which controls are live, at the feed rate; the DOM is touched on a change only. */
function renderMixer() {
  for (const d of DECKS) {
    const on = takeover[d];
    const strip = document.querySelector(`.strip[data-deck="${d}"]`);
    if (strip.dataset.on === String(on)) continue;
    strip.dataset.on = String(on);
    strip.classList.toggle("hands-on", on);
    $(`mode-${d}`).textContent = on ? "Manual" : "AI";
    $(`fader-${d}`).disabled = !on;
    for (const k of strip.querySelectorAll(".knob")) {
      k.setAttribute("aria-disabled", String(!on));
      if (on) k.setAttribute("tabindex", "0");
      else { k.removeAttribute("tabindex"); if (document.activeElement === k) k.blur(); }
    }
  }
  const on = takeover.a || takeover.b;
  $("xf-row").classList.toggle("hands-on", on);
  xfader.disabled = !on;
  // The two channel levels, read back through the equal-power law.
  if (document.activeElement !== xfader) xfader.value = DragMath.crossfaderFromGains(state.decks.a.gain, state.decks.b.gain);
}

/* ================================================================
 * Waveform
 * ================================================================ */

/* ---------------- waveform zoom: one zoom for both decks ---------------- */

const BAR_STEPS = [4, 8, 16, 32, 64];
let zoomI = 2;
function setZoom(i) {
  zoomI = Math.max(0, Math.min(BAR_STEPS.length - 1, i));
  $("zoom-lbl").textContent = `${BAR_STEPS[zoomI]} bars`;
}
$("zoom-in").onclick = () => setZoom(zoomI - 1);
$("zoom-out").onclick = () => setZoom(zoomI + 1);

/* ---------------- waveform data ---------------- */

async function fetchWave(d) {
  try {
    const data = await (await fetch(`/api/waveform/${d}`)).json();
    if (data.track_id !== wanted[d]) return;
    waves[d] = data;
    bands[d] = { loaded: {}, pending: {} };
    fetchBands(d, "overview");
  } catch (e) {
    say(`Waveform ${d.toUpperCase()} failed to load: ${e}`, "err");
  }
}

/* Coloured bands: one fetch per detail level, on demand. Each is three rows of
 * uint8 peaks -- low, mid, high -- `points` long. */
async function fetchBands(d, key) {
  const b = bands[d];
  if (!b || b.loaded[key] || b.pending[key]) return;
  b.pending[key] = true;
  try {
    const r = await fetch(`/api/waveform/${d}/bands/${key}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = new Uint8Array(await r.arrayBuffer());
    const pps = parseFloat(r.headers.get("X-Points-Per-Second"));
    const n = parseInt(r.headers.get("X-Points"), 10);
    if (bands[d] === b) b.loaded[key] = { data, pps, n };
  } catch (e) {
    say(`Waveform ${d.toUpperCase()} detail failed: ${e}`, "err");
  } finally {
    b.pending[key] = false;
  }
}

/* The coarsest level with a point per pixel; fetched the first time a zoom
 * needs it, and the closest loaded one drawn until then. */
function pickBands(d, pixelsPerSecond) {
  const b = bands[d], wave = waves[d];
  if (!b || !wave || !wave.bands) return null;
  const options = [{ key: "overview", points_per_second: (wave.bands.overview_points || 1) / (wave.duration_s || 1) }]
    .concat((wave.bands.levels || []).map((lv) => ({ key: String(lv.level), points_per_second: lv.points_per_second })));
  const want = options[WaveMath.levelFor(pixelsPerSecond, options)];
  if (b.loaded[want.key]) return b.loaded[want.key];
  fetchBands(d, want.key);
  let best = null;
  for (const o of options) {
    const got = b.loaded[o.key];
    if (got && (!best || Math.abs(got.pps - pixelsPerSecond) < Math.abs(best.pps - pixelsPerSecond))) best = got;
  }
  return best;
}

/* ---------------- drawing: every frame ---------------- */

function fitCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return dpr;
}

/* The playhead, interpolated from the last feed frame so a 20 Hz feed still
 * scrolls smoothly at 60 fps. */
function playheadNow(d) {
  const deck = state.decks[d], wave = waves[d];
  let t = deck.position_s;
  if (deck.playing && stateAt) t += sinceFeed() * (deck.rate || 1);
  return wave ? Math.min(t, wave.duration_s || t) : t;
}

const PLAYHEAD_AT = 0.3;
const BAND_SCALE = [1.0, 0.72, 0.44];  // low, mid, high: of the half-height
let colLo = new Int32Array(0), colHi = new Int32Array(0);  // per-column point range, reused  // of the width: more of what is coming than what has gone

function drawWave(d) {
  const c = $(`wave-${d}`);
  const dpr = fitCanvas(c);
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const wave = waves[d];
  if (!wave) return;

  // The same number of beats on both decks, so a matched pair's grids line up.
  const span = BAR_STEPS[zoomI] * WaveMath.barSeconds(wave.bpm);
  const ph = playheadNow(d);
  const view = [ph - span * PLAYHEAD_AT, ph + span * (1 - PLAYHEAD_AT)];
  const X = (t) => WaveMath.x(t, view, W);
  const mid = H / 2, half = H * 0.46;
  const xp = X(ph);

  // Bands, warm low under cool high, each a little shorter so all three
  // show. Each column's point range is found once and reused by all three.
  const src = pickBands(d, W / span);
  if (src) {
    if (colLo.length < W) { colLo = new Int32Array(W); colHi = new Int32Array(W); }
    for (let col = 0; col < W; col++) {
      const [p0, p1] = WaveMath.bucket(col, view, W, src.pps);
      colLo[col] = Math.max(0, p0);
      colHi[col] = Math.min(src.n, p1);
    }
    for (let band = 0; band < 3; band++) {
      const rowAt = src.n * band, k = (half * BAND_SCALE[band]) / 255;
      g.fillStyle = BAND[band];
      g.beginPath();
      for (let col = 0; col < W; col++) {
        let peak = 0;
        for (let p = colLo[col], hi = colHi[col]; p < hi; p++) { const v = src.data[rowAt + p]; if (v > peak) peak = v; }
        if (peak) { const h = peak * k; g.rect(col, mid - h, 1, 2 * h); }
      }
      g.fill();
    }
    // Already played: dimmed, so what is coming reads brightest.
    g.fillStyle = "rgba(0,0,0,0.5)";
    g.fillRect(0, 0, Math.max(0, xp), H);
  }

  // Grid: beat ticks at both edges when there is room, downbeats full height,
  // then 8-bar phrases on top with their bar number.
  const lines = (times, style, width, segs) => {
    const [i0, i1] = WaveMath.inView(times, view);
    g.strokeStyle = style;
    g.lineWidth = width * dpr;
    g.beginPath();
    for (let i = i0; i < i1; i++) {
      const x = X(times[i]);
      for (const [y0, y1] of segs) { g.moveTo(x, y0); g.lineTo(x, y1); }
    }
    g.stroke();
    return [i0, i1];
  };
  if (W / (span / (60 / wave.bpm)) >= 6 * dpr) {
    lines(wave.beats || [], "rgba(255,255,255,0.4)", 1, [[0, H * 0.1], [H * 0.9, H]]);
  }
  lines(wave.downbeats || [], "rgba(255,255,255,0.4)", 1, [[0, H]]);
  const phrases = wave.phrases || [];
  const [q0, q1] = lines(phrases, "#fff", 2, [[0, H]]);
  // Labels are sized from the mono face's fixed advance, not measured: a
  // font set and a measure per label cost more than the bands themselves.
  g.textBaseline = "top";
  if (q1 > q0) g.font = monoFont(11, dpr);
  for (let i = q0; i < q1; i++) {
    const x = X(phrases[i]), label = String(i * 8 + 1);
    g.fillStyle = "#fff";
    g.fillRect(x, 0, (label.length * MONO_ADVANCE * 11 + 6) * dpr, 14 * dpr);
    g.fillStyle = "#000";
    g.fillText(label, x + 3 * dpr, 2 * dpr);
  }

  // Drops, where the analysis found one: a flag at the foot of the view.
  let dropFont = false;
  for (const s of wave.sections || []) {
    if (s.label !== "drop") continue;
    const x = X(s.start_s);
    if (x < -60 * dpr || x > W) continue;
    if (!dropFont) { g.font = monoFont(12, dpr); g.textBaseline = "bottom"; dropFont = true; }
    g.fillStyle = "#fff";
    g.fillRect(x, H - 16 * dpr, (4 * MONO_ADVANCE * 12 + 8) * dpr, 16 * dpr);
    g.fillStyle = "#000";
    g.fillText("DROP", x + 4 * dpr, H - 2 * dpr);
  }

  // Where the AI's armed mix starts, on the live deck, in the AI colour.
  const at = mixStartAt(d, ph);
  if (at !== null) {
    const x = X(at);
    if (x >= 0 && x <= W) {
      g.strokeStyle = AI_C;
      g.lineWidth = 3 * dpr;
      g.setLineDash([8 * dpr, 5 * dpr]);
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
      g.setLineDash([]);
      g.font = monoFont(12, dpr);
      g.textBaseline = "top";
      g.fillStyle = AI_C;
      g.fillRect(x, 18 * dpr, (6 * MONO_ADVANCE * 12 + 8) * dpr, 18 * dpr);
      g.fillStyle = "#000";
      g.fillText("AI MIX", x + 4 * dpr, 21 * dpr);
    }
  }

  // Playhead: a white line with notches top and bottom.
  g.fillStyle = "#fff";
  g.fillRect(xp - 1.5 * dpr, 0, 3 * dpr, H);
  g.beginPath();
  g.moveTo(xp - 6 * dpr, 0); g.lineTo(xp + 6 * dpr, 0); g.lineTo(xp, 7 * dpr); g.closePath();
  g.moveTo(xp - 6 * dpr, H); g.lineTo(xp + 6 * dpr, H); g.lineTo(xp, H - 7 * dpr); g.closePath();
  g.fill();

  // Time to go, in the corner where the eye lands after the playhead.
  const deck = state.decks[d];
  const txt = `−${fmt(deck.remaining_s - (deck.playing ? sinceFeed() : 0))}`;
  g.font = monoFont(16, dpr);
  g.textBaseline = "top";
  const tw = txt.length * MONO_ADVANCE * 16 * dpr;
  g.fillStyle = "rgba(0,0,0,0.8)";
  g.fillRect(W - tw - 12 * dpr, 4 * dpr, tw + 8 * dpr, 20 * dpr);
  g.fillStyle = "#fff";
  g.fillText(txt, W - tw - 8 * dpr, 6 * dpr);
}

/* Where the AI's armed mix starts, in the live track's own seconds. */
function mixStartAt(d, ph) {
  if (state.timeline.starts_in_s === null || d !== state.live_deck) return null;
  return ph + Math.max(0, state.timeline.starts_in_s - sinceFeed()) * (state.decks[d].rate || 1);
}

/* The whole track under the zoomed view: sections on top, a quiet outline of
 * the track, the AI's mix-in and mix-out points, and what has already played.
 * The still parts are painted once per track and canvas size into an
 * offscreen canvas; a frame copies it and adds only what moves. */
const SECTION_FILL = { drop: 1, build: 0.55 };  // of the deck colour; the rest stay grey
const ovStill = { a: null, b: null };

/* A mix point: a line, labelled right of it, or left of it near the end. */
function ovMark(g, x, colour, label, W, H, lane, dpr) {
  g.fillStyle = colour;
  g.fillRect(x - dpr, lane, 2 * dpr, H - lane);
  g.font = `800 ${13 * dpr}px "Big Shoulders", sans-serif`;
  g.textBaseline = "bottom";
  const w = g.measureText(label).width;
  g.fillText(label, x + 3 * dpr + w <= W ? x + 3 * dpr : x - 3 * dpr - w, H - dpr);
}

function paintOverviewStill(g, d, wave, src, W, H, dpr) {
  const view = [0, wave.duration_s];
  const X = (t) => WaveMath.x(t, view, W);
  const lane = Math.round(14 * dpr);

  // Sections, labelled where the block is wide enough to read.
  g.font = `700 ${12 * dpr}px "Atkinson Next", sans-serif`;
  g.textBaseline = "middle";
  for (const s of wave.sections || []) {
    const x0 = X(s.start_s), x1 = X(s.end_s);
    const k = SECTION_FILL[s.label];
    g.globalAlpha = k || 1;
    g.fillStyle = k ? COLOUR[d] : "#262626";
    g.fillRect(x0, 0, Math.max(1, x1 - x0 - dpr), lane);
    g.globalAlpha = 1;
    const name = s.label[0].toUpperCase() + s.label.slice(1);
    if (x1 - x0 > g.measureText(name).width + 8 * dpr) {
      g.fillStyle = k ? "#000" : "#c4c4c4";
      g.fillText(name, x0 + 4 * dpr, lane / 2 + dpr);
    }
  }

  // The track's outline, from the overview band level.
  if (src) {
    const mid = lane + (H - lane) / 2, half = (H - lane) / 2 - dpr;
    g.fillStyle = "rgba(210,210,210,0.55)";
    g.beginPath();
    for (let col = 0; col < W; col++) {
      const [p0, p1] = WaveMath.bucket(col, view, W, src.pps);
      let peak = 0;
      for (let band = 0; band < 3; band++) {
        const row = src.n * band;
        for (let p = Math.max(0, p0); p < Math.min(src.n, p1); p++) peak = Math.max(peak, src.data[row + p]);
      }
      if (peak) { const h = (peak / 255) * half; g.rect(col, mid - h, 1, 2 * h); }
    }
    g.fill();
  }

  // The AI's mix points, in and out, in white.
  for (const [t, label] of [[wave.mix_in, "In"], [wave.mix_out, "Out"]]) {
    if (t !== null && t !== undefined) ovMark(g, X(t), "#fff", label, W, H, lane, dpr);
  }
}

function drawOverview(d) {
  const c = $(`ov-${d}`);
  const dpr = fitCanvas(c);
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const wave = waves[d];
  if (!wave || !wave.duration_s) return;
  const src = bands[d] && bands[d].loaded.overview;
  const key = `${wave.track_id} ${W}x${H} ${src ? 1 : 0}`;
  if (!ovStill[d] || ovStill[d].key !== key) {
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    paintOverviewStill(off.getContext("2d"), d, wave, src, W, H, dpr);
    ovStill[d] = { key, off };
  }
  g.drawImage(ovStill[d].off, 0, 0);

  // Already played: dimmed, so the time left reads as the bright part.
  const X = (t) => WaveMath.x(t, [0, wave.duration_s], W);
  const ph = playheadNow(d), xp = X(ph);
  g.fillStyle = "rgba(0,0,0,0.6)";
  g.fillRect(0, 0, xp, H);

  // An armed mix start, in the AI colour.
  const at = mixStartAt(d, ph);
  if (at !== null) ovMark(g, X(at), AI_C, "AI mix", W, H, Math.round(14 * dpr), dpr);

  g.fillStyle = "#fff";
  g.fillRect(xp - dpr, 0, 2 * dpr, H);
}

/* ================================================================
 * CueQueue: up next, the AI plan, the library
 * ================================================================ */

/* ---------------- library: always on screen ---------------- */

/* Drag a queue row to reorder it, or a plan / library row onto the queue to
 * pin it next. Native drag and drop: mouse and trackpad. */
function dropOn(el, to) {
  el.ondragover = (e) => { e.preventDefault(); el.classList.add("over"); };
  el.ondragleave = () => el.classList.remove("over");
  el.ondrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.classList.remove("over");
    const what = JSON.parse(e.dataTransfer.getData("text/plain") || "{}");
    const n = (state && state.cue_queue.length) || 0;
    if (what.from) override("queue", `move ${what.from} ${Math.min(to || n, n)}`);
    else if (what.track) override("cue", `${what.track} next`);
  };
}
dropOn($("queue-list"), 0);

function row(list, title, meta, drag) {
  const li = document.createElement("li");
  li.draggable = true;
  li.ondragstart = (e) => e.dataTransfer.setData("text/plain", JSON.stringify(drag));
  const t = document.createElement("span");
  t.className = "t";
  t.textContent = title;
  li.appendChild(t);
  if (meta) {
    const m = document.createElement("span");
    m.className = "m";
    m.textContent = meta;
    li.appendChild(m);
  }
  list.appendChild(li);
  return li;
}

function empty(list, text) {
  const li = document.createElement("li");
  li.className = "empty";
  li.textContent = text;
  list.appendChild(li);
}

let queueKey = "";
function renderQueue() {
  const q = state.cue_queue || [];
  // The next few of the AI's plan: enough to see where it is heading.
  const plan = state.plan ? [...new Set(state.plan.near.concat(state.plan.mid))].slice(0, 4) : [];
  // Rebuilt only when it changed, so a 20 Hz feed never yanks a row mid-drag.
  const key = JSON.stringify([q.map((e) => [e.title, e.status]), plan]);
  if (key === queueKey) return;
  queueKey = key;

  const ql = $("queue-list");
  ql.replaceChildren();
  q.forEach((e, i) => {
    const li = row(ql, e.title, e.status === "needs_bridge" ? "Needs a bridge" : "", { from: i + 1 });
    dropOn(li, i + 1);
  });
  if (!q.length) empty(ql, "Drag a track here to play it next");

  const pl = $("plan-list");
  pl.replaceChildren();
  plan.forEach((title) => row(pl, title, "", { track: title }));
  if (!plan.length) empty(pl, "The AI has no plan yet");
}

function renderLibrary() {
  const needle = $("lib-filter").value.trim().toLowerCase();
  const list = $("lib-rows");
  list.replaceChildren();
  const hits = library
    .filter((t) => !needle || `${t.title} ${t.artist || ""}`.toLowerCase().includes(needle))
    .slice(0, 80);
  hits.forEach((t) => {
    // Track (title over artist), BPM, key, Queue: the browser's columns.
    const li = row(list, t.title, "", { track: t.track_id });
    if (t.artist) {
      const a = document.createElement("span");
      a.className = "a";
      a.textContent = t.artist;
      li.querySelector(".t").appendChild(a);
    }
    for (const [cls, text] of [["c bpm", t.bpm.toFixed(1)], ["c key", t.camelot || "--"]]) {
      const c = document.createElement("span");
      c.className = cls;
      c.textContent = text;
      li.appendChild(c);
    }
    const b = document.createElement("button");
    b.className = "btn small";
    b.textContent = "Queue";
    b.onclick = () => override("cue", `${t.track_id} next`, b);
    li.appendChild(b);
  });
  if (!hits.length) empty(list, needle ? "No track matches" : "The library is empty");
}
$("lib-filter").oninput = renderLibrary;

async function loadLibrary() {
  try {
    library = (await (await fetch("/api/library")).json()).tracks || [];
    renderLibrary();
  } catch (e) {
    say(`Library failed to load: ${e}`, "err");
  }
}

/* ================================================================
 * SetPanel: the AI's next move
 * ================================================================ */

const STYLE_NAME = { bass_swap: "EQ swap", lp_blend: "Low-pass blend", auto: "" };
// Engine names carry build tags ("gen_filter_blend+preview"); the booth gets the move.
const styleName = (raw) => {
  const s = (raw || "").replace(/^gen_/, "").replace(/\+.*$/, "");
  return s in STYLE_NAME ? STYLE_NAME[s] : s ? s[0].toUpperCase() + s.slice(1).replace(/_/g, " ") : "";
};

/* Where the AI is with the next mix: idle, cued, armed (counting down) or
 * mixing. Everything here is read from the feed. */
function phase() {
  if (state.transition.active) return "mixing";
  if (state.timeline.starts_in_s !== null) return "armed";
  return state.timeline.next ? "cued" : "idle";
}
const ARM_STEPS = ["idle", "cued", "armed", "mixing"];

const barSeconds = () => 240 / (state.master_bpm || 120);
const sinceFeed = () => (performance.now() - stateAt) / 1000;

function renderTimeline() {
  const t = state.timeline, tr = state.transition, p = phase();
  const live = state.live_deck, other = OTHER[live];
  const box = $("timeline");
  box.classList.toggle("mixing", p === "mixing");
  box.style.setProperty("--next-c", COLOUR[other]);

  const nxt = p === "mixing" ? state.decks[tr.to_deck || other] : t.next;
  $("next-title").textContent = nxt && nxt.title ? nxt.title : "Picking the next track";
  $("next-meta").textContent = nxt && nxt.title
    ? [nxt.artist, `${(+nxt.bpm).toFixed(1)} BPM`, nxt.camelot, nxt.energy_level ? `energy ${nxt.energy_level}` : ""]
        .filter(Boolean).join(", ")
    : "";
  $("technique").textContent = p === "armed" || p === "mixing"
    ? styleName(t.technique || (p === "armed" ? tr.planned_style : tr.style)) : "";
  const held = state.automation_held || state.frozen;
  $("when-sub").textContent = held ? "AI held: no new mix until you resume"
    : p === "armed" ? `Mix starts in ${Math.ceil(t.starts_in_s / barSeconds())} bars, blends over ${t.bars} bars`
    : p === "mixing" ? `Mixing into deck ${(tr.to_deck || other).toUpperCase()}`
    : p === "cued" ? "Waiting for the right phrase"
    : "Time left on the live track";

  const banner = $("held");
  banner.hidden = !held;
  box.classList.toggle("is-held", !!held);
  banner.classList.toggle("panic-held", !!state.panic);
  // Holding the AI never stops the music; the banner says so.
  $("held-text").textContent = state.panic
    ? "PANIC: held"
    : "AI held · the decks play on";
  document.body.classList.toggle("panicking", !!state.panic);

  // Who is driving: PANIC, the operator (a takeover), Lock, or the AI.
  const who = state.panic ? "panic" : state.automation_held ? "manual" : state.frozen ? "locked" : "auto";
  const lamp = $("ai-lamp");
  if (lamp.dataset.state !== who) {
    lamp.dataset.state = who;
    lamp.textContent = { panic: "PANIC · AI held", manual: "Manual · AI held", locked: "Locked · AI held", auto: "AI driving" }[who];
    box.dataset.who = who;
  }
  // How far the next mix has got: planning, cued, armed, mixing.
  const steps = $("arm-steps");
  if (steps.dataset.p !== p) {
    steps.dataset.p = p;
    const at = ARM_STEPS.indexOf(p);
    [...steps.children].forEach((li, i) => {
      li.className = i === at ? "on" : i < at ? "done" : "";
      if (i === at) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });
  }
  // The set's phase, from the phases the server offers.
  const sp = tr.set_phase || "auto", phases = tr.set_phases || [];
  const rail = $("set-phase");
  if (rail.dataset.key !== `${phases.join()}|${sp}`) {
    rail.dataset.key = `${phases.join()}|${sp}`;
    rail.replaceChildren(...phases.map((name) => {
      const li = document.createElement("li");
      li.textContent = name;
      if (name === sp) { li.className = "on"; li.setAttribute("aria-current", "step"); }
      return li;
    }));
  }
  // Why the AI is heading where it is.
  const plan = state.plan;
  const why = plan ? [plan.persona && plan.persona !== "default" ? plan.persona : "", plan.reason].filter(Boolean).join(" · ") : "";
  $("ai-why").textContent = why ? `AI plan: ${why}` : "";
  const lock = $("btn-lock");
  lock.setAttribute("aria-pressed", String(lockedByLock()));
  lock.textContent = lockedByLock() ? "Locked" : "Lock track";
}

/* The crossfade ribbon and the countdown, interpolated between feed frames so
 * the countdown never sticks and the blend window slides in smoothly. */
function drawTimeline() {
  const t = state.timeline, tr = state.transition, p = phase();
  const bar = barSeconds();
  let startBars = Infinity, blendBars = 0, count = null;
  if (p === "armed") {
    const s = Math.max(0, t.starts_in_s - sinceFeed());
    startBars = s / bar;
    blendBars = t.bars || 16;
    count = s;
  } else if (p === "mixing") {
    const elapsed = Math.min(tr.total_s, tr.elapsed_s + sinceFeed());
    startBars = -elapsed / bar;
    blendBars = tr.total_s / bar;
    count = tr.total_s - elapsed;
  } else {
    count = state.decks[state.live_deck].remaining_s;
  }
  setNum($("count"), fmt(count));
  // The unit the plan works in: bars to the mix, then bar n of the blend.
  const ahead = Math.ceil(startBars), total = Math.round(blendBars);
  const bt = p === "armed" ? `In ${ahead} bar${ahead === 1 ? "" : "s"}`
    : p === "mixing" ? `Bar ${Math.min(total, Math.floor(-startBars) + 1)} of ${total}` : "";
  const barsTo = $("bars-to");
  if (barsTo.dataset.v !== bt) { barsTo.dataset.v = bt; barsTo.textContent = bt; }

  // Bars across the ribbon: at least 32, and enough to show the whole blend.
  const reach = isFinite(startBars) ? Math.max(0, startBars) + blendBars : 0;
  const W = Math.max(32, Math.ceil(reach / 8) * 8 + 8);
  const ribbon = $("ribbon");
  ribbon.style.setProperty("--out-c", COLOUR[state.live_deck]);
  ribbon.style.setProperty("--in-c", COLOUR[OTHER[state.live_deck]]);
  ribbon.style.setProperty("--bar-w", `${100 / W}%`);
  ribbon.style.setProperty("--phrase-w", `${800 / W}%`);
  if (!isFinite(startBars)) {
    $("lane-out").style.clipPath = "none";
    $("lane-in").style.clipPath = "inset(0 0 0 100%)";
    return;
  }
  const S = (100 * startBars) / W, E = (100 * (startBars + blendBars)) / W;
  $("lane-out").style.clipPath = `polygon(0% 0%, ${S}% 0%, ${E}% 100%, 0% 100%)`;
  $("lane-in").style.clipPath = `polygon(${S}% 100%, ${E}% 0%, 100% 0%, 100% 100%)`;
}

/* ================================================================
 * Frame loop
 * ================================================================ */

/* Frame timing, measured by the page and reported every five seconds; the
 * server logs it, which is how "smooth at 60 fps" is checked on the night. */
const frames = { intervals: [], draws: [], last: 0, sentAt: 0 };
const pct = (v, q) => (v.length ? v.slice().sort((a, b) => a - b)[Math.min(v.length - 1, Math.floor(q * v.length))] : 0);
window.djaiFrameStats = () => {
  const iv = frames.intervals, p50 = pct(iv, 0.5);
  return {
    fps: p50 ? 1000 / p50 : 0, p50_ms: p50, p95_ms: pct(iv, 0.95), p99_ms: pct(iv, 0.99),
    max_ms: iv.length ? Math.max(...iv) : 0, draw_p95_ms: pct(frames.draws, 0.95), frames: iv.length,
    decks_playing: state ? DECKS.filter((d) => state.decks[d].playing).length : 0,
  };
};

function frameLoop(now) {
  // Booked first: one bad frame must not end the loop for the rest of the set.
  requestAnimationFrame(frameLoop);
  if (state) {
    const t0 = performance.now();
    for (const fn of [() => drawWave("a"), () => drawWave("b"), () => drawOverview("a"),
                      () => drawOverview("b"), () => drawPhrase("a"), () => drawPhrase("b"), drawTimeline,
                      () => drawMixer(now)]) {
      try { fn(); } catch (e) { console.error(e); }
    }
    frames.draws.push(performance.now() - t0);
    if (frames.draws.length > 600) frames.draws.shift();
  }
  if (frames.last) {
    frames.intervals.push(now - frames.last);
    if (frames.intervals.length > 600) frames.intervals.shift();
  }
  frames.last = now;
  if (now - frames.sentAt > 5000 && frames.intervals.length >= 60 && ws && ws.readyState === WebSocket.OPEN) {
    frames.sentAt = now;
    ws.send(JSON.stringify(Object.assign({ type: "frame_stats" }, window.djaiFrameStats())));
  }
}
requestAnimationFrame(frameLoop);

connect();
loadLibrary();
