/* djai booth screen. Vanilla JS + Canvas, no build step, no framework.
 *
 * Three channels, deliberately separate:
 *   - plain HTTP POSTs for PANIC / CUT / STOP
 *   - plain HTTP POSTs for the overrides (lock, skip, redo, resume, queue)
 *   - a WebSocket carrying 20 Hz state, chat, the takeover gestures, and
 *     every deck and mixer control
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
const OTHER = { a: "b", b: "a" };

let state = null;
let ws = null;
let stateAt = 0;        // when the last state frame arrived, on this page's clock
let saidAt = 0;         // when the status line last showed a reply
const waves = { a: null, b: null };   // waveform payload per deck
const wanted = { a: null, b: null };  // track_id the payload belongs to
const bands = { a: null, b: null };   // coloured band levels per deck
const takeover = { a: false, b: false };
// A drag on the zoomed waveform: how far the hand has pulled the track, in
// seconds, and once let go, the seek in flight (djai: drag to seek).
const scrub = { a: null, b: null };
// The live stems, in the order the feed carries their levels (djai.stems.PARTS).
const STEMS = ["vocals", "melody", "bass", "drums"];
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

/* Taking a deck holds the AI; handing it back leaves the hold to Resume AI.
 * A hand on any of a deck's controls takes it over the same way. */
function takeOver(d) {
  if (takeover[d]) return;
  takeover[d] = true;
  send({ type: "automation", held: true });
  if (state) render();
}
DECKS.forEach((d) => {
  $(`take-${d}`).onclick = () => {
    if (takeover[d]) { takeover[d] = false; if (state) render(); } else takeOver(d);
  };
  $(`play-${d}`).onclick = () => {
    const deck = state && state.decks[d];
    if (!deck || !deck.title) return;
    takeOver(d);
    send({ type: "transport", deck: d, playing: !deck.playing });
  };
  // CDJ CUE: paused, it sets the cue point here; playing, it goes back there and stops.
  $(`cuept-${d}`).onclick = () => { takeOver(d); send({ type: "cue", deck: d }); };
  // Beat jumps, and the needle search: a click on the overview strip goes to
  // that bar. Both are beat jumps on the server, so the deck keeps its grid.
  document.querySelectorAll(`#deck-${d} .jump`).forEach((b) => {
    b.onclick = () => {
      const deck = state && state.decks[d];
      if (!deck || deck.move_off) return;
      takeOver(d);
      send({ type: "perform", deck: d, op: "jump", value: Number(b.dataset.bars) });
    };
  });
  $(`ov-${d}`).onclick = (e) => {
    const deck = state && state.decks[d], wave = waves[d];
    if (!deck || !wave || !wave.duration_s) return;
    if (deck.move_off) { say(`Deck ${d.toUpperCase()}: ${deck.move_off}`, "err"); return; }
    const r = e.currentTarget.getBoundingClientRect();
    takeOver(d);
    send({ type: "perform", deck: d, op: "seek", value: ((e.clientX - r.left) / r.width) * wave.duration_s });
  };
  // Drag to seek: pull the zoomed waveform, let go, and the deck goes to the
  // bar under the playhead line. Dragging left goes forward, as the track
  // scrolls; right goes back, like pulling a record. A label beside the
  // playhead says where letting go will land (scrubReadout). The audio does
  // not follow the hand: one seek, on release.
  const wc = $(`wave-${d}`);
  wc.addEventListener("pointerdown", (e) => {
    const deck = state && state.decks[d], wave = waves[d];
    if (e.button !== 0 || !deck || !wave || !wave.duration_s) return;
    if (deck.move_off) { say(`Deck ${d.toUpperCase()}: ${deck.move_off}`, "err"); return; }
    const bar = WaveMath.barSeconds(wave.bpm);
    const perPx = (BAR_STEPS[zoomI] * bar) / wc.getBoundingClientRect().width;
    const x0 = e.clientX;
    let moved = false;
    wc.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const dx = ev.clientX - x0;
      if (!moved && Math.abs(dx) < 4) return;
      if (!moved) { moved = true; takeOver(d); }
      scrub[d] = { offset: -dx * perPx };
    };
    const up = () => {
      wc.removeEventListener("pointermove", move);
      wc.removeEventListener("pointerup", up);
      wc.removeEventListener("pointercancel", up);
      const s = scrub[d];
      if (!moved || !s || s.sent) return;
      // Under half a bar is the bar it is on: nothing to send.
      if (Math.abs(s.offset) < bar / 2) { scrub[d] = null; return; }
      const target = playheadNow(d);
      Object.assign(s, { sent: performance.now(), from: state.decks[d].position_s });
      send({ type: "perform", deck: d, op: "seek", value: target });
    };
    wc.addEventListener("pointermove", move);
    wc.addEventListener("pointerup", up);
    wc.addEventListener("pointercancel", up);
  });
  // A stem pad flips its part; the feed, not the click, decides how it shows.
  STEMS.forEach((part, k) => {
    $(`stem-${part}-${d}`).onclick = () => {
      const deck = state && state.decks[d];
      if (!deck || deck.stems_off) return;
      takeOver(d);
      send({ type: "stems", deck: d, part, level: deck.stems[k] > 0 ? 0 : 1 });
    };
  });
});

/* ---------------- the mixer: hands on, through the socket ---------------- */

/* Each control is an <input type="range"> laid invisibly over its drawing, so
 * value, step, the arrow keys, focus and `disabled` come with it. A drag is
 * the grab value plus the pointer's travel (DragMath), never the cursor's
 * position, so a handle does not jump when it is touched. */
const SEND_MS = 33;          // at most ~30 sends a second per control while it moves
const ECHO_MS = 600;         // the feed's echo trails a move; it must not yank the handle back
const KNOB_TRAVEL_PX = 180;  // a vertical drag this long turns a knob stop to stop
const EQ_FULL_BOOST = 2;     // +6 dB at the right stop
// EQ knobs run -1..1 with the detent at 0; the engine's band gain is 1 flat, 0 kill.
const eqGain = (p) => +(p <= 0 ? 1 + p : 1 + p * (EQ_FULL_BOOST - 1)).toFixed(4);
const eqPos = (g) => (g <= 1 ? Math.max(0, g) - 1 : Math.min(1, (g - 1) / (EQ_FULL_BOOST - 1)));
// The master fader runs -24 dB (bottom) to 0 dB (top): the range `volume` takes.
const MASTER_FLOOR_DB = -24;
const masterDb = (v) => +(MASTER_FLOOR_DB * (1 - v)).toFixed(2);
const masterPos = (lin) => Math.max(0, Math.min(1, 1 - (20 * Math.log10(Math.max(lin, 1e-6))) / MASTER_FLOOR_DB));

/* A hand is on it: mid-drag, or its last move's echo may still be in flight. */
const busy = (el) => el.dragging || performance.now() < (el.heldUntil || 0);

function wire(el, decks, out, reset) {
  const min = +el.min, max = +el.max, step = +el.step;
  const box = el.parentElement;
  let last = 0, timer = 0, grab = null;
  // Throttled, and the last value always goes: a trailing send, and one on release.
  const emit = (final) => {
    clearTimeout(timer);
    el.heldUntil = performance.now() + ECHO_MS;
    const wait = SEND_MS - (performance.now() - last);
    if (!final && wait > 0) { timer = setTimeout(() => emit(true), wait); return; }
    last = performance.now();
    out(+el.value);
  };
  const set = (v, final) => {
    el.value = DragMath.quantize(v, min, max, step);
    emit(final);
  };
  const touch = () => decks.forEach(takeOver);
  // The native slider would jump to the cursor on mousedown: the drag is ours.
  el.addEventListener("mousedown", (e) => e.preventDefault());
  el.addEventListener("pointerdown", (e) => {
    if (el.disabled || e.button !== 0) return;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    el.dragging = true;
    box.classList.add("active");
    grab = { x: e.clientX, y: e.clientY, v: +el.value, rect: el.getBoundingClientRect() };
    touch();
  });
  el.addEventListener("pointermove", (e) => {
    if (!grab) return;
    const knob = box.classList.contains("knob");
    set(DragMath.valueFromDrag({
      grabValue: grab.v, originX: grab.x, originY: grab.y, clientX: e.clientX, clientY: e.clientY,
      min, max, step, vertical: !box.classList.contains("xf-slot"),
      rect: knob ? { width: 0, height: KNOB_TRAVEL_PX } : grab.rect,
      thumb: knob ? 0 : box.querySelector("i").getBoundingClientRect()[box.classList.contains("xf-slot") ? "width" : "height"],
    }), false);
  });
  const end = () => {
    if (!grab) return;
    grab = null;
    el.dragging = false;
    box.classList.remove("active");
    emit(true);
  };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointercancel", end);
  el.addEventListener("lostpointercapture", end);
  // Arrow keys, Page Up/Down, Home/End: the input moves itself and says so.
  el.addEventListener("input", () => { if (!grab) { touch(); emit(false); } });
  el.addEventListener("wheel", (e) => {
    if (el.disabled) return;
    e.preventDefault();
    touch();
    set(+el.value + (e.deltaY < 0 ? 1 : -1) * (max - min) / 40, false);
  }, { passive: false });
  if (reset !== undefined) el.addEventListener("dblclick", () => { touch(); set(reset, true); });
}

DECKS.forEach((d) => {
  for (const band of ["high", "mid", "low"]) {
    wire($(`in-${band}-${d}`), [d], (v) => send({ type: "eq", deck: d, [band]: eqGain(v) }), 0);
  }
  wire($(`in-filter-${d}`), [d], (v) => send({ type: "filter", deck: d, position: v }), 0);
  wire($(`fader-${d}`), [d], (v) => send({ type: "level", deck: d, gain: v }));
});
wire($("xfader"), DECKS, (v) => send({ type: "crossfader", x: v }));
wire($("master-fader"), [], (v) => send({ type: "master", db: masterDb(v) }));

/* The feed's value into a control, unless a hand is on it. */
function feed(fader, v) {
  if (busy(fader) || Math.abs(+fader.value - v) < +fader.step / 2) return;
  if (document.activeElement !== fader) fader.value = v;
}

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

/* ---------------- the floor reading (djai.crowd) ---------------- */

/* One tap says how full the floor is; the same tap on the lit one clears it.
 * The button lights only when the feed carries the reading back. */
const floorButtons = [...document.querySelectorAll(".floor-btn")];
for (const b of floorButtons) {
  b.dataset.title = b.title;
  b.onclick = () => send({
    type: "crowd",
    reading: b.getAttribute("aria-pressed") === "true" ? "" : b.dataset.reading,
  });
}

/* ---------------- status strip: slim unless opened ---------------- */

/* The choice is remembered per browser. Storage can be missing or refused (a
 * private window, blocked site data); the strip then starts closed. */
const STATUS_KEY = "djai.statusOpen";
function openStatus(open) {
  $("statusbar").classList.toggle("open", open);
  $("status-toggle").setAttribute("aria-expanded", String(open));
  $("status-toggle").textContent = open ? "Less" : "More";
}
let statusOpen = false;
try { statusOpen = localStorage.getItem(STATUS_KEY) === "1"; } catch (e) { /* closed */ }
openStatus(statusOpen);
$("status-toggle").onclick = () => {
  statusOpen = !statusOpen;
  openStatus(statusOpen);
  try { localStorage.setItem(STATUS_KEY, statusOpen ? "1" : "0"); } catch (e) { /* not kept */ }
};

/* ---------------- waveform zoom: one zoom for both decks ---------------- */

const BAR_STEPS = [4, 8, 16, 32, 64];
let zoomI = 2;
function setZoom(i) {
  zoomI = Math.max(0, Math.min(BAR_STEPS.length - 1, i));
  $("zoom-lbl").textContent = `${BAR_STEPS[zoomI]} bars`;
}
$("zoom-in").onclick = () => setZoom(zoomI - 1);
$("zoom-out").onclick = () => setZoom(zoomI + 1);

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

/* Drop a library, plan or Up next row on a deck to load it there. The server
 * parks it on a stopped deck; on a playing one it swaps the track in at the
 * next phrase, replacing what that deck plays -- so a playing deck asks first,
 * on the deck itself: a confirm() dialog would freeze the page, PANIC too. */
function trackIdOf(what) {
  if (what.from) { const e = state && state.cue_queue[what.from - 1]; return e && e.track_id; }
  // ponytail: plan rows carry titles only; a duplicate title loads the first match.
  const t = library.find((x) => x.track_id === what.track) || library.find((x) => x.title === what.track);
  return t && t.track_id;
}
DECKS.forEach((d) => {
  const deck = $(`deck-${d}`), ask = deck.querySelector(".load-ask");
  const load = (id) => { ask.hidden = true; send({ type: "load", deck: d, track_id: id }); };
  // The deck, and its waveform lane: the lane is where a drop lands while
  // both decks are empty and the waveforms are one short strip.
  for (const el of [deck, document.querySelector(`.wave[data-deck="${d}"]`)]) {
    el.ondragover = (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; el.classList.add("dragover"); };
    el.ondragleave = (e) => { if (!el.contains(e.relatedTarget)) el.classList.remove("dragover"); };
    el.ondrop = (e) => {
      e.preventDefault();
      el.classList.remove("dragover");
      const id = trackIdOf(JSON.parse(e.dataTransfer.getData("text/plain") || "{}"));
      if (!id) { say("That track is not in the library", "err"); return; }
      if (!(state && state.decks[d].playing)) { load(id); return; }
      const t = library.find((x) => x.track_id === id);
      ask.querySelector("span").textContent =
        `This will cut the live track: ${state.decks[d].title} gives way to ${t ? t.title : id} at the next phrase.`;
      ask.querySelector(".yes").onclick = () => load(id);
      ask.hidden = false;
    };
  }
  ask.querySelector(".no").onclick = () => { ask.hidden = true; };
});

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
    // Digit cells, so the column lines up: Big Shoulders has no tabular figures.
    for (const [cls, text] of [["c bpm", t.bpm.toFixed(1)], ["c key", t.camelot || "--"]]) {
      const c = document.createElement("span");
      c.className = cls;
      if (cls === "c key" && !/^\d{1,2}[AB]$/.test(text)) c.textContent = text;
      else setNum(c, text);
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
      if (!msg.ok && msg.op === "seek" && msg.deck) scrub[msg.deck] = null;
      if (!msg.ok) say(msg.error || msg.text || "Refused", "err");
      else if (msg.when) say(`Deck ${msg.deck.toUpperCase()}: ${msg.title} loads ${msg.when}`);  // a load
      else if (msg.reading !== undefined && msg.text) say(msg.text);  // the floor
      else if (msg.op === "seek" && msg.text) say(msg.text);  // where a drag or a needle search landed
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

/* ---------------- render: numbers, at the 20 Hz feed ---------------- */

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

const STYLE_NAME = { bass_swap: "EQ swap", lp_blend: "Low-pass blend", auto: "" };
// Engine names carry build tags ("gen_filter_blend+preview"); the booth gets the move.
const styleName = (raw) => {
  const s = (raw || "").replace(/^gen_/, "").replace(/\+.*$/, "");
  return s in STYLE_NAME ? STYLE_NAME[s] : s ? s[0].toUpperCase() + s.slice(1).replace(/_/g, " ") : "";
};

function initials(title) {
  return (title || "").split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
}

function renderDeck(d) {
  const deck = state.decks[d];
  $(`deck-${d}`).classList.toggle("live", !!deck.live && deck.playing);
  $(`deck-${d}`).classList.toggle("empty", !deck.title);
  $(`title-${d}`).textContent = deck.title || "Empty";
  $(`artist-${d}`).textContent = deck.artist || "";
  setNum($(`bpm-${d}`), deck.title ? deck.bpm.toFixed(1) : "--");
  // Camelot keys go in digit cells like the other numbers; a key name, which
  // is track data, only ever as text.
  const key = deck.camelot || deck.key || "--";
  if (/^\d{1,2}[AB]$/.test(key)) setNum($(`key-${d}`), key);
  else { $(`key-${d}`).dataset.v = ""; $(`key-${d}`).textContent = key; }
  // Tempo against the track's own BPM, and the deck's clock and key-lock state.
  const pct = deck.title ? deck.pitch_percent || 0 : null;
  $(`tempo-${d}`).textContent = pct === null ? "" : `${pct >= 0 ? "+" : "−"}${Math.abs(pct).toFixed(1)}%`;
  $(`master-${d}`).classList.toggle("on", !!deck.title && !!deck.master);
  $(`keylock-${d}`).classList.toggle("on", !!deck.title && !!deck.key_lock);
  setNum($(`time-${d}`), deck.title ? fmt(deck.position_s) : "-:--");
  const left = $(`left-${d}`);
  setNum(left, deck.title ? fmt(deck.remaining_s) : "-:--");
  left.classList.toggle("low", deck.playing && deck.remaining_s < 30);

  const e = $(`energy-${d}`);
  const lvl = deck.energy_level || 0;
  if (e.dataset.lvl !== String(lvl)) {
    e.dataset.lvl = String(lvl);
    setNum($(`elvl-${d}`), lvl ? String(lvl) : "--");
    e.querySelector(".cells").innerHTML =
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
  // With no track, Play has nothing to start: say so rather than ignore a click.
  const play = $(`play-${d}`);
  play.textContent = deck.playing ? "Pause" : "Play";
  play.classList.toggle("on", !!deck.playing);
  play.disabled = !deck.title;
  play.title = play.disabled ? "No track on this deck: drag one here first"
    : deck.playing ? "Pause this deck. The AI is held." : "Play this deck from here";
  // CUE while playing stops the deck at its cue point. On the deck the room
  // is hearing that is one tap from silence, so it is off until the deck is not.
  // An empty deck hides its transport with the rest of its readouts.
  const cue = $(`cuept-${d}`);
  cue.disabled = !!(deck.live && deck.playing);
  cue.title = cue.disabled ? "Cue is off on the live deck while it plays"
    : deck.playing ? "Back to the cue point, and stop there"
    : "Set the cue point here";
  // Stem pads: on while their part plays; off, and saying why, when they cannot act.
  STEMS.forEach((part, k) => {
    const pad = $(`stem-${part}-${d}`);
    const on = !deck.stems || deck.stems[k] > 0;
    pad.setAttribute("aria-checked", String(on));
    pad.disabled = !!deck.stems_off;
    const name = part[0].toUpperCase() + part.slice(1);
    pad.title = deck.stems_off || (on ? `${name} playing: press to take it out` : `${name} off: press to bring it back`);
  });
  // Jumps and the needle search: off, and saying why, while the deck is in a mix.
  document.querySelectorAll(`#deck-${d} .jump`).forEach((b) => {
    b.disabled = !!deck.move_off;
    b.title = deck.move_off || `${b.getAttribute("aria-label")} on the next beat. The AI is held.`;
  });
  const ov = $(`ov-${d}`);
  ov.classList.toggle("off", !!deck.move_off);
  ov.title = deck.move_off || "Click to go to that bar. The AI is held.";
  const wc = $(`wave-${d}`);
  wc.classList.toggle("off", !!deck.move_off);
  wc.title = deck.move_off || "Drag to pull the track: let go and the deck goes to that bar. The AI is held.";
  $(`deck-${d}`).classList.toggle("manual", takeover[d]);
  document.querySelector(`.strip[data-deck="${d}"]`).classList.toggle("manual", takeover[d]);

  // The mixer follows the engine, except a control a hand is on.
  const [low, mid, high] = deck.eq || [1, 1, 1];
  for (const [band, g] of [["low", low], ["mid", mid], ["high", high]]) feed($(`in-${band}-${d}`), eqPos(g));
  feed($(`in-filter-${d}`), Math.max(-1, Math.min(1, deck.filter || 0)));
  const fader = $(`fader-${d}`);
  if (!busy(fader)) {
    if (document.activeElement !== fader) fader.value = deck.gain;
  }

  if (deck.track_id !== wanted[d]) {
    wanted[d] = deck.track_id;
    waves[d] = null;
    bands[d] = null;
    if (deck.track_id) fetchWave(d);
  }
}

/* Where the AI is with the next mix: idle, cued, armed (counting down) or
 * mixing. Everything here is read from the feed. */
function phase() {
  if (state.transition.active) return "mixing";
  if (state.timeline.starts_in_s !== null) return "armed";
  return state.timeline.next ? "cued" : "idle";
}

const barSeconds = () => 240 / (state.master_bpm || 120);
const sinceFeed = () => (performance.now() - stateAt) / 1000;

function renderTimeline() {
  const t = state.timeline, tr = state.transition, p = phase();
  const live = state.live_deck, other = OTHER[live];
  const box = $("timeline");
  box.classList.toggle("mixing", p === "mixing");
  box.classList.toggle("armed", p === "armed");
  box.style.setProperty("--next-c", COLOUR[other]);

  const nxt = p === "mixing" ? state.decks[tr.to_deck || other] : t.next;
  $("next-title").textContent = nxt && nxt.title ? nxt.title : "Picking the next track";
  $("next-meta").textContent = nxt && nxt.title
    ? [nxt.artist, `${(+nxt.bpm).toFixed(1)} BPM`, nxt.camelot, nxt.energy_level ? `energy ${nxt.energy_level}` : ""]
        .filter(Boolean).join(", ")
    : "";
  $("technique").textContent = p === "armed" || p === "mixing"
    ? styleName(t.technique || (p === "armed" ? tr.planned_style : tr.style)) : "";
  // Why this mix and why this track, on hover: the next-mix line stays two lines.
  $("technique").title = p === "armed" || p === "mixing" ? (tr.why || "") : "";
  $("next-title").title = nxt && nxt.title ? (tr.pick_why || "") : "";
  const held = state.automation_held || state.frozen;
  $("when-sub").textContent = held ? "AI held: no new mix until you resume"
    : p === "armed" ? `Mix starts in ${Math.ceil(t.starts_in_s / barSeconds())} bars, blends over ${t.bars} bars`
    : p === "mixing" ? `Mixing into deck ${(tr.to_deck || other).toUpperCase()}`
    : p === "cued" ? "Waiting for the right phrase"
    : "";

  const banner = $("held");
  banner.hidden = !held;
  box.classList.toggle("is-held", !!held);
  banner.classList.toggle("panic-held", !!state.panic);
  $("held-text").textContent = state.panic
    ? "PANIC: held"
    : "AI held";
  document.body.classList.toggle("panicking", !!state.panic);
  const lock = $("btn-lock");
  lock.setAttribute("aria-pressed", String(lockedByLock()));
  lock.textContent = lockedByLock() ? "Locked" : "Lock track";
}

let wasHeld = false;
function render() {
  // Resuming the AI hands every deck back. Only on the change: a takeover
  // pressed a moment ago is waiting for the feed to say the AI is held.
  const held = state.automation_held || state.frozen;
  if (wasHeld && !held) takeover.a = takeover.b = false;
  wasHeld = held;
  DECKS.forEach(renderDeck);
  // No track on either deck: the waveforms fold to a short drop strip.
  $("app").classList.toggle("no-tracks", !state.decks.a.title && !state.decks.b.title);
  feed($("xfader"), DragMath.crossfaderFromGains(state.decks.a.gain, state.decks.b.gain));
  feed($("master-fader"), masterPos(state.engine.master_level ?? 1));
  renderTimeline();
  renderQueue();

  const llm = $("s-llm");
  llm.textContent = state.llm.available ? `Model ${state.llm.model}` : "Model offline";
  llm.classList.toggle("down", !state.llm.available);

  // Phase 7c: the tempo mode, quiet in the strip like the model.
  const t = state.tempo || {};
  const tempoText = {
    hold: `Tempo hold ${Math.round(state.master_bpm)}`,
    home: `Tempo to ${Math.round(t.target ?? 0)}`,
    curve: t.curve ? `Tempo ${Math.round(t.curve[0])}→${Math.round(t.curve[1])}` : "Tempo curve",
  }[t.mode] ?? "Tempo ride";
  $("s-tempo").textContent = tempoText;

  // The floor reading: pressed is what the feed says, never the hand.
  const crowd = state.crowd || {};
  for (const b of floorButtons) {
    const on = b.dataset.reading === (crowd.reading || "");
    if (b.getAttribute("aria-pressed") !== String(on)) b.setAttribute("aria-pressed", String(on));
    const title = on
      ? `${b.dataset.title} (${Math.ceil(crowd.minutes_left ?? 0)} min left; press again to clear)`
      : b.dataset.title;
    if (b.title !== title) b.title = title;
  }

  // Drift belongs to the incoming deck, under its tempo; the live deck is the clock.
  for (const d of DECKS) {
    const drift = d === state.live_deck ? null : state.drift_ms[d];
    const el = $(`s-drift-${d}`);
    const none = drift === null || drift === undefined || !state.decks[d].title;
    el.textContent = none ? "" : `Drift ${drift.toFixed(1)} ms`;
    el.className = "drift" + (none ? "" : Math.abs(drift) < 10 ? "" : Math.abs(drift) < 30 ? " warn" : " bad");
  }
}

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
  // A drag holds the hand's view until the feed shows the jump: the seek
  // lands on the next beat, and snapping back first would flicker. A refusal
  // clears it (the ack); a jump that never shows, after 3 s.
  const s = scrub[d];
  if (s && s.sent) {
    const ago = performance.now() - s.sent;
    const ran = (ago / 1000) * (deck.playing ? deck.rate || 1 : 0);
    if (Math.abs(deck.position_s - s.from - ran) > Math.abs(s.offset) / 2 || ago > 3000) scrub[d] = null;
  }
  if (scrub[d]) t = Math.max(0, t + scrub[d].offset);
  return wave ? Math.min(t, wave.duration_s || t) : t;
}

const PLAYHEAD_AT = 0.3;  // of the width: more of what is coming than what has gone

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

  // Bands: low in the deck's colour, mid and high in white over it.
  const src = pickBands(d, W / span);
  if (src) {
    const fills = [COLOUR[d], "rgba(255,255,255,0.45)", "rgba(255,255,255,0.9)"];
    const scale = [1.0, 0.7, 0.4];
    for (let band = 0; band < 3; band++) {
      const rowAt = src.n * band, k = (half * scale[band]) / 255;
      g.fillStyle = fills[band];
      g.beginPath();
      for (let col = 0; col < W; col++) {
        const [p0, p1] = WaveMath.bucket(col, view, W, src.pps);
        const lo = Math.max(0, p0), hi = Math.min(src.n, p1);
        let peak = 0;
        for (let p = lo; p < hi; p++) { const v = src.data[rowAt + p]; if (v > peak) peak = v; }
        if (peak) { const h = peak * k; g.rect(col, mid - h, 1, 2 * h); }
      }
      g.fill();
    }
  }

  // Grid: beats when there is room, downbeats, then 8-bar phrases on top.
  const lines = (times, style, width, y0) => {
    const [i0, i1] = WaveMath.inView(times, view);
    g.strokeStyle = style;
    g.lineWidth = width * dpr;
    g.beginPath();
    for (let i = i0; i < i1; i++) { const x = X(times[i]); g.moveTo(x, y0); g.lineTo(x, H); }
    g.stroke();
    return [i0, i1];
  };
  if (W / (span / (60 / wave.bpm)) >= 6 * dpr) lines(wave.beats || [], "rgba(255,255,255,0.2)", 1, H * 0.75);
  lines(wave.downbeats || [], "rgba(255,255,255,0.5)", 1, 0);
  const phrases = wave.phrases || [];
  const [q0, q1] = lines(phrases, "#fff", 2, 0);
  g.fillStyle = "#fff";
  for (let i = q0; i < q1; i++) {
    const x = X(phrases[i]);
    g.beginPath(); g.moveTo(x - 7 * dpr, 0); g.lineTo(x + 7 * dpr, 0); g.lineTo(x, 10 * dpr); g.fill();
  }

  // Where the armed mix starts, drawn on the live deck in the incoming colour.
  const at = mixStartAt(d, ph);
  if (at !== null) {
    const x = X(at);
    if (x >= 0 && x <= W) {
      g.strokeStyle = COLOUR[OTHER[d]];
      g.lineWidth = 4 * dpr;
      g.setLineDash([10 * dpr, 6 * dpr]);
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
      g.setLineDash([]);
      g.font = `800 ${20 * dpr}px "Big Shoulders", sans-serif`;
      g.fillStyle = COLOUR[OTHER[d]];
      g.fillText("Mix", x + 6 * dpr, H - 8 * dpr);
    }
  }

  // Playhead.
  const x = X(ph);
  g.fillStyle = "#fff";
  g.fillRect(x - 1.5 * dpr, 0, 3 * dpr, H);

  // While a hand holds a drag: where letting go will land, said in words,
  // so the record-style direction (right is back) is never a surprise.
  const r = scrubReadout(d);
  if (r) {
    g.font = `800 ${18 * dpr}px "Big Shoulders", sans-serif`;
    g.textBaseline = "middle";
    const pad = 6 * dpr, h = 26 * dpr, w = tabularWidth(g, r.text) + 2 * pad;
    const lx = x + 8 * dpr + w <= W ? x + 8 * dpr : x - 8 * dpr - w;
    g.fillStyle = "rgba(0,0,0,0.82)";
    g.fillRect(lx, 4 * dpr, w, h);
    g.fillStyle = "#fff";
    fillTabular(g, r.text, lx + pad, 4 * dpr + h / 2);
  }
}

/* Where a held drag will land, as the server will work it out (cli.Session.
 * seek): whole bars from the next beat line (the playhead when stopped),
 * never before the track's start nor past its last bar. null when no drag is
 * held, or once it has been sent. */
function scrubReadout(d) {
  const s = scrub[d], wave = waves[d], deck = state && state.decks[d];
  if (!s || s.sent || !wave || !deck || !wave.duration_s) return null;
  const bar = WaveMath.barSeconds(wave.bpm);
  if (!(bar > 0)) return null;
  let now = deck.position_s;
  if (deck.playing && stateAt) now += sinceFeed() * (deck.rate || 1);
  let from = now;
  if (deck.playing) {
    const beats = wave.beats || [];
    const i = beats.findIndex((b) => b > now);
    if (i >= 0) from = beats[i];
  }
  // Rounded from where the hand points, not from the clamped target: a pull
  // past the start still reads as "back", and the clamp below lands it where
  // the server will (no earlier than the track's first frame).
  const asked = Math.abs(s.offset) < bar / 2 ? 0 : Math.round((now + s.offset - from) / bar);
  const bars = Math.max(Math.ceil(-from / bar - 1e-9),
                        Math.min(asked, Math.floor((wave.duration_s - bar - from) / bar))) || 0;
  const to = Math.max(0, from + bars * bar);
  const n = Math.abs(bars), unit = n === 1 ? "bar" : "bars";
  let text;
  if (bars === 0) text = asked < 0 ? "Already at the start" : asked > 0 ? "Already at the end" : "Stays here";
  else if (bars < 0 && to < bar) text = `Back to the start ${fmt(to)}`;
  else text = `${bars > 0 ? "Ahead" : "Back"} ${n} ${unit} to ${fmt(to)}`;
  return { bars, to, text };
}

/* Canvas text with every digit in a cell the width of the widest one, as
 * setNum does in the DOM: Big Shoulders has no tabular figures, and a label
 * that changes while a hand moves must not jitter. */
function digitCell(g) {
  return Math.max(...[..."0123456789"].map((c) => g.measureText(c).width));
}
function tabularWidth(g, text) {
  const cell = digitCell(g);
  return [...text].reduce((w, c) => w + (/\d/.test(c) ? cell : g.measureText(c).width), 0);
}
function fillTabular(g, text, x, y) {
  const cell = digitCell(g);
  for (const c of text) {
    if (/\d/.test(c)) {
      g.fillText(c, x + (cell - g.measureText(c).width) / 2, y);
      x += cell;
    } else {
      g.fillText(c, x, y);
      x += g.measureText(c).width;
    }
  }
}

/* Where the AI's armed mix starts, in the live track's own seconds. */
function mixStartAt(d, ph) {
  if (state.timeline.starts_in_s === null || d !== state.live_deck) return null;
  return ph + Math.max(0, state.timeline.starts_in_s - sinceFeed()) * (state.decks[d].rate || 1);
}

/* The whole track under the zoomed view: sections on top, a quiet outline of
 * the track, the AI's mix-in and mix-out points, and what has already played. */
// Filled by energy role (djai.sections.role): the full beat in the deck colour,
// a build lighter, no beat (breakdown, intro, outro) grey. Named by phrase:
// a chorus sung over no beat reads "Chorus" on grey.
const SECTION_FILL = { drop: 1, build: 0.7 };  // of the deck colour, dark enough under black labels; the rest stay grey
function drawOverview(d) {
  const c = $(`ov-${d}`);
  const dpr = fitCanvas(c);
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const wave = waves[d];
  if (!wave || !wave.duration_s) return;
  const view = [0, wave.duration_s];
  const X = (t) => WaveMath.x(t, view, W);
  const lane = Math.round(14 * dpr);

  // Sections, labelled where the block is wide enough to read.
  g.font = `700 ${12 * dpr}px "Atkinson Next", sans-serif`;
  g.textBaseline = "middle";
  for (const s of wave.sections || []) {
    const x0 = X(s.start_s), x1 = X(s.end_s);
    const k = SECTION_FILL[s.role || s.label];
    g.globalAlpha = k || 1;
    g.fillStyle = k ? COLOUR[d] : "#2b333c";
    g.fillRect(x0, 0, Math.max(1, x1 - x0 - dpr), lane);
    g.globalAlpha = 1;
    const name = s.label[0].toUpperCase() + s.label.slice(1);
    if (x1 - x0 > g.measureText(name).width + 8 * dpr) {
      g.fillStyle = k ? "#000" : "#c8d0d8";
      g.fillText(name, x0 + 4 * dpr, lane / 2 + dpr);
    }
  }

  // The track's outline, from the overview band level.
  const src = bands[d] && bands[d].loaded.overview;
  if (src) {
    const mid = lane + (H - lane) / 2, half = (H - lane) / 2 - dpr;
    g.fillStyle = "rgba(200,208,216,0.55)";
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

  // Already played: dimmed, so the time left reads as the bright part.
  const ph = playheadNow(d), xp = X(ph);
  g.fillStyle = "rgba(0,0,0,0.6)";
  g.fillRect(0, 0, xp, H);

  // The AI's mix points: in and out in white, an armed start in the incoming colour.
  const mark = (t, colour, label) => {
    if (t === null || t === undefined) return;
    const x = X(t);
    g.fillStyle = colour;
    g.fillRect(x - dpr, lane, 2 * dpr, H - lane);
    g.font = `800 ${13 * dpr}px "Big Shoulders", sans-serif`;
    g.textBaseline = "bottom";
    const w = g.measureText(label).width;
    // Right of the line, or left of it near the end, never across it.
    g.fillText(label, x + 3 * dpr + w <= W ? x + 3 * dpr : x - 3 * dpr - w, H - dpr);
  };
  mark(wave.mix_in, "#fff", "In");
  mark(wave.mix_out, "#fff", "Out");
  const cueAt = state.decks[d].cue_s;
  if (cueAt !== null && Math.abs(cueAt - wave.mix_in) > 0.05) mark(cueAt, COLOUR[d], "Cue");
  mark(mixStartAt(d, ph), COLOUR[OTHER[d]], "Mix");

  g.fillStyle = "#fff";
  g.fillRect(xp - dpr, 0, 2 * dpr, H);
}

/* Bar 1-8 of the phrase, in the number and the row of cells. */
function drawPhrase(d) {
  const wave = waves[d];
  const bar = wave && state.decks[d].title
    ? WaveMath.phraseBarIn(wave.phrases || [], wave.downbeats || [], playheadNow(d)) : 0;
  const box = $(`phrase-${d}`);
  if (box.dataset.bar === String(bar)) return;
  box.dataset.bar = String(bar);
  setNum($(`bar-${d}`), `${bar || "-"}/8`);
  box.querySelectorAll(".cells i").forEach((cell, i) => {
    cell.className = i + 1 === bar ? "on" : i + 1 < bar ? "past" : "";
  });
}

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

/* Drawn from the controls' own values, which follow the feed (see feed()):
 * -135 deg is fully left, 0 the centre detent. */
function setKnob(id, v) {
  const k = $(id);
  setVar(k, "--ang", `${(135 * v).toFixed(1)}deg`);
  k.classList.toggle("moved", Math.abs(v) > 0.02);
}
function setFader(id, v, moved) {
  const vf = $(id);
  setVar(vf, "--g", v.toFixed(3));
  vf.classList.toggle("moved", moved);
}

function drawMixer(now) {
  for (const d of DECKS) {
    for (const band of ["high", "mid", "low", "filter"]) setKnob(`k-${band}-${d}`, +$(`in-${band}-${d}`).value);
    const gain = +$(`fader-${d}`).value;
    setFader(`vf-${d}`, gain, gain < 0.98);
    drawMeter(`meter-${d}`, state.decks[d].level || 0, now);
  }
  const m = +$("master-fader").value;
  setFader("vf-m", m, m < 0.98);
  setVar($("xf"), "--x", (+$("xfader").value).toFixed(3));
  drawMeter("meter-m", state.engine.peak || 0, now);
  $("limit").classList.toggle("on", (state.engine.limiter_gain ?? 1) < 0.995);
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
