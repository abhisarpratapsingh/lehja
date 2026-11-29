// Trays: a voice, drawn the way the lehja mark is drawn.
//
// One node per slice of time. Where a node sits is the pitch (higher than this speaker's normal is
// higher on the page), how big it is is how loud the voice was. Nodes in the same breath are joined
// by tapered necks computed in ink.js (vector geometry, never a blur), so a phrase reads as one
// line that swells on stressed syllables and pinches in pauses. Older nodes fade, the newest are ink.
// A statement settles low and ends in ink. A question ends in the orange dot, set apart from the
// line and lifted above it, exactly as in the mark. Risk ends in a sindoor dot.
//
//   live(frame)        draw a voice while it is being spoken      ({t, st, level} frames)
//   settle(track)      lay down the measured pitch track          ({t, st, amp} arrays)
//   play(pattern)      write a known row pattern on, left to right
//   demo(onPhase)      loop "paise aa gaye" as news, then as a question
//   sketch(onDone)     let a visitor draw a tune with a finger or mouse
//   draw(cols)         the primitive: [{row | y, amp, tone, big} | null]
// With `fit`, the tray fills its host's width and rebuilds when the host resizes.

import { chain, circle } from "./ink.js";

const NS = "http://www.w3.org/2000/svg";
let uid = 0;

const el = (name, attrs = {}, parent) => {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent?.appendChild(e);
  return e;
};

// one animation loop for every tray on the page
const moving = new Set();
let ticking = false;
function tick(now) {
  for (const t of moving) t.step(now);
  ticking = moving.size > 0;
  if (ticking) requestAnimationFrame(tick);
}
function wake(t) { moving.add(t); if (!ticking) { ticking = true; requestAnimationFrame(tick); } }

// a critically damped follow: fast, no overshoot past the meaning (a question never dips mid-move)
const follow = (v, t, dt, k = 16) => t + (v - t) * Math.exp(-k * dt);

export class Tray {
  constructor(host, { cols = 14, rows = 3, cell = 64, fit = false, label = "The tune of a voice, drawn as one line of nodes" } = {}) {
    this.host = host; this.rows = rows; this.cell = cell; this.fit = fit; this.label = label;
    this.state = []; this.frames = []; this.timers = [];
    this.sketchOn = false;
    host.classList.add("tray");
    this.build(fit ? this.fitCols() : cols);
    if (fit && "ResizeObserver" in window) {
      new ResizeObserver(() => {
        const n = this.fitCols();
        if (n === this.cols) return;
        this.build(n);
        if (this.demoing) this.demoRun?.();
        else this.draw(this.state.slice(-n), { instant: true });
      }).observe(host);
    }
  }

  // as many columns as fit the host at this height
  fitCols() {
    const r = this.host.getBoundingClientRect();
    if (!r.width || !r.height) return this.cols || 12;
    const cellPx = r.height / (this.rows - 1 + 1.56);
    return Math.max(6, Math.floor(r.width / cellPx - 1.56) + 1);
  }

  build(cols) {
    const { rows, cell } = this;
    this.cols = cols;
    this.pad = cell * 0.78;
    this.W = this.pad * 2 + (cols - 1) * cell;
    this.H = this.pad * 2 + (rows - 1) * cell;
    this.svg?.remove();
    const id = `ink${++uid}`;
    if (!this.fit) this.host.style.setProperty("--tray-ratio", `${this.W} / ${this.H}`);
    this.svg = el("svg", { viewBox: `0 0 ${this.W} ${this.H}`, role: "img", "aria-label": this.label, preserveAspectRatio: "xMinYMid meet" });
    this.host.prepend(this.svg);
    // older nodes fade toward the left, the newest are full ink: one gradient, one path, no seams
    const defs = el("defs", {}, this.svg);
    this.grad = el("linearGradient", { id, gradientUnits: "userSpaceOnUse", x1: 0, y1: 0, x2: this.W, y2: 0 }, defs);
    this.stops = [0, 1, 2].map(() => el("stop", { offset: 0 }, this.grad));
    this.stops[0].setAttribute("class", "g-trail"); this.stops[1].setAttribute("class", "g-trail"); this.stops[2].setAttribute("class", "g-lit");
    // a faint grid, only shown while a visitor is drawing; and the speaker's normal, a hairline
    this.grid = el("g", { class: "t-grid", "aria-hidden": "true" }, this.svg);
    for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
      const [x, y] = this.xy(c, r);
      el("circle", { cx: x, cy: y, r: cell * 0.05 }, this.grid);
    }
    const mid = this.yOf(0.5);
    this.base = el("line", { class: "t-base", x1: this.pad * 0.4, x2: this.W - this.pad * 0.4, y1: mid, y2: mid }, this.svg);
    this.inkPath = el("path", { class: "t-ink", fill: `url(#${id})` }, this.svg);
    this.dotPath = el("path", { class: "t-dot" }, this.svg);
    // per column: current and target position and size; the end dot has its own
    this.n = Array.from({ length: cols }, (_, c) => ({ x: this.xy(c, 0)[0], y: mid, r: 0, ty: mid, tr: 0, on: false, join: true, amp: 0 }));
    this.dot = { x: 0, y: mid, r: 0, tx: 0, ty: mid, tr: 0, tone: "q" };
    this.head = -1;
    this.render();
  }

  xy(c, r) { return [this.pad + c * this.cell, this.pad + r * this.cell]; }
  // y as a fraction (0 top .. 1 bottom) of the drawable height
  yOf(f) { return this.pad + Math.max(0, Math.min(1, f)) * (this.rows - 1) * this.cell; }
  rowOf(v) { return v.row ?? Math.round(Math.max(0, Math.min(1, v.y ?? 0.5)) * (this.rows - 1)); }
  fracOf(v) { return v.y ?? (v.row ?? (this.rows - 1) / 2) / Math.max(1, this.rows - 1); }

  // the last drawn node (or the end dot), in page coordinates, for ripples that start where the voice ended
  tip() {
    let c = this.state.length - 1;
    while (c >= 0 && !this.state[c]) c--;
    if (c < 0) return null;
    const p = this.dot.tr > 0 ? { x: this.dot.tx, y: this.dot.ty } : { x: this.n[Math.max(0, this.cols - this.state.length) + c].x, y: this.n[Math.max(0, this.cols - this.state.length) + c].ty };
    const box = this.svg.getBoundingClientRect(), k = box.height / this.H;
    return { x: box.left + p.x * k, y: box.top + p.y * k };
  }

  // cols: array of {row (or y 0..1), amp, tone, big} or null, right-aligned so the newest sits at the end.
  // tone: trail | lit | q | risk. A last node marked q or risk is drawn as the dot, apart from the line.
  draw(cols, { instant = false, stagger = 0 } = {}) {
    this.clearTimers();
    const off = this.cols - cols.length, R = this.cell * 0.56, rmin = this.cell * 0.17;
    let last = -1;
    cols.forEach((v, i) => { if (v) last = i; });
    const endTone = last >= 0 ? cols[last].tone : "lit";
    const apart = last >= 0 && (endTone === "q" || endTone === "risk");
    const lineEnd = apart ? last - 1 : last;
    const size = (v) => rmin + (R - rmin) * Math.min(1, Math.max(0, v.amp ?? 0.5)) ** 0.8;
    // the head of the line (where ink is full): the last two lit nodes
    let headStart = cols.findIndex((v, i) => v && i <= lineEnd && (v.tone === "lit" || i >= lineEnd - 1));
    if (headStart < 0) headStart = lineEnd;
    this.headFrom = off + headStart; this.lineTo = off + lineEnd;
    const instantly = instant;
    const setNode = (c) => {
      const s = this.n[c], i = c - off, v = i >= 0 && i <= lineEnd ? cols[i] : null;
      if (v) {
        s.on = true; s.ty = this.yOf(this.fracOf(v)); s.tr = size(v); s.amp = v.amp ?? 0.5;
        const nx = i + 1 <= lineEnd ? cols[i + 1] : null;
        s.join = !!nx;
        if (instantly || s.r < 0.5) { s.y = s.ty; }
      } else { s.on = false; s.tr = 0; s.join = false; }
      if (instantly) s.r = s.tr;
    };
    const setDot = () => {
      const d = this.dot;
      if (!apart) { d.tr = 0; if (instantly) d.r = 0; return; }
      const v = cols[last], prev = this.n[off + lineEnd] || null;
      d.tone = endTone;
      d.tx = this.xy(off + last, 0)[0] + this.cell * 0.18;
      // the dot is lifted above where the line ended: higher for a clearer question
      const lineY = prev && prev.on ? prev.ty : this.yOf(this.fracOf(v));
      d.ty = Math.min(lineY - this.cell * 0.55, this.yOf(this.fracOf(v)));
      d.ty = Math.max(this.pad * 0.5, d.ty);
      d.tr = this.cell * (v.big ? 0.3 : 0.24);
      if (instantly || d.r < 0.5) { d.x = d.tx; d.y = endTone === "q" ? lineY : d.ty; }
      if (instantly) { d.y = d.ty; d.r = d.tr; }
    };
    if (stagger && !instantly) {
      for (let c = 0; c < this.cols; c++) {
        const i = c - off;
        if (i < 0 || !cols[i]) { setNode(c); continue; }
        this.n[c].tr = 0; this.n[c].on = false;
        this.timers.push(setTimeout(() => { setNode(c); wake(this); }, i * stagger));
      }
      this.dot.tr = 0;
      this.timers.push(setTimeout(() => { setDot(); wake(this); }, (last + 1) * stagger + 120));
    } else { for (let c = 0; c < this.cols; c++) setNode(c); setDot(); }
    this.state = cols;
    if (instantly) this.render(); else wake(this);
  }

  step(now) {
    const dt = Math.min(0.05, (now - (this.lastT || now)) / 1000 || 0.016);
    this.lastT = now;
    let busy = false;
    for (const s of this.n) {
      s.y = follow(s.y, s.ty, dt, 18); s.r = follow(s.r, s.tr, dt, s.tr > s.r ? 14 : 22);
      if (Math.abs(s.y - s.ty) > 0.05 || Math.abs(s.r - s.tr) > 0.05) busy = true; else { s.y = s.ty; s.r = s.tr; }
    }
    const d = this.dot;
    d.x = follow(d.x, d.tx, dt, 12); d.y = follow(d.y, d.ty, dt, 9); d.r = follow(d.r, d.tr, dt, 12);
    if (Math.abs(d.y - d.ty) > 0.05 || Math.abs(d.r - d.tr) > 0.05) busy = true; else { d.y = d.ty; d.r = d.tr; }
    this.render();
    if (!busy && !this.timers.length) { moving.delete(this); this.lastT = 0; }
  }

  render() {
    const nodes = this.n.map((s) => (s.r > 0.15 ? { x: s.x, y: s.y, r: s.r, join: s.join && s.on } : null));
    // the neck is thicker where the voice carried through (both nodes loud), thinner across a leap
    this.inkPath.setAttribute("d", chain(nodes, {
      waistOf: (a, b) => {
        const leap = Math.min(1, Math.abs(a.y - b.y) / (this.cell * 1.6));
        const carry = Math.min(a.r, b.r) / (this.cell * 0.5);
        return Math.max(0.16, (0.18 + 0.5 * carry ** 1.4) * (1 - 0.45 * leap));
      },
    }));
    const d = this.dot;
    this.dotPath.setAttribute("d", d.r > 0.15 ? circle(d) : "");
    this.dotPath.setAttribute("class", `t-dot t-${d.tone}`);
    // fade: trail before the head, full ink from the head on
    const hx = this.n[Math.max(0, Math.min(this.cols - 1, this.headFrom ?? this.cols - 1))]?.x ?? this.W;
    const first = this.n.find((s) => s.on)?.x ?? 0;
    this.stops[0].setAttribute("offset", Math.max(0, first / this.W).toFixed(3));
    this.stops[1].setAttribute("offset", Math.max(0, (hx - this.cell * 1.5) / this.W).toFixed(3));
    this.stops[2].setAttribute("offset", Math.max(0, (hx - this.cell * 0.3) / this.W).toFixed(3));
  }

  clearTimers() { this.timers.forEach(clearTimeout); this.timers = []; }
  clear(instant = false) { this.stopDemo(); this.frames = []; this.draw([], { instant }); }

  // ---------- a voice while it is being spoken ----------
  // frames {t (s), st (semitones or null when unvoiced), level 0..1}; band [lo, hi] semitones of the speaker's normal
  live(f, band) {
    this.stopDemo();
    this.frames.push(f);
    const bin = 0.1, end = f.t, n = this.cols, start = Math.max(0, end - n * bin);
    if (this.frames.length > 1200) this.frames.splice(0, this.frames.length - 1200);
    const bins = Array.from({ length: n }, () => []), lv = Array(n).fill(0);
    for (const fr of this.frames) {
      if (fr.t < start) continue;
      const i = Math.min(n - 1, Math.floor((fr.t - start) / bin));
      lv[i] = Math.max(lv[i], fr.level || 0);
      if (fr.st != null) bins[i].push(fr.st);
    }
    const vals = fillGaps(bins.map((b) => (b.length >= 2 ? median(b) : null)), 2);
    const ys = toY(vals, band || adaptiveBand(this.frames));
    const head = ys.reduce((a, r, i) => (r == null ? a : i), -1);
    // unvoiced but audible moments (consonants, breath) sit as small nodes where the line last was
    let prev = 0.5;
    this.draw(ys.map((y, i) => {
      if (y != null) prev = y;
      if (y == null) return lv[i] > 0.08 ? { y: prev, amp: Math.min(0.35, lv[i]), tone: "trail" } : null;
      return { y, amp: Math.min(1, lv[i] * 1.5), tone: i >= head - 1 ? "lit" : "trail" };
    }));
  }

  // ---------- the measured track, once analysed ----------
  settle(track, { question = false, risk = false, doubt = false, band = null } = {}) {
    this.stopDemo();
    const pts = track.t.map((t, i) => [t, track.st[i]]).filter(([, v]) => v != null);
    if (pts.length < 3) { this.clear(); return null; }
    const t0 = pts[0][0], t1 = pts[pts.length - 1][0], span = Math.max(0.3, t1 - t0);
    const use = Math.max(6, Math.min(this.cols - 1, Math.round(span / 0.11)));
    const bins = Array.from({ length: use }, () => []), ab = Array.from({ length: use }, () => []);
    for (const [t, v] of pts) bins[Math.min(use - 1, Math.floor(((t - t0) / span) * use))].push(v);
    (track.amp || []).forEach((a, i) => {
      const t = track.t[i];
      if (t >= t0 && t <= t1) ab[Math.min(use - 1, Math.floor(((t - t0) / span) * use))].push(a);
    });
    const amps = ab.map((a) => (a.length ? Math.max(...a) : 0.4));
    const vals = fillGaps(bins.map((b) => (b.length ? median(b) : null)), 2);
    const b = band || [percentile(pts.map((p) => p[1]), 15), percentile(pts.map((p) => p[1]), 85)];
    const ys = toY(vals, b);
    let last = ys.length - 1;
    while (last > 0 && ys[last] == null) last--;
    // the end decides: a statement lands low; a question or doubt ends in the dot, apart and above
    const end = risk ? "risk" : question || doubt ? "q" : "lit";
    if (end === "lit" && ys[last] != null) ys[last] = Math.max(ys[last], 0.82);
    const cols = ys.map((y, i) => (y == null ? null : { y, amp: amps[i], tone: i >= last - 2 ? "lit" : "trail" }));
    if (end !== "lit") cols.push({ y: Math.min(0.15, ys[last] ?? 0.2), amp: 0.6, tone: end, big: true });
    this.draw(cols, { stagger: 30 });
    return toRows(vals, b, this.rows);
  }

  // ---------- a known pattern, written on ----------
  // pattern: row numbers (0 = top) or null for a gap; `end` q or risk adds the dot after the line
  play(pattern, { end = "lit", stagger = 70 } = {}) {
    const last = pattern.reduce((a, r, i) => (r == null ? a : i), -1);
    const cols = pattern.map((r, i) => (r == null ? null : { row: r, amp: envelope(i, last), tone: i >= last - 2 ? "lit" : "trail" }));
    if (end === "q" || end === "risk") { cols[last] = { ...cols[last], tone: end, big: true }; }
    this.draw([], { instant: true });
    this.draw(cols, { stagger });
  }

  // ---------- "paise aa gaye", told then asked ----------
  demo(onPhase) {
    this.stopDemo();
    const R = this.rows, mid = Math.floor(R / 2);
    // rows for the readout (and the hum): a statement settles to the floor, a question climbs
    const shape = (q, n) => Array.from({ length: n }, (_, i) => {
      const p = i / (n - 1);
      if (q) return p > 0.9 ? 0 : p > 0.76 ? Math.max(0, mid - 1) : p < 0.16 ? Math.max(0, mid - 1) : mid;
      return p < 0.16 ? Math.max(0, mid - 1) : p > 0.88 ? R - 1 : p > 0.7 ? Math.min(R - 1, mid + 1) : mid;
    });
    // the drawn line: a continuous, spoken-looking contour with syllables as swells
    const line = (q, n) => Array.from({ length: n }, (_, i) => {
      const p = i / (n - 1);
      const body = 0.46 + 0.07 * Math.sin(p * 9.4 + 0.6) - 0.06 * Math.exp(-(((p - 0.42) / 0.09) ** 2));
      const y = q ? body - (p > 0.72 ? ((p - 0.72) / 0.28) ** 1.6 * 0.3 : 0) : body + (p > 0.7 ? ((p - 0.7) / 0.3) ** 1.2 * 0.36 : 0);
      return { y, amp: i === n - 1 ? Math.max(0.5, spoken(p, q)) : spoken(p, q), tone: i >= n - 3 ? "lit" : "trail" };
    });
    let q = false;
    this.demoing = true;
    const run = () => {
      if (!this.demoing) return;
      clearTimeout(this.demoTimer);
      const n = Math.min(this.cols - 1, 15), rows = shape(q, n);
      onPhase?.(q, rows);
      const cols = line(q, n);
      if (q) cols.push({ y: 0.08, amp: 0.7, tone: "q", big: true });
      this.draw([], { instant: true });
      this.draw(cols, { stagger: 46 });
      this.demoTimer = setTimeout(() => { q = !q; run(); }, 3800);
    };
    this.demoRun = run;
    run();
  }
  stopDemo() { this.demoing = false; clearTimeout(this.demoTimer); }

  // ---------- let a visitor draw a tune ----------
  // call once; then switch drawing on and off with `this.sketchOn`. onDone(rows, ys)
  sketch(onDone, onStart) {
    let drawing = false, ys = [];
    const at = (e) => {
      const box = this.svg.getBoundingClientRect(), k = this.H / box.height;
      const x = (e.clientX - box.left) * k, y = (e.clientY - box.top) * k;
      return [Math.round((x - this.pad) / this.cell), Math.max(0, Math.min(1, (y - this.pad) / ((this.rows - 1) * this.cell)))];
    };
    const paint = () => {
      const last = ys.reduce((a, r, i) => (r == null ? a : i), -1);
      this.draw(ys.map((y, i) => (y == null ? null : { y, amp: envelope(i, last), tone: i >= last - 1 ? "lit" : "trail" })), { instant: true });
    };
    this.host.addEventListener("pointerdown", (e) => {
      if (!this.sketchOn || e.target.closest("button")) return;
      e.preventDefault();
      this.stopDemo(); drawing = true; ys = Array(this.cols).fill(null);
      try { this.host.setPointerCapture(e.pointerId); } catch { /* fine */ }
      onStart?.();
      const [c, y] = at(e); if (c >= 0 && c < this.cols) ys[c] = y; paint();
    });
    this.host.addEventListener("pointermove", (e) => {
      if (!drawing) return;
      const [c, y] = at(e);
      if (c < 0 || c >= this.cols) return;
      // fill skipped columns so a fast stroke stays one line
      const prev = ys.reduce((a, v, i) => (v == null || i >= c ? a : i), -1);
      if (prev >= 0 && c - prev > 1) for (let i = prev + 1; i < c; i++) ys[i] = ys[prev] + (y - ys[prev]) * ((i - prev) / (c - prev));
      ys[c] = y; paint();
    });
    const up = () => {
      if (!drawing) return;
      drawing = false;
      if (ys.filter((r) => r != null).length >= 3) onDone?.(ys.map((y) => (y == null ? null : Math.round(y * (this.rows - 1)))), ys);
    };
    this.host.addEventListener("pointerup", up);
    this.host.addEventListener("pointercancel", up);
  }
}

// a speech-like loudness envelope for drawn patterns: syllable pulses, softer at the edges
export function envelope(i, last) {
  if (i === last) return 0.3;
  const edge = Math.min(1, (i + 1) / 2.5, (last - i + 1) / 2.5);
  const h = Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;      // a fixed, irregular texture
  return Math.max(0.14, (0.3 + 0.45 * Math.abs(Math.sin(i * 1.1 + 0.4)) + 0.3 * h) * edge);
}
// the loudness of "pai-se aa ga-ye": five syllables, each a swell with a dip between, "aa" held longest
const SYLLABLES = [[0.06, 0.85, 0.055], [0.22, 0.5, 0.05], [0.42, 0.95, 0.09], [0.64, 0.62, 0.05], [0.86, 0.55, 0.06]];
function spoken(p, q) {
  let a = 0.08;
  SYLLABLES.forEach(([c, h, w], k) => { const hh = q && k === 4 ? 0.75 : h; a = Math.max(a, hh * Math.exp(-(((p - c) / w) ** 2))); });
  return Math.min(1, a);
}
function median(a) { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }
function percentile(a, p) { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]; }
function adaptiveBand(frames) {
  const v = frames.map((f) => f.st).filter((x) => x != null);
  return v.length < 8 ? null : [percentile(v, 15), percentile(v, 85)];
}
// join short unvoiced gaps (a consonant, a breath) so one phrase reads as one line
function fillGaps(vals, maxGap) {
  const out = [...vals];
  for (let i = 0; i < out.length;) {
    if (out[i] != null) { i++; continue; }
    let j = i; while (j < out.length && out[j] == null) j++;
    if (i > 0 && j < out.length && j - i <= maxGap) for (let k = i; k < j; k++) out[k] = out[i - 1] + (out[j] - out[i - 1]) * ((k - i + 1) / (j - i + 1));
    i = j;
  }
  return out;
}
// continuous height (0 top .. 1 bottom): the speaker's normal band sits in the middle
export function toY(vals, band) {
  if (!band) {
    const v = vals.filter((x) => x != null);
    if (!v.length) return vals.map(() => null);
    band = [Math.min(...v), Math.max(...v)];
  }
  const [lo, hi] = band, span = Math.max(1.4, hi - lo), mid = (lo + hi) / 2;
  const top = mid + span * 0.8, bottom = mid - span * 0.8;
  return vals.map((x) => (x == null ? null : Math.max(0, Math.min(1, (top - x) / (top - bottom)))));
}
// rows: above the speaker's normal band at the top, inside in the middle, below at the bottom
export function toRows(vals, band, rows = 3) {
  return toY(vals, band).map((y) => (y == null ? null : Math.round(y * (rows - 1))));
}
// does a drawn or measured row pattern end high (a question) or low (a statement)?
export function readEnd(rows) {
  const v = rows.map((r, i) => [i, r]).filter(([, r]) => r != null);
  if (v.length < 3) return "unclear";
  const tail = v.slice(-Math.max(2, Math.round(v.length * 0.2))).map(([, r]) => r);
  const body = v.slice(0, -tail.length).map(([, r]) => r);
  const d = median(body) - median(tail);   // rows count down, so up is positive
  return d >= 1 ? "question" : d <= -1 ? "statement" : tail[tail.length - 1] === 0 ? "question" : "statement";
}
