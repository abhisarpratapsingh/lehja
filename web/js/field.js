// The field: a lattice of dots on one canvas behind every page.
//
// It is the ground the voice is drawn on, not the voice itself (that is tray.js, the
// melted ink nodes). The field drifts slowly like a halftone print, leans toward the
// cursor, makes room around voice bands, and answers lehja's decisions with ripples:
// ink for a clean record, turmeric for a question or an unclear yes, sindoor for risk.
// On the calibration screen it fills four rings around the button, one per line read.
// It never says anything the text does not also say, so the canvas is aria-hidden.
//
// It stays alive with Reduce Motion on (people asked for that): the motion is slow and small,
// nothing flashes or slides, and a touch or a voice only swells the dots it reaches. It draws at
// about 25 frames a second when nothing is happening and stops while the page is hidden.
const C = { ink: [28, 28, 27], haldi: [243, 139, 43], sindoor: [179, 38, 30] };  // ink, the mark's orange, sindoor
const TONE = { lit: C.ink, q: C.haldi, risk: C.sindoor };
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a.toFixed(3)})`;
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

class Sp {
  constructor(v = 0, k = 150, c = 20) { this.v = v; this.t = v; this.vel = 0; this.k = k; this.c = c; }
  to(t) { this.t = t; }
  step(dt) {
    const a = -this.k * (this.v - this.t) - this.c * this.vel;
    this.vel += a * dt; this.v += this.vel * dt;
    if (Math.abs(this.v - this.t) < 5e-4 && Math.abs(this.vel) < 5e-4) { this.v = this.t; this.vel = 0; }
  }
  get moving() { return this.v !== this.t || this.vel !== 0; }
}

export class Field {
  constructor() {
    this.loop = this.loop.bind(this);
    this.cv = document.createElement("canvas");
    this.cv.className = "field";
    this.cv.setAttribute("aria-hidden", "true");
    document.body.prepend(this.cv);
    this.ctx = this.cv.getContext("2d");
    this.route = "hear"; this.quiet = []; this.orb = null; this.progress = 0;
    this.ripples = [];
    this.level = new Sp(0, 260, 26);
    this.ptr = { x: -1e4, y: -1e4, sp: new Sp(0, 90, 16) };
    this.t0 = performance.now(); this.last = this.t0;
    this.resize();
    addEventListener("resize", () => this.resize(), { passive: true });
    const at = (x, y) => { this.ptr.x = x; this.ptr.y = y; this.ptr.sp.to(1); this.wake(); };
    addEventListener("pointermove", (e) => at(e.clientX, e.clientY), { passive: true });
    document.addEventListener("pointerleave", () => this.ptr.sp.to(0));
    // phones: a finger lights the dots under it while it moves, and a tap sends a small ripple
    addEventListener("touchmove", (e) => { const t = e.touches[0]; if (t) at(t.clientX, t.clientY); }, { passive: true });
    addEventListener("touchend", () => setTimeout(() => this.ptr.sp.to(0), 350), { passive: true });
    addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      at(e.clientX, e.clientY);
      this.ripple({ x: e.clientX, y: e.clientY }, "lit", { amp: 0.35, speed: 520, life: 0.9 });
    }, { passive: true });
    document.addEventListener("visibilitychange", () => !document.hidden && this.wake());
    addEventListener("scroll", () => this.wake(), { passive: true });
  }

  resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    this.w = innerWidth; this.h = innerHeight;
    this.cv.width = Math.round(this.w * dpr); this.cv.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.S = this.w < 560 ? 26 : this.w < 1000 ? 30 : 34;
    this.wake();
  }

  // ------------------------------------------------------------ API
  setRoute(name) { this.route = name; this.progress = 0; this.wake(); }
  // elements the ground makes room around (voice bands), and the button the mic ring circles
  focus({ quiet = [], orb = null } = {}) { this.quiet = quiet.filter(Boolean); this.orb = orb; this.wake(); }
  setLevel(l) { this.level.to(l); this.wake(); }
  setProgress(n) { this.progress = n; this.wake(); }
  ripple(from, tone = "lit", { amp = 0.7, speed = 900, life = 1.6 } = {}) {
    if (!from) return;
    let x, y;
    if (from instanceof Element) { const r = from.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top + r.height / 2; }
    else ({ x, y } = from);
    this.ripples.push({ x, y, sy: scrollY, t: this.now(), tone, amp, speed, life });
    if (this.ripples.length > 8) this.ripples.shift();
    this.wake();
  }

  // ------------------------------------------------------------ loop
  now() { return (performance.now() - this.t0) / 1000; }
  wake() {
    if (document.hidden) return;
    if (this.idle) { clearTimeout(this.idle); this.idle = 0; }
    if (!this.raf) this.raf = requestAnimationFrame(this.loop);
  }
  loop(ts) {
    this.raf = 0;
    if (document.hidden) return;                       // hidden page: no drawing at all
    const dt = Math.min(0.033, (ts - this.last) / 1000 || 0.016);
    this.last = ts;
    const t = this.now();
    this.level.step(dt); this.ptr.sp.step(dt);
    this.ripples = this.ripples.filter((r) => t - r.t < r.life + 1.2);
    const busy = this.level.moving || this.ptr.sp.moving || this.ripples.length > 0;
    this.draw(t);
    // moving: every frame; idle: the slow drift at ~25 fps, on a timer so the browser can rest
    if (busy) this.raf = requestAnimationFrame(this.loop);
    else this.idle = setTimeout(() => { this.idle = 0; this.wake(); }, 40);
  }

  draw(t) {
    const { ctx, w, h, S } = this;
    ctx.clearRect(0, 0, w, h);
    const tt = t;
    const holes = this.quiet.filter((el) => el.isConnected && el.offsetParent).map((el) => el.getBoundingClientRect());
    const orb = this.orb?.isConnected && this.orb.offsetParent ? this.orb.getBoundingClientRect() : null;
    const ox = orb ? orb.left + orb.width / 2 : 0, oy = orb ? orb.top + orb.height / 2 : 0, oR = orb ? orb.width / 2 : 0;
    const rips = this.ripples.map((r) => ({ ...r, y: r.y - (scrollY - r.sy), front: (t - r.t) * r.speed, fade: Math.exp(-(t - r.t) / r.life) }));
    const ptrK = this.ptr.sp.v, px = this.ptr.x, py = this.ptr.y, lvl = this.level.v;
    const plain = new Path2D(), tinted = [];
    const off = S / 2 - (((scrollY % S) + S) % S);
    for (let y = off; y < h + S; y += S) {
      const gy = Math.round((y + scrollY - S / 2) / S);
      for (let k = 0, x = S / 2; x < w + S; k++, x += S) {
        // make room: no ground under a voice band, so the voice reads cleanly
        let hole = 1;
        for (const b of holes) {
          const dx = Math.max(b.left - x, 0, x - b.right), dy = Math.max(b.top - y, 0, y - b.bottom);
          hole = Math.min(hole, clamp(Math.hypot(dx, dy) / (S * 1.6), 0, 1));
        }
        if (hole < 0.05) continue;
        // halftone drift: two slow interfering waves
        const n = 0.5 + 0.5 * Math.sin(k * 0.21 + gy * 0.13 + tt * 0.22) * Math.cos(k * 0.09 - gy * 0.27 - tt * 0.16);
        let r = (0.7 + 0.85 * n) * hole, a = (0.06 + 0.09 * n) * hole, col = null, ck = 0;
        if (ptrK > 0.01) { const d = Math.hypot(x - px, y - py); if (d < 150) { const q = (1 - d / 150) ** 2 * ptrK; r += 1.8 * q; a += 0.18 * q; } }
        for (const rp of rips) {
          const d = Math.hypot(x - rp.x, y - rp.y), q = Math.exp(-(((d - rp.front) / 80) ** 2)) * rp.fade * rp.amp;
          if (q > 0.02) { r += 2.8 * q; a += 0.45 * q; if (q > ck) { ck = q; col = TONE[rp.tone]; } }
        }
        if (orb && lvl > 0.01) {     // the microphone level, as a ring of nodes round the button
          const d = Math.hypot(x - ox, y - oy), R0 = oR + 16 + lvl * 100;
          const q = Math.exp(-(((d - R0) / 20) ** 2)) * Math.min(1, lvl * 1.8); r += 2.2 * q; a += 0.35 * q;
        }
        if (this.route === "calibrate" && orb) {   // four rings, one per line read
          const d = Math.hypot(x - ox, y - oy);
          for (let i = 0; i < 4; i++) {
            const q = Math.exp(-(((d - (oR + 44 + i * S * 1.1)) / (S * 0.3)) ** 2));
            if (q < 0.05) continue;
            if (i < this.progress) { r += 1.5 * q; a += 0.25 * q; }
            else if (i === this.progress) { r += (0.4 + 0.4 * Math.sin(tt * 3)) * q; a += 0.07 * q; }
            break;
          }
        }
        if (this.route === "build") { const q = Math.max(0, Math.sin(x * 0.012 - tt * 1.4 + Math.sin(y * 0.02) * 0.6)) ** 8; r += 1.1 * q; a += 0.08 * q; }
        a = clamp(a, 0, 0.85);
        if (col && ck > 0.06) tinted.push([x, y, r, rgba(mix(C.ink, col, clamp(ck * 1.5, 0, 1)), a)]);
        else { plain.moveTo(x + r, y); plain.arc(x, y, Math.max(0.3, r), 0, Math.PI * 2); }
      }
    }
    ctx.fillStyle = rgba(C.ink, 0.2); ctx.fill(plain);
    for (const [x, y, r, fill] of tinted) { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = fill; ctx.fill(); }
  }
}
