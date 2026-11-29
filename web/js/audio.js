// Microphone, live pitch, WAV encoding and optional browser speech recognition.
// Everything runs in the browser; only the finished WAV goes to Lehja.
import { asrErrorText, deviceModel, hasBrowserAsr, serverStt, useLiveAsr, wordsAfter, wordsPref } from "./words.js";

// YIN-style pitch on the analyser buffer: fast enough for 60 fps, good enough to draw.
export function detectPitch(buf, sr, gate = 0.0004) {
  let rms = 0;
  for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
  rms = Math.sqrt(rms / buf.length);
  if (rms < gate) return { f0: null, rms };   // the gate follows the room: distant and quiet voices still count
  const minLag = Math.floor(sr / 500), maxLag = Math.floor(sr / 70), N = Math.min(1024, buf.length - maxLag);
  const d = new Float32Array(maxLag + 2);
  let run = 0, best = -1;
  for (let lag = 1; lag <= maxLag; lag++) {
    let s = 0;
    for (let i = 0; i < N; i++) { const x = buf[i] - buf[i + lag]; s += x * x; }
    run += s; d[lag] = run ? (s * lag) / run : 1;
    if (lag >= minLag && best < 0 && d[lag] < 0.15) {
      while (lag + 1 <= maxLag) {
        let s2 = 0;
        for (let i = 0; i < N; i++) { const x = buf[i] - buf[i + lag + 1]; s2 += x * x; }
        const run2 = run + s2, d2 = (s2 * (lag + 1)) / run2;
        if (d2 >= d[lag]) break;
        lag++; run = run2; d[lag] = d2;
      }
      best = lag; break;
    }
  }
  if (best < 0) return { f0: null, rms };
  const a = d[best - 1] || d[best], b = d[best], c = d[best + 1] || d[best];
  const shift = (a - c) / (2 * (a - 2 * b + c) || 1);
  return { f0: sr / (best + (isFinite(shift) ? shift : 0)), rms };
}
export const semitones = (f0) => 12 * Math.log2(f0 / 100);

// iPhone and iPad (iPadOS reports itself as a Mac with touch)
export const IOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

// ONE audio context for the whole page. iOS allows only a few, and only lets one run if it
// is created or resumed inside the tap itself: unlockAudio() is called synchronously from the
// press handler, before any await, so the context is running when the microphone opens.
let ctxShared = null;
export function audioCtx() {
  if (!ctxShared || ctxShared.state === "closed") ctxShared = new (window.AudioContext || window.webkitAudioContext)();
  return ctxShared;
}
export function unlockAudio() {
  const c = audioCtx();
  if (c.state !== "running") c.resume().catch(() => {});
  return c;
}

// Which microphone. Laptops often list virtual inputs (Stereo Mix, AudioRelay, VB-Cable, Voicemeeter,
// NVIDIA Broadcast...) that deliver silence unless their app is running; if one of those is the
// default, lehja hears nothing. The person can pick a microphone in "Check this device"; otherwise
// lehja uses the default and moves to a physical microphone when the default is a virtual one.
export const VIRTUAL_MIC = /virtual|stereo mix|what u hear|wave out|audiorelay|cable|voicemeeter|vb-audio|loopback|blackhole|soundflower|broadcast|krisp|obs/i;
export const micPref = {
  get() { try { return localStorage.getItem("lehja.mic") || ""; } catch { return ""; } },
  set(v) { try { if (v) localStorage.setItem("lehja.mic", v); else localStorage.removeItem("lehja.mic"); } catch { /* private mode */ } },
};
export async function listMics() {
  const all = (await navigator.mediaDevices?.enumerateDevices?.().catch(() => [])) || [];
  return all.filter((d) => d.kind === "audioinput");
}
// the microphone the system and the browser use by default: live words always listen to this one
export async function defaultMic() {
  const mics = await listMics();
  return mics.find((d) => d.deviceId === "default") || mics[0] || null;
}

// The microphone stays open for a short while after a take, so the next take starts at
// once and the first syllable is not lost to the permission and start-up delay.
let shared = null, closeTimer = 0;
export function dropStream() { shared?.getTracks().forEach((t) => t.stop()); shared = null; }
// Capture the way voice apps do: the platform's echo cancellation, noise suppression and
// automatic gain ON. That is what lets a phone or laptop hear someone at arm's length or across
// a desk instead of only at the lips. Pitch and timing do not care about gain; lehja brings every
// take to one speech level and reads loudness against the speaker's own normal.
const CAPTURE = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 };
async function openStream(deviceId = micPref.get()) {
  clearTimeout(closeTimer);
  // reuse only a stream that is still really delivering sound (iOS mutes tracks in the background)
  if (shared && shared.getTracks().every((t) => t.readyState === "live" && t.enabled && !t.muted)
      && (!deviceId || shared.getAudioTracks()[0]?.getSettings?.().deviceId === deviceId)) return shared;
  dropStream();
  if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error("insecure"), { name: "SecurityError" });
  const audio = deviceId ? { ...CAPTURE, deviceId: { exact: deviceId } } : CAPTURE;
  try { shared = await navigator.mediaDevices.getUserMedia({ audio }); }
  catch (err) {
    if (!deviceId || (err?.name !== "OverconstrainedError" && err?.name !== "NotFoundError")) throw err;
    micPref.set("");                                   // the chosen microphone is gone: use the default
    shared = await navigator.mediaDevices.getUserMedia({ audio: CAPTURE });
  }
  // the default is a virtual input: switch to a physical microphone if there is one
  const label = shared.getAudioTracks()[0]?.label || "";
  if (!deviceId && VIRTUAL_MIC.test(label)) {
    const real = (await listMics()).find((d) => d.label && !VIRTUAL_MIC.test(d.label) && d.deviceId !== "default" && d.deviceId !== "communications");
    if (real) { dropStream(); shared = await navigator.mediaDevices.getUserMedia({ audio: { ...CAPTURE, deviceId: { exact: real.deviceId } } }); }
  }
  return shared;
}
// what is actually open: the device's name and the processing the browser really applied
export const micInfo = () => {
  const t = shared?.getAudioTracks?.()[0];
  return t ? { label: t.label, settings: t.getSettings?.() || {} } : null;
};
function releaseStreamLater() {
  clearTimeout(closeTimer);
  closeTimer = setTimeout(dropStream, 25000);
}
export function micError(err) {
  switch (err?.name) {
    case "NotAllowedError": case "PermissionDeniedError":
      return "The microphone is blocked for this page. Click the icon at the left of the address bar, allow the microphone, then hold the button again.";
    case "NotFoundError": case "OverconstrainedError":
      return "No microphone found. Plug one in, or type your words in the box.";
    case "NotReadableError": case "AbortError":
      return "Another app is using the microphone. Close it (a call, a recorder), then try again.";
    case "SecurityError":
      return "The microphone only works on localhost or https. Open lehja at http://localhost:3000.";
    default:
      return "The microphone did not start. Check it is connected and allowed, then try again.";
  }
}

export class Mic {
  async start(onFrame) {
    this.ctx = unlockAudio();
    this.stream = await openStream();
    // a suspended context records silence: make sure it runs before we listen
    if (this.ctx.state !== "running") await this.ctx.resume().catch(() => {});
    const src = this.src = this.ctx.createMediaStreamSource(this.stream);
    this.an = this.ctx.createAnalyser();
    this.an.fftSize = 2048;
    src.connect(this.an);
    this.proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.proc.onaudioprocess = (e) => this.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(this.proc);
    // the processor must reach the destination to run, but must not play the voice back
    this.mute = this.ctx.createGain(); this.mute.gain.value = 0;
    this.proc.connect(this.mute); this.mute.connect(this.ctx.destination);
    const buf = new Float32Array(this.an.fftSize), t0 = performance.now();
    this.voiced = 0; this.loudest = 0; this.ref = 0.02; this.frames = 0; this.zeroFrames = 0;
    // the room's own level, followed quickly downward and very slowly upward, so the meter and the
    // voice gate sit just above whatever room this is (a quiet bedroom, or a fan and a street)
    this.floor = 0;
    const recent = [];
    const db = (x) => 20 * Math.log10(Math.max(x, 1e-6));
    const loop = () => {
      if (!this.an) return;
      this.an.getFloatTimeDomainData(buf);
      let pk = 0;
      for (let i = 0; i < buf.length; i++) { const v = Math.abs(buf[i]); if (v > pk) pk = v; }
      this.frames++; if (pk === 0) this.zeroFrames++;
      const { f0, rms } = detectPitch(buf, this.ctx.sampleRate, Math.max(0.0004, this.floor * 2));
      this.floor = !this.floor ? rms : rms < this.floor ? this.floor * 0.9 + rms * 0.1 : this.floor * 0.9995 + rms * 0.0005;
      let st = f0 ? semitones(f0) : null;
      // a pitch tracker sometimes jumps an octave for one frame; for drawing, ignore lone jumps
      if (st != null) {
        const ref = recent.length >= 3 ? [...recent].sort((a, b) => a - b)[recent.length >> 1] : st;
        if (Math.abs(st - ref) > 8 && recent.length >= 3) st = null;
        else { recent.push(st); if (recent.length > 7) recent.shift(); this.voiced++; }
      }
      this.loudest = Math.max(this.loudest, rms);
      // the meter in decibels above the room, against this microphone's own loudest so far:
      // a distant voice on a quiet mic still draws a full level, the room's hum draws none
      this.ref = Math.max(this.floor * 4, 0.0015, this.ref * 0.998, rms);
      const span = Math.max(6, db(this.ref) - db(this.floor) - 3);
      const level = Math.max(0, Math.min(1, (db(rms) - db(this.floor) - 3) / span));
      onFrame({ t: (performance.now() - t0) / 1000, st, level });
      this.raf = requestAnimationFrame(loop);
    };
    loop();
  }
  // a stream that delivered nothing but exact zeros: a virtual or muted input
  get silent() { return this.frames > 20 && this.zeroFrames / this.frames > 0.95; }
  async stop() {
    cancelAnimationFrame(this.raf);
    this.an = null;
    if (!this.proc) return { blob: null, seconds: 0, issues: [] };
    for (const n of [this.src, this.an, this.proc, this.mute]) { try { n?.disconnect(); } catch { /* gone */ } }
    this.proc.onaudioprocess = null;
    releaseStreamLater();
    const sr = this.ctx.sampleRate;                       // the shared context stays open for the next take
    const len = this.chunks.reduce((a, c) => a + c.length, 0), all = new Float32Array(len);
    let o = 0;
    for (const c of this.chunks) { all.set(c, o); o += c.length; }
    // the take's quality, checked before anything is sent
    let peak = 0, clipped = 0;
    for (let i = 0; i < all.length; i++) { const a = Math.abs(all[i]); if (a > peak) peak = a; if (a > 0.985) clipped++; }
    const issues = [];
    // only true silence is refused here (a dead or virtual input); a far, faint voice goes to the
    // server, which judges it by how far it stands above the room, not by how loud it is
    if (peak < 0.0003 || this.silent) { issues.push("no_voice"); dropStream(); }   // reopen next time
    else if (this.loudest < 0.0015 && this.loudest < this.floor * 3) issues.push("quiet");
    if (clipped / Math.max(1, all.length) > 0.002) issues.push("clipping");
    const pcm = gainStage(downsample(all, sr, 16000), 16000);
    return { blob: encodeWav(pcm, 16000), pcm, seconds: len / sr, peak, issues };
  }
}
export const ISSUE_TEXT = {
  quiet: "lehja could barely hear you over the room. Speak up a little or come a bit closer.",
  clipping: "That was too loud and the sound distorted. Move back a little from the microphone.",
  no_voice: "The microphone sent pure silence. It may be a virtual input (Stereo Mix, AudioRelay, a cable) or muted. Open Check this device and pick your own microphone.",
};

// Play a pitch contour back as a hummed tune, so the difference can be heard, not only seen.
// values: semitones re 100 Hz (from a pitch track) or rows (0 = top) with {rows: n}.
export function hum(values, { rows = 0, seconds = 1.6, base = 150 } = {}) {
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => v != null);
  if (pts.length < 2) return 0;
  const ctx = unlockAudio();
  const hz = (v) => (rows ? base * 2 ** (((rows - 1) / 2 - v) * 3.5 / 12) : 100 * 2 ** (v / 12));
  const osc = ctx.createOscillator(), lp = ctx.createBiquadFilter(), g = ctx.createGain();
  osc.type = "sawtooth"; lp.type = "lowpass"; lp.frequency.value = 1400; lp.Q.value = 0.7;
  const t0 = ctx.currentTime + 0.03, n = values.length, dt = seconds / n;
  osc.frequency.setValueAtTime(hz(pts[0][1]), t0);
  g.gain.setValueAtTime(0, t0);
  for (const [i, v] of pts) osc.frequency.linearRampToValueAtTime(hz(v), t0 + i * dt);
  // syllable-like envelope; silent where the voice had a gap
  for (let i = 0; i < n; i++) g.gain.linearRampToValueAtTime(values[i] == null ? 0 : 0.11 + 0.05 * Math.sin(i * 1.7), t0 + i * dt + dt * 0.5);
  g.gain.linearRampToValueAtTime(0, t0 + seconds + 0.06);
  osc.connect(lp).connect(g).connect(ctx.destination);
  osc.start(t0); osc.stop(t0 + seconds + 0.1);
  return seconds;
}
export function playBlob(blob) {
  const a = new Audio(URL.createObjectURL(blob));
  a.addEventListener("ended", () => URL.revokeObjectURL(a.src));
  return a.play().catch(() => {});
}

// Before the take becomes 16-bit WAV, bring the voice to a steady level (-20 dBFS for the loudest
// fifth of 20 ms frames, at most +40 dB) with a soft limiter for peaks. A faint, distant voice then
// keeps its detail in 16 bits instead of living in the last few, and the server gets the same level
// from every device and distance.
export function gainStage(x, sr) {
  const hop = Math.max(1, Math.floor(sr / 50)), n = Math.floor(x.length / hop);
  if (n < 5) return x;
  const rms = new Float32Array(n);
  for (let f = 0; f < n; f++) { let s = 0; for (let i = f * hop; i < (f + 1) * hop; i++) s += x[i] * x[i]; rms[f] = Math.sqrt(s / hop); }
  const top = Array.from(rms).sort((a, b) => a - b).slice(-Math.max(1, Math.floor(n / 5)));
  const lvl = top.reduce((a, b) => a + b, 0) / top.length;
  if (lvl < 1e-5) return x;
  const g = Math.min(100, 0.1 / lvl), out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i] * g, a = Math.abs(v);
    out[i] = a <= 0.9 ? v : Math.sign(v) * (0.9 + 0.1 * Math.tanh((a - 0.9) / 0.1));
  }
  return out;
}

export function downsample(buf, from, to) {
  if (from === to) return buf;
  const r = from / to, out = new Float32Array(Math.floor(buf.length / r));
  for (let i = 0; i < out.length; i++) {
    const a = Math.floor(i * r), b = Math.min(buf.length, Math.floor((i + 1) * r));
    let s = 0;
    for (let j = a; j < b; j++) s += buf[j];
    out[i] = s / Math.max(1, b - a);
  }
  return out;
}

export function encodeWav(x, sr) {
  const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) {
    const s = Math.max(-1, Math.min(1, x[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([b], { type: "audio/wav" });
}

// Free browser speech recognition, for the words. Optional: people can always type or dictate.
// Language: Hindi (hi-IN, writes Devanagari plus English words) or Indian English (en-IN).
export const asrLang = {
  get() { try { return localStorage.getItem("lehja.asr") || "hi-IN"; } catch { return "hi-IN"; } },
  set(v) { try { localStorage.setItem("lehja.asr", v); } catch { /* private mode */ } },
};
// the last recognition error on this page, for the device check
export const asrDiag = { last: null, at: 0, starts: 0, results: 0 };
export function recognizer(onText, onFail) {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return null;
  let r = null, done = "", live = "", active = false, endWait = null;
  const make = () => {
    r = new SR();
    r.lang = asrLang.get(); r.continuous = true; r.interimResults = true; r.maxAlternatives = 1;
    r.onresult = (e) => {
      live = ""; asrDiag.results++;
      for (let i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) done += e.results[i][0].transcript + " ";
        else live += e.results[i][0].transcript;
      }
      onText((done + live).trim());
    };
    r.onerror = (e) => {
      asrDiag.last = e.error; asrDiag.at = Date.now();
      // "no-speech" and "aborted" are normal (a pause, our own stop); everything else is a real failure
      if (e.error !== "no-speech" && e.error !== "aborted") { active = false; onFail?.(e.error); }
    };
    // phones end recognition after a pause: start it again while the person is still talking
    r.onend = () => {
      if (active) { try { r.start(); } catch { /* starting */ } }
      else if (endWait) { endWait(); endWait = null; }
    };
  };
  return {
    begin() {
      done = ""; live = ""; active = true;
      make();
      try { r.start(); asrDiag.starts++; } catch (err) { asrDiag.last = "start: " + (err?.name || "error"); }
    },
    // stop, and wait (up to 1.5 s) for the last words, which phones deliver late
    end() {
      active = false;
      return new Promise((res) => {
        endWait = () => { if (live && !done.includes(live)) onText((done + live).trim()); res(); };
        try { r?.stop(); } catch { res(); }
        setTimeout(() => { if (endWait) { endWait(); endWait = null; } }, 1500);
      });
    },
  };
}

// Hold to speak, or tap once to start and tap again to stop (easier on phones).
// Space or Enter work too; `hotkey()` returning true lets Space work from anywhere on the screen.
export function holdToSpeak(el, { onStart, onFrame, onDone, onError, textInput, hotkey }) {
  const mic = new Mic();
  let asrFailed = false, asrOn = false, asrHeard = false, stolen = false, emptyTakes = 0;
  // Words and voice together, on every device. Some phones hand the one microphone to speech
  // recognition and silence the recording; lehja watches for that, rescues the take, and only
  // after two collisions in a row on this device does it switch to "voice first, words from the box".
  // v2: the first version also counted a Windows virtual default microphone as a collision and
  // switched live words off for good on laptops; now only a recording that was really muted counts
  const LS = "lehja.asrConflicts2";
  try { localStorage.removeItem("lehja.asrConflicts"); } catch { /* private mode */ }
  const conflicts = () => { try { return +(localStorage.getItem(LS) || 0); } catch { return 0; } };
  const setConflicts = (n) => { try { localStorage.setItem(LS, String(n)); } catch { /* private mode */ } };
  const asr = textInput && hasBrowserAsr() ? recognizer(
    (t) => { if (t) asrHeard = true; textInput.value = t; textInput.dispatchEvent(new Event("input")); },
    (why) => {
      if (asrFailed) return;
      asrFailed = true;
      // the words will still be fetched after the take (server or device) when they can be
      onError?.(asrErrorText(why));
    }) : null;
  let serverReady = false;
  serverStt().then((s) => { serverReady = s.ready; });
  let live = false, busy = false, starting = null, viaKey = false, downAt = 0, latched = false, maxTimer = 0;
  const hint = (t) => { el.dataset.hint = t; el.setAttribute("aria-pressed", String(!!t)); };
  const down = async (e) => {
    e?.preventDefault?.();
    unlockAudio();                                        // inside the tap, before any await (iOS)
    if (busy || el.disabled) return;
    if (live) { if (latched) up(e, true); return; }      // second tap: stop
    try { onStart?.(); } catch { return; }                // onStart may refuse (e.g. no name yet)
    live = true; latched = false; downAt = performance.now(); asrHeard = false; stolen = false;
    el.dataset.state = "live";
    asrFailed = false;
    const useAsr = !!asr && conflicts() < 2 && useLiveAsr(serverReady);
    // Safari only starts recognition inside the tap itself, so there it starts now;
    // everywhere else the recording opens first and recognition joins it a moment later
    if (useAsr && IOS) { asr.begin(); asrOn = true; }
    starting = (async () => {
      await mic.start((f) => { el.style.setProperty("--lvl", f.level.toFixed(3)); onFrame?.(f); });
      if (useAsr && !IOS && live) { asr.begin(); asrOn = true; }
      // if recognition takes the microphone away mid-take, let it go and keep the voice
      const tr = mic.stream?.getAudioTracks?.()[0];
      if (tr) tr.onmute = () => { if (asrOn && live) { stolen = true; asr.end(); asrOn = false; } };
    })();
    clearTimeout(maxTimer);
    maxTimer = setTimeout(() => live && up(null, true), 30000);   // one turn, not a monologue
    try { await starting; } catch (err) {
      live = false; el.dataset.state = "idle"; starting = null; hint("");
      onError?.(micError(err));
    }
  };
  const up = async (e, force = false) => {
    e?.preventDefault?.();
    if (!live) return;
    // a quick tap, or a touch the browser cancelled: keep recording until the next tap
    if (!force && !viaKey && performance.now() - downAt < 450) { latched = true; hint("Tap again to stop"); return; }
    live = false; busy = true; latched = false; hint(""); clearTimeout(maxTimer);
    el.dataset.state = "busy"; el.style.setProperty("--lvl", 0);
    try {
      try { await starting; } catch { return; }
      const asrRan = asrOn || stolen;
      const words = asrOn ? asr.end() : null;
      asrOn = false;
      const take = await mic.stop();
      await words;                                        // the last words, which arrive late on phones
      if (take.seconds < 0.5) onError?.("That was too short. Say the whole sentence, then let go (or tap again).");
      else if (take.issues.includes("no_voice") && asrHeard && stolen) {
        // recognition got the words but the recording came out silent: the device would not share the mic
        const n = conflicts() + 1;
        setConflicts(n);
        onError?.(n >= 2
          ? "This device will not let speech recognition and recording share the microphone. From now on lehja records your voice first; the words it heard are in the box, and you can type or dictate them."
          : "The words came through, but this device silenced the recording. Say it once more: lehja keeps the words.");
      }
      else if (take.issues.includes("no_voice")) onError?.(ISSUE_TEXT.no_voice);
      else {
        if (asrHeard && conflicts()) setConflicts(0);     // both worked together: forget past collisions
        // the voice came through but live recognition heard nothing: say why, once or twice, not every take
        if (asrRan && !asrHeard && !asrFailed && ++emptyTakes <= 2) explainEmptyWords();
        // no words yet: ask the server, or this device, before analysing. The voice is kept either way.
        if (textInput && !textInput.value.trim()) {
          const w = await wordsAfter(take, { lang: asrLang.get(), onStatus: (t) => { el.dataset.hint = t; } }).catch(() => null);
          el.dataset.hint = "";
          if (w?.text) { textInput.value = w.text; textInput.dataset.source = w.source; textInput.dispatchEvent(new Event("input")); }
        } else if (textInput && asrHeard) textInput.dataset.source = "browser";
        await onDone(take.blob, take);
      }
    } catch (err) {
      onError?.("Something went wrong with that recording. Try again.");
      console.error(err);
    } finally { busy = false; starting = null; el.dataset.state = "idle"; }
  };
  el.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    try { el.setPointerCapture(e.pointerId); } catch { /* synthetic or already released pointer */ }
    down(e);
  });
  el.addEventListener("pointerup", (e) => up(e));
  // a cancelled touch (the browser took it for a scroll) must not cut the sentence: latch instead
  el.addEventListener("pointercancel", () => { if (live) { latched = true; hint("Tap again to stop"); } });
  el.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { viaKey = true; down(e); } });
  el.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") { up(e, true); viaKey = false; } });
  el.addEventListener("contextmenu", (e) => e.preventDefault());
  el.addEventListener("selectstart", (e) => e.preventDefault());
  if (hotkey) {
    const typing = (t) => t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON|A)$/.test(t.tagName));
    document.addEventListener("keydown", (e) => {
      if (e.code !== "Space" || e.repeat || e.target === el || typing(e.target) || !hotkey()) return;
      viaKey = true; down(e);
    });
    document.addEventListener("keyup", (e) => { if (e.code === "Space" && viaKey && e.target !== el) { up(e, true); viaKey = false; } });
  }
}

// Live recognition heard nothing although the recording has a voice. In Chrome on a computer the
// speech service always listens to the system's default microphone, not the one lehja records
// from, so a virtual or muted default (Stereo Mix, AudioRelay, a headset that is not worn) gives
// a clean recording and no words. Say which microphone that is and what to do.
async function explainEmptyWords() {
  const toast = window.lehjaToast || ((t) => console.warn(t));
  const code = asrDiag.last;
  let msg;
  if (code && code !== "no-speech" && code !== "aborted") msg = asrErrorText(code);
  else {
    const def = await defaultMic().catch(() => null);
    const name = def?.label ? def.label.replace(/^Default - /, "") : "";
    const win = /windows/i.test(navigator.userAgent);
    msg = (name ? `Live words listen to the system default microphone (${name}), and it heard nothing. ` : "Live words heard nothing, although your voice was recorded. ")
      + (win ? "Set your own microphone as the default in Windows Settings, System, Sound, Input, then reload. " : "Set your own microphone as the system default, then reload. ")
      + (deviceModel.supported() ? "Or pick Words: on this device next to the words box: private, and it uses the same microphone as the recording." : "You can also type the words.");
  }
  toast(msg, 9000);
}
