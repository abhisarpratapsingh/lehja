// lehja web app. ES modules, no build step, works offline.
import { asrLang, downsample, encodeWav, holdToSpeak, hum, IOS, ISSUE_TEXT, playBlob, recognizer, unlockAudio } from "./audio.js";
import { Field } from "./field.js";
import { initLab } from "./lab.js";
import { envelope, readEnd, Tray } from "./tray.js";
import { chain, circle } from "./ink.js";
import { initWordSources, openDeviceCheck } from "./device.js";

const $ = (s, el = document) => el.querySelector(s);
const API = "/api";
const MQ = matchMedia("(prefers-reduced-motion: reduce)");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
async function api(path, body) {
  const r = await fetch(API + path, body ? { method: "POST", body } : undefined);
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json();
}
let toastTimer;
function toast(msg, ms = 5200) {
  const t = $("#toast");
  t.textContent = msg; t.classList.add("on");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("on"), ms);
}

// One quiet lattice behind every screen (field.js); voices are drawn by trays (tray.js).
const field = new Field();
window.lehja = { field }; // handy for debugging in the console
let currentView = "hear";

// ---------- what lehja heard, in plain words ----------
const HEARD = {
  question: (s) => (s.label.endsWith("question") ? "Asked a question" : null),
  hesitation: (s) => (s.label === "hesitant" ? "Hesitant" : null),
  agreement: (s) => ({ reluctant: "Reluctant yes", confused: "Unsure yes" })[s.label] || null,
  mismatch: (s) => ({ sarcastic: "Words and voice disagree", resigned: "Giving up, not agreeing" })[s.label] || null,
  flat: (s) => (s.label === "flat_resigned" ? "Flat, drained voice" : null),
  heated: (s) => (s.label === "heated" ? "Strain rising" : null),
  scripted: (s) => (s.label === "reading" ? "Sounds read out" : null),
  second_voice: (s) => (s.label === "second_voice" ? "Another voice nearby" : null),
  risk_phrase: () => "Risk words",
};
function heard(analysis, min = 0.55) {
  const out = [];
  for (const [k, s] of Object.entries(analysis.signals || {})) {
    if (s.p < min || !HEARD[k]) continue;
    const name = HEARD[k](s);
    if (name) out.push({ key: k, name, p: s.p, why: s.why || [] });
  }
  return out.sort((a, b) => b.p - a.p);
}
const POLICY = {
  question_not_confirmation: "Answered the question instead of logging a yes",
  unclear_yes: "Asked for the answer in their own words",
  low_energy: "Checked in, because the voice sounded drained",
  hesitant: "Slowed down and simplified",
  coached_or_reading: "Asked if they can speak freely",
  risk_words: "Paused the risky step",
  escalating: "Handed to a person",
  heated: "Lowered the pressure",
};
function isQuestion(a) { return (a.signals?.question?.label || "").endsWith("question") && a.signals.question.p >= 0.55; }
function tone(a) {
  const sig = a.signals || {};
  return {
    question: isQuestion(a),
    risk: (sig.risk_phrase?.p || 0) >= 0.5,
    doubt: ["reluctant", "confused"].includes(sig.agreement?.label) || (sig.flat?.p || 0) >= 0.65 || (sig.hesitation?.p || 0) >= 0.6,
  };
}
const rippleFrom = (tray, t) => {
  const at = tray.tip();
  if (at) setTimeout(() => field.ripple(at, t.risk ? "risk" : t.question || t.doubt ? "q" : "lit", { amp: t.question || t.risk ? 1 : 0.5, speed: t.risk ? 1200 : 950 }), 500);
};

// ---------- speakers ----------
let speakers = [];
// Voice profiles live on this device (localStorage), so lehja works on serverless hosts
// and a voice never has to be stored on a server. Profiles saved on a self-hosted server
// (older calibrations) still appear and are used by name.
const voices = {
  all() { try { return JSON.parse(store.get("lehja.voices") || "{}"); } catch { return {}; } },
  save(id, v) { const all = this.all(); all[id] = v; store.set("lehja.voices", JSON.stringify(all)); },
  remove(id) { const all = this.all(); delete all[id]; store.set("lehja.voices", JSON.stringify(all)); },
};
function withVoice(fd) {
  const v = speakers.find((s) => s.speaker_id === speaker());
  if (v?.baseline) fd.append("baseline", JSON.stringify(v.baseline));
  else if (v) fd.append("speaker_id", v.speaker_id);
  return fd;
}
async function loadSpeakers(select) {
  const server = await api("/speakers").catch(() => []);
  const local = Object.entries(voices.all()).map(([speaker_id, v]) => ({ speaker_id, ...v }));
  speakers = [...local, ...server.filter((s) => !local.some((l) => l.speaker_id === s.speaker_id))];
  const sel = $("#speaker");
  sel.innerHTML = `<option value="">Any voice</option>` + speakers.map((s) => `<option value="${esc(s.speaker_id)}">${esc(s.speaker_id)}, ${s.card.pitch_hz} Hz</option>`).join("");
  sel.value = select ?? store.get("lehja.speaker") ?? "";
  if (!speakers.some((s) => s.speaker_id === sel.value)) sel.value = "";
}
$("#speaker").addEventListener("change", (e) => store.set("lehja.speaker", e.target.value));
const speaker = () => $("#speaker").value;
const band = () => speakers.find((s) => s.speaker_id === speaker())?.band || null;

// ---------- router with view transitions ----------
const screens = ["hear", "tracks", "call", "calibrate", "lab", "build"];
const QUIET = { hear: ["#hearBand", "#hearKey"], call: ["#callBand", "#callKey"], calibrate: ["#calBand", "#calKey"], lab: ["#labBand", "#labKey"] };
const enter = {};
function route() {
  // "#try" style hashes are in-page anchors, not screens
  if (location.hash && !location.hash.startsWith("#/")) { document.getElementById(location.hash.slice(1))?.scrollIntoView({ behavior: MQ.matches ? "auto" : "smooth" }); return; }
  const [name, arg] = location.hash.replace(/^#\/?/, "").split("/");
  const view = screens.includes(name) ? name : "hear";
  const swap = () => {
    document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("on", s.id === view));
    document.querySelectorAll(".nav a").forEach((a) => a.setAttribute("aria-current", a.dataset.route === (view === "call" ? "tracks" : view) ? "page" : "false"));
    scrollTo({ top: 0, behavior: "instant" });
    currentView = view;
    field.setRoute(view);
    const [b, o] = QUIET[view] || [];
    field.focus({ quiet: b ? [$(b)] : [], orb: o ? $(o) : null });
    enter[view]?.(arg);
  };
  if (document.startViewTransition && !MQ.matches) document.startViewTransition(swap).finished.catch(() => {});
  else swap();
}
addEventListener("hashchange", route);
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-scroll]");
  if (!a) return;
  e.preventDefault();
  if (currentView !== "hear") { location.hash = "#/hear"; setTimeout(() => $(`#${a.dataset.scroll}`)?.scrollIntoView({ behavior: "smooth" }), 400); }
  else $(`#${a.dataset.scroll}`)?.scrollIntoView({ behavior: MQ.matches ? "auto" : "smooth", block: "start" });
});

// =====================================================================
// MOMENTS: the one moment each call turns on, as a playable tune
// =====================================================================
let scenarioList = [];
async function scenarios() { if (!scenarioList.length) scenarioList = await api("/scenarios"); return scenarioList; }
const visible = new Set();
const io = "IntersectionObserver" in window ? new IntersectionObserver((entries) => {
  for (const e of entries) {
    const m = e.target.__moment;
    if (!m) continue;
    if (e.isIntersecting) { visible.add(m); if (!m.seen) { m.seen = true; setTimeout(() => m.show(), 160 + 220 * m.index); } }
    else visible.delete(m);
  }
}, { threshold: 0.45 }) : null;
// ambient: every few seconds one moment on screen replays its tune, so the list feels alive
setInterval(() => {
  if (document.hidden || !visible.size) return;
  const list = [...visible].filter((m) => !m.busy);
  list[Math.floor(Math.random() * list.length)]?.show();
}, 5200);

function renderMoments(ol, list, { big = false } = {}) {
  ol.innerHTML = list.map((s, i) => {
    const m = s.moment || {};
    return `<li class="moment" style="--i:${i}">
      <button class="m-tune" type="button" aria-label="Hear the tune of “${esc(m.say)}”"><span class="tray-host"></span><span class="m-play" aria-hidden="true">Hear it</span></button>
      <div class="m-body">
        <p class="m-track">${esc(s.track_name)}</p>
        <p class="m-say" lang="hi">“${esc(m.say)}”</p>
        <p class="m-gloss">${esc(m.gloss)}</p>
        ${big ? `<p class="m-situation">${esc(s.situation)}</p>` : ""}
      </div>
      <dl class="m-read">
        <div><dt>Transcript-only agent logged</dt><dd>${esc(m.transcript)}</dd></div>
        <div class="m-lehja"><dt>With lehja</dt><dd>${esc(m.lehja)}</dd></div>
      </dl>
      <a class="m-go" href="#/call/${esc(s.id)}">Play this call<span class="sr"> as ${esc(s.customer)}</span></a>
    </li>`;
  }).join("");
  [...ol.children].forEach((li, i) => {
    const s = list[i], m = s.moment;
    const tray = new Tray(li.querySelector(".tray-host"), { cols: m.tune.length, rows: 3, cell: 56, label: `The tune of “${m.say}”` });
    const end = m.end || "q";
    const state = {
      index: i, seen: false, busy: false,
      show() { this.busy = true; tray.play(m.tune, { end, stagger: 60 }); setTimeout(() => { this.busy = false; }, m.tune.length * 60 + 900); },
    };
    li.__moment = state;
    if (!io) tray.play(m.tune, { end, stagger: 0 }); else io.observe(li);
    li.querySelector(".m-tune").addEventListener("click", () => {
      state.show();
      hum(m.tune, { rows: 3, seconds: 1.5 });
      const at = tray.tip(); if (at) setTimeout(() => field.ripple(at, end, { amp: 0.8, speed: 800 }), m.tune.length * 60);
    });
    li.addEventListener("pointerenter", () => !state.busy && state.show());
  });
}

// =====================================================================
// HEAR IT (landing)
// =====================================================================
const hearTray = new Tray($("#hearTray"), { rows: 5, cell: 48, fit: true, label: "Your voice, drawn as you speak" });
window.lehja.hearTray = hearTray;
// the words: from browser speech recognition, or typed, or dictated by any tool (Wispr Flow,
// a phone keyboard's microphone) into the same field
const hearWords = $("#heroWords");
const hearHasAsr = !!recognizer(() => {});
let typedWords = hearWords.value;
let hearMode = "demo";          // demo | take | sketch
let lastTake = null;            // {blob, track}
let lastRows = null;            // rows currently drawn (for humming and word lifts)

const MEANING = {
  "paise aa gaye": { q: "A question: has the money arrived?", s: "News: the money has arrived." },
};
function setSaid(text, { question = null, rows = null, words = [] } = {}) {
  const said = $("#said");
  const toks = (text || "paise aa gaye").toLowerCase().replace(/[.?!,]+$/, "").split(/\s+/).filter(Boolean);
  const before = $("#punct")?.textContent || ".";
  const next = question === null ? before : question ? "?" : ".";
  const lifts = liftWords(toks, rows);
  said.innerHTML = toks.map((t, i) => {
    const w = words[i], e = w && w.emphasized ? Math.min(1, w.emphasis) : 0;
    return `<span class="w" style="--lift:${lifts[i].toFixed(3)};font-weight:${480 + Math.round(e * 220)}">${esc(t)}</span>`;
  }).join(" ") + `<span class="punct${next === "?" ? " q" : ""}${next !== before ? " flip" : ""}" id="punct">${next}</span>`;
}
// each word rides the tune: its height follows the rows under it (top row = highest)
function liftWords(toks, rows) {
  if (!rows) return toks.map(() => 0);
  const v = rows.map((r, i) => [i, r]).filter(([, r]) => r != null);
  if (!v.length) return toks.map(() => 0);
  const first = v[0][0], last = v[v.length - 1][0], span = Math.max(1, last - first);
  const total = toks.reduce((a, t) => a + t.length + 1, 0);
  let pos = 0;
  const maxRow = Math.max(...v.map(([, r]) => r), 2), mid = maxRow / 2;
  return toks.map((t, i) => {
    const a = first + (pos / total) * span, b = first + ((pos + t.length) / total) * span;
    pos += t.length + 1;
    const inside = v.filter(([c]) => c >= Math.floor(a) && c <= Math.ceil(b)).map(([, r]) => r);
    // the last word is read at its end, where the question lives
    const r = i === toks.length - 1 && inside.length ? inside[inside.length - 1] : inside.length ? inside.reduce((x, y) => x + y, 0) / inside.length : mid;
    return (mid - r) / Math.max(1, mid);
  });
}
function setReadout({ text, question, why, extra = "", isDemo = false }) {
  const key = (text || "").toLowerCase().replace(/[^\p{L}\p{M}\s]/gu, "").trim();
  const meaning = MEANING[key];
  $("#roText").textContent = key || text;
  $("#roTextNote").textContent = isDemo ? "The words come out the same both times." : "Speech-to-text writes no question mark and no tone.";
  $("#roHear").textContent = meaning ? (question ? meaning.q : meaning.s) : question ? "A question." : "A statement.";
  $("#roWhy").innerHTML = esc(why) + extra;
  $("#roLehja").classList.toggle("q", !!question);
}

function startDemo() {
  hearMode = "demo";
  hearTray.demo((q, rows) => {
    if (hearMode !== "demo") return;
    lastRows = rows;
    setTimeout(() => { if (hearMode === "demo") setSaid("paise aa gaye", { question: q, rows }); }, MQ.matches ? 0 : 700);
    setReadout({ text: "paise aa gaye", question: q, isDemo: true, why: q ? "The voice climbs on the last word. That rise is the question mark." : "The voice settles on the last word." });
  });
}
// same words, opposite meaning: the pair on the landing, written on when scrolled into view
const pairShape = (q, n = 16) => Array.from({ length: n }, (_, i) => {
  const p = i / (n - 1), mid = 0.5 + 0.06 * Math.sin(p * 7.5) + 0.04 * p;
  return { y: q ? (p > 0.8 ? mid - ((p - 0.8) / 0.2) ** 1.3 * 0.42 : mid) : (p > 0.78 ? mid + ((p - 0.78) / 0.22) * 0.3 : mid), amp: envelope(i, n - 1), tone: i === n - 1 ? (q ? "q" : "lit") : i > n - 5 ? "lit" : "trail", big: i === n - 1 };
});
const pairs = [[new Tray($("#pairA"), { cols: 16, rows: 5, cell: 56, label: "A statement: the voice settles at the end" }), false],
  [new Tray($("#pairB"), { cols: 16, rows: 5, cell: 56, label: "A question: the voice rises at the end" }), true]];
const pairIO = "IntersectionObserver" in window ? new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting) { pairs.forEach(([t, q], k) => setTimeout(() => { t.draw([], { instant: true }); t.draw(pairShape(q), { stagger: 30 }); }, k * 500)); pairIO.unobserve(e.target); }
}, { threshold: 0.4 }) : null;
if (pairIO) pairIO.observe($(".pair")); else pairs.forEach(([t, q]) => t.draw(pairShape(q), { instant: true }));
$(".pair").addEventListener("click", (e) => {
  const card = e.target.closest(".pair-card"); if (!card) return;
  const [t, q] = pairs[card.classList.contains("q") ? 1 : 0];
  t.draw([], { instant: true }); t.draw(pairShape(q), { stagger: 30 });
  hum(pairShape(q).map((c) => Math.round(c.y * 4)), { rows: 5, seconds: 1.5 });
});

enter.hear = async () => {
  if (hearMode === "demo") startDemo();
  const ol = $("#moments");
  if (!ol.childElementCount) renderMoments(ol, await scenarios());
};

holdToSpeak($("#hearKey"), {
  textInput: hearWords,
  hotkey: () => currentView === "hear",
  onStart() {
    setDraw(false); hearMode = "take"; hearTray.clear(true);
    typedWords = hearWords.value;
    hearWords.value = "";
    $("#roHear").textContent = "Listening..."; $("#roWhy").textContent = "Let go after the last word.";
  },
  onFrame(f) { hearTray.live(f, band()); field.setLevel(f.level); },
  onError(m) { field.setLevel(0); toast(m); },
  async onDone(blob, take) {
    field.setLevel(0);
    if (!hearWords.value.trim()) hearWords.value = typedWords || "paise aa gaye";
    await analyzeHero(blob, hearWords.value.trim(), take);
  },
});

async function analyzeHero(blob, words, take = null) {
  {
    const fd = new FormData();
    fd.append("audio", blob, "turn.wav"); fd.append("transcript", words); withVoice(fd);
    $("#roHear").textContent = "Listening to how you said it...";
    let r;
    try { r = await api("/analyze", fd); } catch { hearTray.clear(); toast("lehja could not read that recording. Hold the button again and speak a little louder."); return; }
    const a = r.analysis;
    if (a.quality === "too_short") { hearTray.clear(); toast("That was too short to hear the tune. Say the whole sentence, then let go."); return; }
    const t = tone(a), q = t.question;
    lastTake = { blob, track: r.pitch_track };
    $("#replayBtn").hidden = false;
    lastRows = hearTray.settle(r.pitch_track, { ...t, band: band() });
    rippleFrom(hearTray, t);
    setSaid(words, { question: q, rows: lastRows, words: a.words });
    const also = heard(a).filter((h) => h.key !== "question");
    const issue = [...(take?.issues || []).map((k) => ISSUE_TEXT[k]), ...(r.take?.issues || []).map((i) => i.text)][0];
    const move = Math.abs(a.features?.final_delta || 0).toFixed(1);
    const why = q ? `Your voice rose ${move} semitones on the last word. That rise is the question mark the transcript leaves out.`
      : `Your voice settled ${move} semitones on the last word. Now say the same words as a question.`;
    setReadout({
      text: words, question: q, why,
      extra: (also.length ? `<span class="ro-also">Also heard: ${esc(also.map((h) => h.name.toLowerCase()).join(", "))}.</span>` : "")
        + (issue ? `<span class="ro-also warn-inline">${esc(issue)}</span>` : "")
        + `<details class="lml-peek"><summary>What the model receives</summary><pre class="code small">${esc(r.lml)}</pre></details>`,
    });
  }
}

// a voice note from anywhere (WhatsApp, a recorder app): decoded here, in the browser,
// so it works on any host without ffmpeg
$("#noteFile").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  if (file.size > 15 * 1024 * 1024) { toast("That file is too big. Send one sentence or a short voice note."); return; }
  setDraw(false); hearMode = "take"; hearTray.clear(true);
  $("#roHear").textContent = "Reading the voice note...";
  try {
    const ctx = unlockAudio();                            // the page's one shared audio context
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    let y = buf.getChannelData(0);
    if (buf.numberOfChannels > 1) { const r = buf.getChannelData(1); y = y.map((v, i) => (v + r[i]) / 2); }
    if (buf.duration > 30) y = y.slice(0, 30 * buf.sampleRate);
    const wav = encodeWav(downsample(y, buf.sampleRate, 16000), 16000);
    if (hearWords.value.trim() === "paise aa gaye") toast("Tip: type what the note says in the words box, so lehja can read the words too.");
    await analyzeHero(wav, hearWords.value.trim());
  } catch {
    toast("This browser could not open that file. Try a WAV, MP3, M4A or OGG voice note.");
    startDemo();
  }
});

// draw a tune: for anyone without a microphone, and to feel the idea with a finger
function setDraw(on) {
  hearTray.sketchOn = on;
  $("#drawBtn").setAttribute("aria-pressed", String(on));
  $("#hearBand").classList.toggle("drawing", on);
  if (on) {
    hearMode = "sketch"; hearTray.clear(true);
    setReadout({ text: "paise aa gaye", question: null, why: "Drag across the dots, left to right. End high or end low." });
    $("#roHear").textContent = "Draw the tune";
  }
}
hearTray.sketch((rows, ys) => {
  const end = readEnd(rows), q = end === "question";
  lastRows = rows; lastTake = null;
  const last = ys.reduce((a, y, i) => (y == null ? a : i), -1);
  hearTray.draw(ys.map((y, i) => (y == null ? null : { y, amp: envelope(i, last), tone: i === last ? (q ? "q" : "lit") : i >= last - 3 ? "lit" : "trail", big: i === last })));
  setSaid("paise aa gaye", { question: q, rows });
  setReadout({ text: "paise aa gaye", question: q, why: q ? "Your tune ends high, so lehja would hear a question. This is a drawing, not a measurement." : "Your tune ends low, so lehja would hear news. This is a drawing, not a measurement." });
  hum(rows, { rows: 5, seconds: 1.4 });
  rippleFrom(hearTray, { question: q });
});
$("#drawBtn").addEventListener("click", () => {
  const on = !hearTray.sketchOn;
  setDraw(on);
  if (!on) startDemo();
});
$("#humBtn").addEventListener("click", () => {
  if (lastTake?.track) {
    const st = lastTake.track.st, step = Math.max(1, Math.floor(st.length / 60));
    hum(st.filter((_, i) => i % step === 0), { seconds: Math.min(3, (lastTake.track.t.at(-1) || 1.5)) });
  } else if (lastRows) hum(lastRows, { rows: 5, seconds: 1.4 });
});
$("#replayBtn").addEventListener("click", () => lastTake?.blob && playBlob(lastTake.blob));

// =====================================================================
// FIVE CALLS
// =====================================================================
enter.tracks = async () => {
  const ol = $("#trackList");
  if (!ol.childElementCount) renderMoments(ol, await scenarios(), { big: true });
};

// =====================================================================
// THE CALL
// =====================================================================
const callTray = new Tray($("#callTray"), { rows: 3, cell: 56, fit: true, label: "Your answer, drawn as you speak" });
let call = null; // {sid, sc, report, ended}
const HOW_ICON = (how) => {
  const h = how.toLowerCase();
  if (h.includes("question")) return "i-rise";
  if (h.includes("whisper") || h.includes("speaks over")) return "i-two";
  if (/hesitant|unsure|drag|pause|flat|tired|trailing|low energy|giving up/.test(h)) return "i-flat";
  if (h.includes("any")) return "i-any";
  return "i-fall";
};

enter.call = async (id) => {
  if (!id) { location.hash = "#/tracks"; return; }
  if (call?.sc.id === id && !call.ended) return;
  const fd = new FormData();
  fd.append("scenario_id", id); withVoice(fd);
  let st;
  try { st = await api("/scenario/start", fd); } catch { toast("That call does not exist. Pick one of the five."); location.hash = "#/tracks"; return; }
  // the call's state travels with every turn; recordings stay in this browser for the evidence report
  call = { sid: st.session_id, state: st.state, sc: st.scenario, report: null, ended: false, clips: [] };
  const sc = st.scenario;
  $("#callTrack").textContent = `${sc.track_name}. ${st.baseline === "personal" ? `Measured against ${speaker()}'s own voice.` : "No voice saved, so lehja learns yours as the call goes on."}`;
  $("#call-h").textContent = sc.title;
  $("#callWho").textContent = `You are ${sc.customer}.`;
  $("#callSituation").textContent = sc.situation;
  $("#callStakes").textContent = `At stake: ${sc.stakes}`;
  for (const lane of ["#stepsText", "#stepsLehja"]) {
    $(lane).style.setProperty("--n", sc.steps.length);
    $(lane).innerHTML = sc.steps.map((s) => `<li data-step="${esc(s.id)}"><span>${esc(s.label)}</span></li>`).join("");
  }
  $("#turns").innerHTML = "";
  $("#callEnd").hidden = true; $("#callEnd").innerHTML = "";
  $("#callKey").disabled = false; $("#callWords").value = "";
  callTray.clear(true);
  showAsk(st.opening.lehja_bot, 0);
  paintLedger({ text_bot: { records: [] }, lehja_bot: { records: [] } });
};

function showAsk(text, stepIndex) {
  $("#askText").textContent = text;
  $("#askText").classList.toggle("long", text.length > 110);
  const step = call.sc.steps[Math.min(stepIndex, call.sc.steps.length - 1)];
  $("#tryList").innerHTML = (step.try || []).map((t) => `
    <li><button type="button" class="try-btn"><svg aria-hidden="true"><use href="#${HOW_ICON(t.how)}"/></svg>
      <span><span class="try-say" lang="hi">“${esc(t.say)}”</span><span class="try-how">${esc(t.how)}</span></span></button></li>`).join("");
  $("#tryList").querySelectorAll(".try-btn").forEach((b, i) => b.addEventListener("click", () => {
    $("#callWords").value = step.try[i].say;
    $("#callKey").focus();
    toast(`Now hold the button and say it ${step.try[i].how}.`, 3200);
  }));
}

function paintLedger(rep, before = null) {
  for (const [lane, bot, prev] of [["#stepsText", rep.text_bot, before?.text_bot], ["#stepsLehja", rep.lehja_bot, before?.lehja_bot]]) {
    const done = new Map(bot.records.map((r) => [r.step, r]));
    const had = new Set((prev?.records || []).map((r) => r.step));
    let nowSet = false;
    [...$(lane).children].forEach((li) => {
      const r = done.get(li.dataset.step);
      li.className = r ? (r.caveats.length ? "doubt" : "ok") : "";
      li.title = r ? `Written down from “${r.words}”${r.caveats.length ? `, but ${r.caveats.join(", ")}` : ""}` : "";
      if (r && prev && !had.has(r.step)) setTimeout(() => field.ripple(li, r.caveats.length ? "q" : "lit", { amp: r.caveats.length ? 0.8 : 0.45, speed: 650, life: 1.1 }), 420);
      if (!r && !nowSet && !bot.outcome?.match?.(/issued|paused/)) { li.classList.add("now"); nowSet = true; }
    });
  }
}

let pendingBlob = null;
holdToSpeak($("#callKey"), {
  textInput: $("#callWords"),
  hotkey: () => currentView === "call" && !call?.ended,
  onStart() { callTray.clear(true); pendingBlob = null; },
  onFrame(f) { callTray.live(f, band()); field.setLevel(f.level); },
  onError(m) { field.setLevel(0); toast(m); },
  async onDone(blob, take) {
    field.setLevel(0);
    const words = $("#callWords").value.trim();
    if (take?.issues?.length) toast(ISSUE_TEXT[take.issues[0]]);
    if (!words) { pendingBlob = blob; toast("No words came through. Type what you said in the box and press Enter."); $("#callWords").focus(); return; }
    await sendTurn(blob, words);
  },
});
$("#callWords").addEventListener("keydown", async (e) => {
  if (e.key === "Enter" && pendingBlob && e.target.value.trim()) { const b = pendingBlob; pendingBlob = null; await sendTurn(b, e.target.value.trim()); }
});

async function sendTurn(blob, words) {
  $("#toast").classList.remove("on");
  $("#callKey").dataset.state = "busy";
  const fd = new FormData();
  fd.append("state", JSON.stringify(call.state)); fd.append("audio", blob, "turn.wav"); fd.append("transcript", words);
  let t, rep;
  try {
    t = await api("/scenario/turn", fd);
    rep = t.report;
    call.state = t.state;
    call.clips[t.n] = URL.createObjectURL(blob);
  } catch { $("#callKey").dataset.state = "idle"; toast("lehja could not read that recording. Hold the button and answer again."); return; }
  $("#callKey").dataset.state = "idle";
  $("#callWords").value = "";
  const before = call.report || { text_bot: { records: [] }, lehja_bot: { records: [] } };
  call.report = rep;
  const tn = tone(t.analysis);
  callTray.settle(t.pitch_track, { ...tn, band: band() });
  rippleFrom(callTray, tn);
  renderTurn(t, before, rep);
  paintLedger(rep, before);
  if (t.text_bot.outcome && t.lehja_bot.outcome) endCall(rep);
  else showAsk(t.lehja_bot.reply, rep.lehja_bot.records.length);
}

function renderTurn(t, before, rep) {
  const li = document.createElement("li");
  li.className = "turn";
  const h = heard(t.analysis);
  const label = (id) => call.sc.steps.find((s) => s.id === id)?.label || id;
  const tRec = rep.text_bot.records.slice(before.text_bot.records.length);
  const lRec = rep.lehja_bot.records.slice(before.lehja_bot.records.length);
  const recLine = (rs) => rs.map((r) => `<p class="recorded ${r.caveats.length ? "bad" : ""}">Wrote down “${esc(label(r.step))}” as understood${r.caveats.length ? `, but ${esc(r.caveats.join(", "))}` : ""}.</p>`).join("");
  const fired = (t.decision.fired || []).map((f) => POLICY[f.id]).filter(Boolean);
  const takeNote = (t.take?.issues || []).filter((i) => i.code !== "noisy").map((i) => i.text)[0];
  li.innerHTML = `
    <div class="turn-you"><p class="lane-h">Turn ${t.n + 1}. You said</p><p class="said-line" lang="hi">“${esc(t.transcript)}”</p><div class="tray-host"></div>
      ${takeNote ? `<p class="take-note">${esc(takeNote)}</p>` : ""}</div>
    <div class="lane"><p class="lane-h">The transcript-only agent</p><p class="reply" lang="hi">${esc(t.text_bot.reply)}</p>${recLine(tRec)}</div>
    <div class="lane"><p class="lane-h">The agent with lehja</p>
      <div class="heard">${h.length ? h.map((x) => `<span class="chip" title="${esc(x.why[0] || "")}">${esc(x.name)}</span>`).join("") : `<span class="chip soft">A clear answer</span>`}</div>
      <p class="reply" lang="hi">${esc(t.lehja_bot.reply)}</p>${recLine(lRec)}
      ${fired.length ? `<ul class="why">${fired.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>` : ""}</div>`;
  $("#turns").prepend(li);
  new Tray(li.querySelector(".tray-host"), { cols: 9, rows: 3, cell: 56, label: "The tune of this answer" })
    .settle(t.pitch_track, { ...tone(t.analysis), band: band() });
}

function endCall(rep) {
  call.ended = true;
  $("#callKey").disabled = true;
  const words = call.sc.outcome_words || { issued: "finished", paused: "paused for a person" };
  const bad = rep.text_bot.records.filter((r) => r.caveats.length);
  const lbad = rep.lehja_bot.records.filter((r) => r.caveats.length);
  const label = (id) => call.sc.steps.find((s) => s.id === id)?.label || id;
  const end = $("#callEnd");
  end.hidden = false;
  setTimeout(() => field.ripple(end, bad.length ? "risk" : "lit", { amp: 1, speed: 1100, life: 2 }), 500);
  const care = rep.lehja_bot.flags.length;
  const said_no = rep.lehja_bot.flags.some((f) => f.reason.startsWith("declined"));
  end.innerHTML = `
    <h2>${said_no && !bad.length ? "You said no, and both agents heard a no." : "The same call, two different records."}</h2>
    ${said_no && !bad.length ? `<p class="end-l">A plain no needs no voice analysis, so both agents stop the same way. Play again and try the answers that sound like a yes, or ask a question.</p>` : ""}
    <div class="end-grid">
      <div><p class="end-n">${bad.length}</p><p class="end-l">${bad.length === 1 ? "answer" : "answers"} the transcript-only agent wrote down as understood that ${bad.length === 1 ? "was" : "were"} never clearly given. It ${esc(words[rep.text_bot.outcome] || rep.text_bot.outcome)}.</p>
        ${bad.length ? `<ul class="end-list">${bad.map((r) => `<li>${esc(label(r.step))}, from <span lang="hi">“${esc(r.words)}”</span>: ${esc(r.caveats.join(", "))}</li>`).join("")}</ul>` : ""}</div>
      <div><p class="end-n">${lbad.length}</p><p class="end-l">for the agent with lehja. It ${esc(words[rep.lehja_bot.outcome] || rep.lehja_bot.outcome)}, after ${care} ${care === 1 ? "moment" : "moments"} handled with care.</p></div>
    </div>
    <div class="actions"><button class="btn" id="openReport">Open the evidence report</button><a class="ghost" href="#/tracks">Play another call</a></div>`;
  $("#openReport").onclick = () => openReport(rep);
  end.scrollIntoView({ behavior: MQ.matches ? "auto" : "smooth", block: "center" });
}

// ---------- evidence report ----------
function openReport(rep) {
  const label = (id) => call.sc.steps.find((s) => s.id === id)?.label || id;
  const words = call.sc.outcome_words || {};
  const recs = (rs) => (rs.length ? `<ul>${rs.map((r) => `<li><b>${esc(label(r.step))}</b>, turn ${r.turn + 1}: <span lang="hi">“${esc(r.words)}”</span>${r.caveats.length ? `<span class="cav">but ${esc(r.caveats.join(", "))}</span>` : ""}</li>`).join("")}</ul>` : "Nothing written down");
  const flags = (fs) => (fs.length ? `<ul>${fs.map((f) => `<li>${esc(f.reason)} <span class="meta">(${esc(label(f.step))})</span></li>`).join("")}</ul>` : "None");
  $("#doc").innerHTML = `
    <div class="doc-head"><div><h2 id="sheet-h">Evidence report</h2>
      <p class="meta">${esc(rep.track || "")}. ${esc(rep.scenario)}. ${esc(rep.customer || "")}. ${esc(rep.seller || "")}. Voice measured against: ${esc({ personal: "their saved voice", session: "their voice, learned during the call", population: "typical voices (not yet their own)" }[rep.baseline] || rep.baseline)}.</p></div>
      <div class="doc-actions"><button class="ghost" id="docPrint">Print or save as PDF</button><button class="btn" id="docClose">Close</button></div></div>
    <table>
      <tr><th></th><th>Transcript only</th><th>With lehja</th></tr>
      <tr><th>Outcome</th><td>${esc(words[rep.text_bot.outcome] || rep.text_bot.outcome)}</td><td><b>${esc(words[rep.lehja_bot.outcome] || rep.lehja_bot.outcome)}</b></td></tr>
      <tr><th>Written down as understood, and from which words</th><td>${recs(rep.text_bot.records)}</td><td>${recs(rep.lehja_bot.records)}</td></tr>
      <tr><th>Concerns raised</th><td>${flags(rep.text_bot.flags)}</td><td>${flags(rep.lehja_bot.flags)}</td></tr>
    </table>
    <div><h3>What the voice showed, turn by turn</h3>
      ${rep.evidence.map((e) => `<div class="ev"><p><b>Turn ${e.turn + 1}</b> <span lang="hi">“${esc(e.transcript)}”</span></p>
        <p class="meta">${Object.entries(e.signals).map(([k, s]) => `${esc(HEARD[k]?.(s) || k)} (${Math.round(s.p * 100)}%)${s.why?.[0] ? `: ${esc(s.why[0])}` : ""}`).join("; ") || "No signal above threshold"}</p>
        ${call.clips[e.turn] ? `<audio controls preload="none" src="${call.clips[e.turn]}"></audio>` : ""}</div>`).join("") || "<p class='meta'>No turn needed care.</p>"}
    </div>
    <p class="meta">lehja's first law: tone can only add care. Nothing in this report was used to deny, delay or reprice a service.</p>`;
  const d = $("#sheet");
  d.showModal();
  $("#docClose").onclick = () => d.close();
  $("#docPrint").onclick = () => print();
}
$("#sheet").addEventListener("click", (e) => { if (e.target.id === "sheet") e.target.close(); });

// =====================================================================
// YOUR VOICE (calibration): every line is checked before it is kept
// =====================================================================
const calTray = new Tray($("#calTray"), { rows: 3, cell: 56, fit: true, label: "Your voice while you read the line" });
const CAL_TITLES = ["A calm line", "A question", "One stressed word", "Free speech"];
let prompts = [], takes = {}, calIdx = 0, pendingTake = null;
enter.calibrate = async () => {
  if (!prompts.length) prompts = await api("/calibration/prompts");
  takes = {}; calIdx = 0; pendingTake = null;
  $("#signature").hidden = true; $(".cal-stage").hidden = false;
  $("#calName").value = $("#calName").value || speaker() || "";
  $("#calSteps").innerHTML = prompts.map((p, i) => `<li><b>${CAL_TITLES[i]}</b>${esc(p.why)}</li>`).join("");
  calShow();
};
function calShow() {
  const p = prompts[calIdx];
  [...$("#calSteps").children].forEach((li, i) => (li.className = i < calIdx ? "done" : i === calIdx ? "now" : ""));
  $("#calWhy").textContent = `Line ${calIdx + 1} of 4. ${["Read it as plain news, the way you normally talk.", "Ask it as a question, the way you would ask a friend.", "Lean hard on the words in capitals.", "Talk about your day for about 15 seconds. Anything is fine."][calIdx]}`;
  $("#calSay").textContent = p.say;
  $("#calRedo").hidden = calIdx === 0;
  $("#calCheck").hidden = true;
  calTray.clear(true);
  field.setProgress(calIdx);
}
$("#calRedo").onclick = () => { calIdx = Math.max(0, calIdx - 1); delete takes[prompts[calIdx].id]; calShow(); };
function calAccept(blob) {
  takes[prompts[calIdx].id] = blob;
  field.setProgress(calIdx + 1);
  field.ripple($("#calKey"), "lit", { amp: 0.6, speed: 600, life: 1 });
  if (calIdx < prompts.length - 1) { calIdx++; setTimeout(calShow, 450); return; }
  calFinish();
}
holdToSpeak($("#calKey"), {
  hotkey: () => currentView === "calibrate" && !$(".cal-stage").hidden,
  onStart() {
    if (!$("#calName").value.trim()) { toast("Add your name first, so lehja can save your voice under it."); $("#calName").focus(); throw new Error("name"); }
    $("#calCheck").hidden = true; calTray.clear(true);
  },
  onFrame(f) { calTray.live(f, null); field.setLevel(f.level); },
  onError(m) { field.setLevel(0); if ($("#calName").value.trim()) toast(m); },
  async onDone(blob) {
    field.setLevel(0);
    const p = prompts[calIdx];
    const fd = new FormData();
    fd.append("audio", blob, `${p.id}.wav`); fd.append("kind", p.id);
    let c;
    try { c = await api("/check", fd); } catch {
      // never block someone because the check itself failed, but never pretend it passed either
      c = { ok: true, issues: [{ code: "unchecked", text: "lehja could not check this line (the server did not answer), so it was kept as it is.", retake: false }] };
    }
    if (c.ok && !c.issues.length) { calAccept(blob); return; }
    pendingTake = blob;
    const box = $("#calCheck");
    box.hidden = false;
    box.className = `cal-check ${c.ok ? "soft" : "hard"}`;
    box.innerHTML = `<p class="cc-h">${c.ok ? "Kept, with a note." : "Let's take that line again."}</p>
      <ul>${c.issues.map((i) => `<li>${esc(i.text)}</li>`).join("")}</ul>
      <div class="actions">${c.ok ? `<button class="btn" id="ccNext">Next line</button>` : `<button class="btn" id="ccRetry">Record it again</button><button class="ghost" id="ccKeep">Use it anyway</button>`}</div>`;
    $("#ccNext")?.addEventListener("click", () => calAccept(pendingTake));
    $("#ccKeep")?.addEventListener("click", () => calAccept(pendingTake));
    $("#ccRetry")?.addEventListener("click", () => { box.hidden = true; calTray.clear(true); $("#calKey").focus(); });
    (c.ok ? $("#ccNext") : $("#ccRetry")).focus();
  },
});
async function calFinish() {
  [...$("#calSteps").children].forEach((li) => (li.className = "done"));
  const fd = new FormData();
  // letters in any script (आशीष stays आशीष), digits, - and _; the server applies the same rule
  const name = $("#calName").value.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}_-]+/gu, "-").replace(/^-+|-+$/g, "") || "me";
  fd.append("speaker_id", name);
  for (const p of prompts) fd.append(p.id, takes[p.id], `${p.id}.wav`);
  $("#calWhy").textContent = "Learning your normal...";
  let r;
  try { r = await api("/calibrate", fd); } catch { toast("Saving your voice failed. Record the four lines again, away from the noise."); enter.calibrate(); return; }
  const sid = r.speaker_id || name;
  voices.save(sid, { baseline: r.baseline, card: r.card, band: r.band });
  await loadSpeakers(sid); store.set("lehja.speaker", sid);
  field.ripple($("#calKey"), "q", { amp: 1.1, speed: 900, life: 2 });
  const c = r.card;
  const sig = $("#signature");
  sig.hidden = false;
  $(".cal-stage").hidden = true;
  sig.innerHTML = `
    <div><h2>${esc(sid)}, this is your normal.</h2>
      <p class="end-l">Your calm line and your question, side by side. From now on, every call made with your voice selected is measured against these two shapes.</p>
      <div class="sig-row"><div class="tray-host" id="sigA"></div><p class="end-l">Calm line</p></div>
      <div class="sig-row"><div class="tray-host" id="sigB"></div><p class="end-l">Question</p></div></div>
    <div><dl class="facts">
      <div><dt>Resting pitch</dt><dd>${c.pitch_hz} Hz</dd></div>
      <div><dt>Pace</dt><dd>${c.pace_syllables_per_s} syllables/s</dd></div>
      <div><dt>Time in pauses</dt><dd>${c.pauses_share}%</dd></div>
      <div><dt>Your question rise</dt><dd>${c.question_rise_semitones} semitones</dd></div>
    </dl>
    ${r.warnings.map((w) => `<p class="warn">${esc(w)}</p>`).join("")}
    <div class="actions"><a class="btn" href="#/tracks">Use my voice on a call</a><button class="ghost" id="calAgain">Record again</button></div>
    <p class="end-l small-print">Your voice profile is kept in this browser, not on a server. <button class="linkish" id="calForget">Delete it from this device</button></p></div>`;
  new Tray($("#sigA"), { cols: 9, rows: 3, cell: 56 }).settle(r.tracks.neutral, { question: false, band: r.band });
  new Tray($("#sigB"), { cols: 9, rows: 3, cell: 56 }).settle(r.tracks.question, { question: true, band: r.band });
  $("#calAgain").onclick = () => enter.calibrate();
  $("#calForget").onclick = async () => {
    voices.remove(sid); store.set("lehja.speaker", "");
    await loadSpeakers(""); toast(`Deleted ${sid}'s voice profile from this device.`); enter.calibrate();
  };
  sig.scrollIntoView({ behavior: MQ.matches ? "auto" : "smooth", block: "start" });
}

// =====================================================================
// BUILD
// =====================================================================
// Examples point at the address this page is served from (the live site, or your own box).
const BASE = location.origin.startsWith("http") ? location.origin : "http://localhost:3000";
const SNIPPETS = {
  "curl": `<span class="c"># audio from anywhere, words from your own speech-to-text</span>
curl -F audio=@turn.wav \\
     -F transcript="paanch saal hi bharna hai" \\
     -F speaker_id=kamla \\
     ${BASE}/api/analyze`,
  "Python": `<span class="k">from</span> lehja_client <span class="k">import</span> Lehja          <span class="c"># sdk/python, standard library only</span>

lehja = Lehja(<span class="s">"${BASE}"</span>)
text = your_stt(audio)                       <span class="c"># Wispr Flow, Whisper, a phone bot...</span>
turn = lehja.analyze(<span class="s">"turn.wav"</span>, transcript=text, speaker_id=<span class="s">"kamla"</span>)

<span class="k">if</span> <span class="s">"answer_as_question"</span> <span class="k">in</span> turn[<span class="s">"decision"</span>][<span class="s">"actions"</span>]:
    reply = answer(turn[<span class="s">"lml"</span>])           <span class="c"># she asked; do not log a yes</span>`,
  "Any LLM": `<span class="c"># Send your chat history and the user's audio. Get the same history back,</span>
<span class="c"># with the new user turn written in LML and one line added to the system prompt.</span>
out = lehja.wrap(<span class="s">"turn.wav"</span>, messages, transcript=text)
reply = llm.chat(out[<span class="s">"messages"</span>])         <span class="c"># OpenAI, Gemini, Claude, Sarvam, a local model</span>`,
  "Check a take": `<span class="c"># Before you trust a recording: is it loud enough, clean, long enough?</span>
curl -F audio=@turn.wav -F kind=question ${BASE}/api/check

{ <span class="s">"ok"</span>: false,
  <span class="s">"issues"</span>: [{ <span class="s">"code"</span>: <span class="s">"no_rise"</span>, <span class="s">"retake"</span>: true,
    <span class="s">"text"</span>: <span class="s">"Your voice did not rise at the end. Ask it as a question and let the last word go up..."</span> }] }`,
  "Wispr Flow": `<span class="c"># Set a Wispr Flow developer key and send audio with no transcript:</span>
<span class="c"># the words come from Wispr Flow, the voice from lehja. Nothing else changes.</span>
<span class="k">export</span> WISPR_API_KEY=...                     <span class="c"># optional; lehja runs without it</span>
docker compose up

curl -F audio=@turn.wav http://localhost:3000/api/analyze
<span class="c"># -> "transcript_source": "wispr_flow"</span>`,
  "Streaming": `<span class="k">import</span> { Lehja } <span class="k">from</span> <span class="s">"./sdk/js/lehja.mjs"</span>;

<span class="k">const</span> live = <span class="k">new</span> Lehja().stream({
  speakerId: <span class="s">"kamla"</span>,
  onPitch: (st) => draw(st),                 <span class="c">// live pitch every 0.25 s</span>
  onResult: (r) => agent.hear(r.lml),        <span class="c">// full LML when the turn ends</span>
});
mic.on(<span class="s">"pcm16"</span>, (frame) => live.push(frame)); <span class="c">// 16 kHz mono</span>
vad.on(<span class="s">"end"</span>, () => live.end(transcript));`,
  "EmotionML": `<span class="c"># The W3C standard for emotion markup, for tools that already read it.</span>
curl -F audio=@turn.wav -F transcript="paise aa gaye" -F format=emotionml \\
     ${BASE}/api/analyze

&lt;emotionml version="1.0" xmlns="http://www.w3.org/2009/10/emotionml" ...&gt;
  &lt;emotion&gt;&lt;dimension name="arousal" value="0.55"/&gt;
    &lt;info&gt;&lt;lehja:signal name="question" label="polar_question" p="0.93"/&gt;...&lt;/info&gt;`,
};
enter.build = async () => {
  const tabs = $("#codeTabs");
  if (!tabs.childElementCount) {
    const keys = Object.keys(SNIPPETS);
    tabs.innerHTML = keys.map((k, i) => `<button role="tab" id="tab-${i}" aria-controls="codeBody" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" data-k="${esc(k)}">${esc(k)}</button>`).join("");
    const pick = (k, focus = false) => {
      tabs.querySelectorAll("button").forEach((b) => { const on = b.dataset.k === k; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; if (on && focus) b.focus(); });
      $("#codeBody").innerHTML = SNIPPETS[k];
    };
    tabs.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) pick(b.dataset.k); });
    tabs.addEventListener("keydown", (e) => {   // arrow keys move between tabs, as a tab list should
      const i = keys.indexOf(document.activeElement?.dataset?.k);
      if (i < 0 || !["ArrowRight", "ArrowLeft"].includes(e.key)) return;
      pick(keys[(i + (e.key === "ArrowRight" ? 1 : keys.length - 1)) % keys.length], true);
    });
    $("#codeBody").setAttribute("role", "tabpanel");
    pick("curl");
    $("#lmlSample").textContent = `<lml baseline="personal" quality="ok" speaker="kamla">\n  <polar_question p="0.88">paanch saal hi bharna hai</polar_question>\n  <state arousal="+0.4"/>\n</lml>\n\n<lml baseline="session" quality="ok" words="yes">\n  <flat p="0.74"><reluctant p="0.74">haan theek hai</reluctant></flat>\n  <state arousal="-1.3"/>\n</lml>`;
    api("/lml/hint").then((h) => { $("#hintLine").textContent = h.system_prompt_line; })
      .catch(() => { $("#hintLine").textContent = "Start the server to see it."; });
  }
  const b = await api("/bench").catch(() => ({ available: false }));
  // only measured results from recorded voices are shown here
  $("#benchWrap").hidden = !(b.available !== false && b.source === "recorded");
  if ($("#benchWrap").hidden) return;
  const NAMES = { question: "Question or statement", hesitation: "Sure or unsure", second_voice: "Alone or prompted", agreement: "Clear yes or unsure yes" };
  const cal = b.calibrated ? Object.fromEntries(b.calibrated.tasks.map((t) => [t.task, t])) : null;
  const pct = (x) => `${Math.round(x * 100)}%`;
  $("#bench").innerHTML = b.available === false ? `<p class="note">${esc(b.message)}</p>` : `
    <table class="bench"><tr><th>What has to be heard</th><th>Transcript only</th><th>With lehja</th>${cal ? "<th>lehja, calibrated</th>" : ""}</tr>
    ${b.tasks.map((t) => `<tr><td>${esc(NAMES[t.task] || t.task)}<span class="q">${t.pairs} pairs</span></td><td class="n">${pct(t.text_only)}</td><td class="n">${pct(t.lehja)}</td>${cal ? `<td class="n">${cal[t.task] ? pct(cal[t.task].lehja) : "<span class='q'>not calibrated</span>"}</td>` : ""}</tr>`).join("")}</table>
    <p class="${b.source === "synthetic" ? "flagged" : "note"}">${esc(b.note || "")}${cal ? " " + esc(b.calibrated.note) : ""}</p>`;
};

// =====================================================================
// TEST IT (lab)
// =====================================================================
const lab = initLab({
  $, api, esc, toast, field, withVoice, band,
  voiceFor: (id) => speakers.find((s) => s.speaker_id === id),
  isView: (v) => currentView === v,
});
enter.lab = () => lab.enter();

// one language setting for every words box; used from the next recording on
document.querySelectorAll(".asr-lang").forEach((sel) => {
  sel.value = asrLang.get();
  sel.addEventListener("change", () => { asrLang.set(sel.value); document.querySelectorAll(".asr-lang").forEach((o) => (o.value = sel.value)); });
});

// ---------- word sources and the device check ----------
window.lehjaToast = toast;
initWordSources();
document.addEventListener("click", (e) => {
  if (e.target.closest("[data-check]")) { e.preventDefault(); openDeviceCheck($("#sheet"), $("#doc")); }
  const d = e.target.closest("[data-scroll-doc]");
  if (d) { e.preventDefault(); location.hash = "#/build"; setTimeout(() => document.getElementById(d.dataset.scrollDoc)?.scrollIntoView({ behavior: MQ.matches ? "auto" : "smooth", block: "start" }), 350); }
});

// ---------- the eight signals, each drawn in the mark's own ink ----------
const ICONS = {
  // [x, y, r] nodes on a 64 x 26 box; "q" ends in the orange dot, "ghost" is a second, fainter voice
  rise: { n: [[6, 17, 4], [20, 16, 4.6], [33, 17, 3.8]], dot: [52, 7, 4.6] },
  yes: { n: [[6, 13, 4.4], [22, 13, 4.4]], dot: [44, 11, 3.6], pale: true },
  gap: { n: [[6, 13, 4.4], [16, 13, 3.6]], n2: [[40, 13, 3.6], [54, 13, 4.4]] },
  flat: { n: [[6, 14, 3.6], [20, 14, 3], [33, 14, 2.6], [46, 14, 2.2], [57, 14, 1.8]] },
  mix: { n: [[6, 8, 4], [21, 12, 4.4], [36, 17, 3.6], [51, 20, 3]] },
  two: { n: [[6, 13, 4.6], [21, 13, 4]], g: [[40, 15, 3], [52, 15, 3.4]] },
  even: { n: [[6, 13, 3.4], [21, 13, 3.4], [36, 13, 3.4], [51, 13, 3.4]] },
  peak: { n: [[6, 16, 3.4], [24, 11, 7.6], [44, 16, 3.4], [57, 16, 2.6]] },
};
const nodes = (a) => a.map(([x, y, r]) => ({ x, y, r }));
document.querySelectorAll("#signals li").forEach((li) => {
  const ic = ICONS[li.dataset.sig]; if (!ic) return;
  const w = (a, b) => 0.22 + 0.25 * Math.min(1, Math.min(a.r, b.r) / 4);
  let svg = `<svg class="sig-ico" viewBox="0 0 64 26" aria-hidden="true"><path d="${chain(nodes(ic.n), { waistOf: w })}"/>`;
  if (ic.n2) svg += `<path d="${chain(nodes(ic.n2), { waistOf: w })}"/>`;
  if (ic.g) svg += `<path class="ghost-ink" d="${chain(nodes(ic.g), { waistOf: w })}"/>`;
  if (ic.dot) svg += `<path class="${ic.pale ? "ghost-ink" : "q"}" d="${circle({ x: ic.dot[0], y: ic.dot[1], r: ic.dot[2] })}"/>`;
  li.insertAdjacentHTML("afterbegin", svg + "</svg>");
});

// ---------- how it works: listen, then the same voice against her normal ----------
{
  const a = $("#howA"), b = $("#howB");
  if (a && b) {
    const ta = new Tray(a, { cols: 12, rows: 3, cell: 40, label: "A voice, as lehja hears it" });
    const tb = new Tray(b, { cols: 12, rows: 3, cell: 40, label: "The same voice, rising above her normal at the end" });
    const pa = [1, 1, 0, 1, 1, 2, 1, 1, 1, 2, 2], pb = [1, 1, 1, 1, 2, 1, 1, 1, 1, 0, 0];
    const show = () => { ta.play(pa, { stagger: 50 }); setTimeout(() => tb.play(pb, { end: "q", stagger: 50 }), 500); };
    const io2 = "IntersectionObserver" in window ? new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { show(); io2.disconnect(); } }, { threshold: 0.4 }) : null;
    if (io2) io2.observe(a); else { ta.play(pa, { stagger: 0 }); tb.play(pb, { end: "q", stagger: 0 }); }
  }
}

// ---------- start ----------
await loadSpeakers();
route();
