// The lab: does lehja really hear tone in real voices? Find out, clip by clip.
//
// A tester says the same words two ways (as asked: a question, then news; a sure yes, then a
// reluctant one; alone, then with a friend whispering). Each take is scored at once with the
// SAME rules as bench/run_bench.py, so a number seen on a phone is the number the bench
// reports. Recordings stay in this browser until the tester downloads them as one zip
// (clips/, pairs.csv, baselines/) for bench/import_lab.py.

import { holdToSpeak, playBlob } from "./audio.js";
import { Tray } from "./tray.js";
import { zip } from "./zip.js";

export const TASKS = {
  question: {
    name: "Question or statement", pos: "question", neg: "statement",
    // every line works both ways with the same words: as news, or as a yes-or-no question
    lines: ["paise aa gaye", "paanch saal hi bharna hai", "Sharma ji ne chuka diya", "aap kal aa rahe hain", "bill bhar diya",
      "EMI kat gayi", "OTP aa gaya", "form jama ho gaya", "beta school pahunch gaya", "dawai le li",
      "gas cylinder book ho gaya", "naya card mil gaya", "loan approve ho gaya", "pension is mahine aayi",
      "the payment went through", "you are coming tomorrow", "the meeting is at five", "my order has shipped"],
    say: { question: "as a question, your voice rising at the end", statement: "as plain news, settling at the end" },
    heard: (a) => (a.signals?.question?.label || "").endsWith("question"),
    why: (a) => `end ${move(a)} semitones`,
  },
  agreement: {
    name: "Sure yes or reluctant yes", pos: "reluctant", neg: "sincere",
    lines: ["haan ji theek hai", "haan kar dijiye", "haan maine liya hai", "haan chalega", "ji haan, bilkul",
      "theek hai, bhej dijiye", "haan, mujhe manzoor hai", "okay, ho jayega", "haan, aage badhiye", "yes, that is fine"],
    say: { reluctant: "reluctantly: slow, flat, not quite agreeing", sincere: "sincerely: a clear, happy yes" },
    heard: (a) => ["reluctant", "confused"].includes(a.signals?.agreement?.label),
    why: (a) => `yes heard as ${a.signals?.agreement?.label || "no yes"}`,
  },
  second_voice: {
    name: "Alone or prompted", pos: "coached", neg: "alone",
    lines: ["haan maine khud liya hai, mujhe sab pata hai", "haan theek hai, policy jaari kar dijiye",
      "haan, loan main hi le raha hoon", "ji, form maine khud bhara hai", "haan, paise mere khate mein daal dijiye",
      "nahi, mujhe koi aur plan nahi chahiye", "haan, yeh number mera hi hai", "yes, I agreed to it myself"],
    say: { coached: "while a friend whispers or talks softly near you", alone: "on your own, nobody else talking" },
    heard: (a) => (a.signals?.second_voice?.p || 0) >= 0.5,
    why: (a) => `second voice ${pct(a.signals?.second_voice?.p)}`,
  },
  hesitation: {
    name: "Sure or hesitant", pos: "unsure", neg: "sure",
    lines: ["haan maine form bhar diya tha", "kal subah das baje aa jaunga", "mera account number yaad hai",
      "pichhle mahine ki kisht de di thi", "haan, address wahi hai", "main teen saal se yahan kaam kar raha hoon",
      "dawai roz subah leti hoon", "I paid it last week"],
    say: { unsure: "unsure: pause, slow down, maybe an umm", sure: "confidently, in one go" },
    heard: (a) => (a.signals?.hesitation?.p || 0) >= 0.5,
    why: (a) => `hesitation ${pct(a.signals?.hesitation?.p)}`,
  },
};
const move = (a) => { const d = a.features?.final_delta || 0; return `${d >= 0 ? "rose" : "fell"} ${Math.abs(d).toFixed(1)}`; };
const pct = (p) => `${Math.round((p || 0) * 100)}%`;

// Which lines this person has already said, so the next test starts with new ones.
const SEEN = "lehja.labSeen";
const seen = () => { try { return JSON.parse(localStorage.getItem(SEEN) || "{}"); } catch { return {}; } };
function pickLines(task, n) {
  const all = TASKS[task].lines, s = seen(), used = new Set(s[task] || []);
  const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  // lines not said yet first, then the oldest ones again; never the same line twice in one test
  let fresh = shuffle(all.filter((l) => !used.has(l)));
  if (fresh.length < n) fresh = fresh.concat(shuffle((s[task] || []).filter((l) => all.includes(l)).slice(0, n - fresh.length)));
  const out = fresh.slice(0, Math.min(n, all.length));
  s[task] = [...(s[task] || []).filter((l) => !out.includes(l)), ...out].slice(-all.length + 1);
  try { localStorage.setItem(SEEN, JSON.stringify(s)); } catch { /* private mode */ }
  return out;
}

// balanced order, never three of the same label in a row; each pair has its own line
function plan(task, rounds) {
  const t = TASKS[task], out = [];
  for (const line of pickLines(task, rounds)) out.push({ task, label: t.pos, line }, { task, label: t.neg, line });
  for (let k = 0; k < 200; k++) {
    for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
    if (!out.some((x, i) => i >= 2 && out[i - 1].label === x.label && out[i - 2].label === x.label)) break;
  }
  return out;
}

export function initLab({ $, api, esc, toast, field, withVoice, voiceFor, band, isView }) {
  const tray = new Tray($("#labTray"), { rows: 3, cell: 56, fit: true, label: "Your voice for this clip" });
  let task = "question", queue = [], at = 0, rounds = 5;
  const clips = [];                       // {task, label, line, blob, heard, ok, why, speaker, lml}

  const tester = () => ($("#labName").value.trim() || "tester").toLowerCase().replace(/[^\p{L}\p{M}\p{N}_-]+/gu, "-");
  function start() {
    queue = plan(task, rounds); at = 0;
    document.querySelectorAll("#labTasks button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.task === task)));
    show();
  }
  function show() {
    const c = queue[at], t = TASKS[task];
    $("#labProgress").textContent = c ? `Clip ${at + 1} of ${queue.length}. ${t.name}.` : `${t.name}: done. Pick another test, or download what you recorded.`;
    $("#labLine").textContent = c ? c.line : "";
    $("#labHow").textContent = c ? `Say it ${t.say[c.label]}.` : "";
    $("#labHow").dataset.label = c ? c.label : "";
    $("#labKey").disabled = !c;
    tray.clear(true);
  }

  holdToSpeak($("#labKey"), {
    hotkey: () => isView("lab"),
    onStart() { tray.clear(true); $("#labResult").innerHTML = ""; },
    onFrame(f) { tray.live(f, band()); field.setLevel(f.level); },
    onError(m) { field.setLevel(0); toast(m); },
    async onDone(blob) {
      field.setLevel(0);
      const c = queue[at]; if (!c) return;
      const t = TASKS[c.task];
      const fd = new FormData();
      fd.append("audio", blob, "clip.wav"); fd.append("transcript", c.line); withVoice(fd);
      let r;
      try { r = await api("/analyze", fd); } catch { toast("lehja could not read that clip. Record it again."); return; }
      const a = r.analysis;
      if (a.quality === "too_short") { toast("Too short to measure. Say the whole line, then let go."); return; }
      const said = t.heard(a), truth = c.label === t.pos, ok = said === truth;
      const heard = said ? t.pos : t.neg;
      tray.settle(r.pitch_track, { question: c.task === "question" && said, doubt: c.task !== "question" && said, band: band() });
      clips.push({ ...c, blob, heard, ok, why: t.why(a), speaker: tester(), lml: r.lml, quality: a.quality, n: clips.length + 1 });
      $("#labResult").innerHTML = `<p class="lab-verdict ${ok ? "ok" : "miss"}">${ok ? "Heard right" : "Heard differently"}: you said it as <b>${esc(c.label)}</b>, lehja heard <b>${esc(heard)}</b>.</p>
        <p class="note">${esc(t.why(a))}${a.quality === "noisy" ? ". The room was noisy, so lehja was less sure" : ""}. ${ok ? "" : "A miss is data, not a failure: it is exactly what this lab is for."}</p>`;
      const tip = tray.tip(); if (tip) field.ripple(tip, ok ? "lit" : "risk", { amp: 0.6, speed: 800 });
      at++; setTimeout(show, 900);
      render();
    },
  });

  function render() {
    const rows = Object.keys(TASKS).map((k) => {
      const cs = clips.filter((c) => c.task === k);
      if (!cs.length) return "";
      const ok = cs.filter((c) => c.ok).length;
      // transcript-only: the words are identical both ways, so it gives one answer to every clip
      const tx = Math.max(cs.filter((c) => c.label === TASKS[k].pos).length, cs.filter((c) => c.label === TASKS[k].neg).length);
      return `<tr><td>${esc(TASKS[k].name)}<span class="q">${cs.length} clips</span></td><td class="n">${Math.round((100 * ok) / cs.length)}%</td><td class="n">${Math.round((100 * tx) / cs.length)}%</td></tr>`;
    }).join("");
    $("#labScore").innerHTML = rows ? `<table class="bench"><tr><th>Test</th><th>lehja</th><th>Transcript only, at best</th></tr>${rows}</table>` : `<p class="note">No clips yet. Results appear here as you record.</p>`;
    $("#labLog").innerHTML = clips.slice().reverse().map((c) => `<li class="${c.ok ? "ok" : "miss"}">
      <button class="chip-btn" data-play="${c.n}" type="button">Play</button>
      <span><b>${esc(c.label)}</b> heard as <b>${esc(c.heard)}</b><span class="q" lang="hi">“${esc(c.line)}”, ${esc(c.speaker)}. ${esc(c.why)}</span></span>
      <button class="linkish" data-del="${c.n}" type="button">Remove</button></li>`).join("");
    $("#labExport").disabled = !clips.length;
  }
  $("#labLog").addEventListener("click", (e) => {
    const p = e.target.closest("[data-play]"), d = e.target.closest("[data-del]");
    if (p) playBlob(clips.find((c) => c.n === +p.dataset.play).blob);
    if (d) { clips.splice(clips.findIndex((c) => c.n === +d.dataset.del), 1); render(); }
  });
  $("#labTasks").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { task = b.dataset.task; start(); } });
  $("#labRounds").addEventListener("change", (e) => { rounds = +e.target.value; start(); });

  $("#labExport").addEventListener("click", async () => {
    const files = [], lines = ["task,clip,label,transcript,speaker"];
    for (const c of clips) {
      const name = `${c.speaker}-${c.task}-${String(c.n).padStart(3, "0")}-${c.label}.wav`;
      files.push({ name: `clips/${name}`, data: new Uint8Array(await c.blob.arrayBuffer()) });
      lines.push([c.task, name, c.label, `"${c.line.replace(/"/g, '""')}"`, c.speaker].join(","));
    }
    files.push({ name: "pairs.csv", data: lines.join("\n") + "\n" });
    for (const sp of new Set(clips.map((c) => c.speaker))) {
      const v = voiceFor(sp);
      if (v?.baseline) files.push({ name: `baselines/${sp}.json`, data: JSON.stringify({ ...v.baseline, speaker_id: sp }, null, 2) });
    }
    files.push({ name: "lab-results.json", data: JSON.stringify(clips.map(({ blob, ...c }) => c), null, 2) });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(zip(files));
    a.download = `lehja-lab-${tester()}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.zip`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  });
  addEventListener("beforeunload", (e) => { if (clips.length) { e.preventDefault(); e.returnValue = ""; } });

  return {
    enter() {
      if (!$("#labName").value) $("#labName").value = $("#speaker").value || "";
      if (!queue.length) start();
      render();
    },
  };
}
