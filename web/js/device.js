// device.js: the word-source picker and "Check this device".
// The check answers the two questions people actually have when voice input fails:
// does this browser give lehja the microphone, and where can the words come from here?

import { asrDiag, asrLang, defaultMic, dropStream, IOS, listMics, Mic, micError, micInfo, micPref, VIRTUAL_MIC } from "./audio.js";
import { deviceModel, FIREFOX, hasBrowserAsr, serverStt, wordsPref } from "./words.js";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function browserName() {
  const u = navigator.userAgent;
  if (/edg\//i.test(u)) return "Edge";
  if (/firefox|fxios/i.test(u)) return "Firefox";
  if (/opr\//i.test(u)) return "Opera";
  if (navigator.brave) return "Brave";
  if (/crios|chrome/i.test(u)) return IOS ? "Chrome on iOS (Safari engine)" : "Chrome";
  if (/safari/i.test(u)) return "Safari";
  return "This browser";
}
const os = () => (IOS ? "iPhone or iPad" : /android/i.test(navigator.userAgent) ? "Android" : /windows/i.test(navigator.userAgent) ? "Windows" : /mac/i.test(navigator.userAgent) ? "Mac" : "this device");

// the picker next to every words box
export async function initWordSources() {
  const srv = await serverStt();
  const opts = [
    ["auto", "Words: automatic"],
    ...(hasBrowserAsr() ? [["browser", "Words: this browser"]] : []),
    ...(srv.ready ? [["server", "Words: lehja server"]] : []),
    ...(deviceModel.supported() ? [["device", "Words: on this device (private)"]] : []),
    ["type", "Words: I will type them"],
  ];
  let pref = wordsPref.get();
  if (!opts.some(([v]) => v === pref)) pref = "auto";
  document.querySelectorAll(".words-src").forEach((sel) => {
    sel.innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
    sel.value = pref;
    sel.addEventListener("change", () => {
      wordsPref.set(sel.value);
      document.querySelectorAll(".words-src").forEach((o) => (o.value = sel.value));
      if (sel.value === "device") deviceModel.preload((t) => window.lehjaToast?.(t, 2500));
    });
  });
}

// ---------- the check ----------
export async function openDeviceCheck(sheet, doc) {
  const srv = await serverStt();
  const rows = [];
  const add = (k, state, text) => rows.push(`<tr><th>${esc(k)}</th><td><span class="ok-${state}">${text}</span></td></tr>`);
  add("Device", "y", `${esc(browserName())} on ${esc(os())}`);
  add("Secure page", isSecureContext ? "y" : "n", isSecureContext ? "Yes, the microphone is allowed on this page." : "No. The microphone needs https or localhost.");
  let perm = "unknown";
  try { perm = (await navigator.permissions.query({ name: "microphone" })).state; } catch { /* Safari, Firefox */ }
  add("Microphone permission", perm === "denied" ? "n" : perm === "granted" ? "y" : "m",
    perm === "denied" ? "Blocked. Allow the microphone in the site settings (the icon left of the address), then reload."
      : perm === "granted" ? "Allowed." : "Not asked yet, or this browser does not say. The test below asks.");
  const live = hasBrowserAsr();
  let offByConflict = 0;
  try { offByConflict = +(localStorage.getItem("lehja.asrConflicts2") || 0); } catch { /* private mode */ }
  add("Live words in this browser", live ? (asrDiag.last ? "m" : "y") : "n",
    live ? (asrDiag.last ? `Available, but the last attempt failed with <code>${esc(asrDiag.last)}</code>.` + (asrDiag.last === "network" ? " This browser has no working speech service; Chrome and Edge do." : "") : "Available.")
      : FIREFOX ? "Firefox has no speech recognition." : "Not available in this browser.");
  if (offByConflict >= 2) add("Live words switched off", "m", 'This device silenced the recording twice while live words ran, so lehja now records first. <button class="linkish" type="button" id="dcAsrOn">Turn live words back on</button>');
  const names = Object.entries(srv.providers).filter(([, p]) => p.set).map(([, p]) => p.label);
  add("Words from the lehja server", srv.ready ? "y" : "m", srv.ready ? `On: ${esc(names.join(", "))}.` : "Off on this host (no speech-to-text key is set). That is fine: lehja still measures the voice.");
  add("Words on this device", deviceModel.supported() ? (deviceModel.loaded ? "y" : "m") : "n",
    deviceModel.supported() ? (deviceModel.loaded ? "Ready." : `Possible: a one-time model download (about 80 MB), then nothing leaves this ${IOS ? "phone" : "device"}.${navigator.gpu ? " WebGPU is available, so it is fast." : " Without WebGPU it is slower."}`) : "Not supported here.");
  add("Words language", "y", asrLang.get() === "en-IN" ? "English" : "Hindi and Hinglish");
  // which microphone: labels only appear once the page has been allowed the microphone
  const mics = await listMics();
  const named = mics.filter((d) => d.label);
  const def = await defaultMic();
  const defVirtual = def?.label && VIRTUAL_MIC.test(def.label);
  add("System default microphone", def?.label ? (defVirtual ? "n" : "y") : "m",
    !def?.label ? "Shown after the microphone test below."
      : defVirtual ? `${esc(def.label)}. That is a virtual input, which sends silence unless its app is running. lehja records from a physical microphone anyway, but live words always use the system default: set your own microphone as the default input in ${/windows/i.test(navigator.userAgent) ? "Windows Settings, System, Sound, Input" : "the system sound settings"}.`
        : esc(def.label));
  doc.innerHTML = `
    <div class="doc-head"><div><h2 id="sheet-h">Check this device</h2><p class="meta">What lehja can use here, and what to change if voice input fails.</p></div>
      <div class="doc-actions"><button class="btn" id="dcTest">Test the microphone (3 s)</button><button class="ghost" id="dcClose">Close</button></div></div>
    <table><tbody>${rows.join("")}</tbody></table>
    <label class="mic-pick">Record from <select id="dcMic">${[["", "Automatic (skip virtual inputs)"], ...named.filter((d) => d.deviceId !== "default" && d.deviceId !== "communications").map((d) => [d.deviceId, d.label + (VIRTUAL_MIC.test(d.label) ? " (virtual)" : "")])].map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("")}</select></label>
    <p class="note" id="dcOut" aria-live="polite">The test records three seconds, shows the level, and keeps nothing.</p>
    <p class="note small-print">On iPhone, live words need Settings, General, Keyboard, Enable Dictation. On Windows, Chrome or Edge give live words; Brave, Opera and in-app browsers usually do not, and Firefox never does. If lehja hears nothing on a laptop, the usual cause is a virtual microphone set as the default. In every case lehja still hears the voice, and the words can come from the server, this device, or the box.</p>`;
  if (!sheet.open) sheet.showModal();
  doc.querySelector("#dcClose").addEventListener("click", () => sheet.close());
  doc.querySelector("#dcAsrOn")?.addEventListener("click", (e) => {
    try { localStorage.removeItem("lehja.asrConflicts2"); } catch { /* private mode */ }
    e.currentTarget.closest("td").textContent = "Back on.";
  });
  const pick = doc.querySelector("#dcMic");
  pick.value = micPref.get();
  if (pick.value !== micPref.get()) pick.value = "";
  pick.addEventListener("change", () => { micPref.set(pick.value); dropStream(); });
  doc.querySelector("#dcTest").addEventListener("click", async (e) => {
    const out = doc.querySelector("#dcOut"), btn = e.currentTarget;
    btn.disabled = true;
    const mic = new Mic();
    let voiced = 0, frames = 0;
    try {
      await mic.start((f) => { frames++; if (f.st != null) voiced++; out.textContent = `Listening... level ${Math.round(f.level * 100)}%`; });
      await new Promise((r) => setTimeout(r, 3000));
      const take = await mic.stop();
      const sr = mic.ctx?.sampleRate, info = micInfo() || {}, st = info.settings || {};
      const proc = ["echoCancellation", "noiseSuppression", "autoGainControl"].map((k) => `${k.replace(/([A-Z])/g, " $1").toLowerCase()} ${st[k] ? "on" : st[k] === false ? "off" : "?"}`).join(", ");
      const dev = `<br><span class="small-print">Recorded from ${esc(info.label || "the default microphone")} at ${sr || "?"} Hz; ${esc(proc)}.</span>`;
      if (take.issues.includes("no_voice")) out.innerHTML = `<span class="ok-n">The microphone sent pure silence.</span> It is probably a virtual input or muted. Pick your own microphone above and test again.` + dev;
      else out.innerHTML = `<span class="ok-y">The microphone works.</span> Your voice stood ${Math.max(0, Math.round(20 * Math.log10(Math.max(mic.loudest, 1e-6) / Math.max(mic.floor, 1e-6))))} dB above the room, voice found in ${frames ? Math.round((100 * voiced) / frames) : 0}% of frames. Try it again from where you would normally sit.` + (take.issues.includes("quiet") ? " It was faint: speak up a little." : "") + dev;
      // now that the microphone is allowed, the device names can be shown
      if (!named.length) openDeviceCheck(sheet, doc);
    } catch (err) {
      out.innerHTML = `<span class="ok-n">${esc(micError(err))}</span> <code>${esc(err?.name || "")}</code>`;
    } finally { btn.disabled = false; }
  });
}
