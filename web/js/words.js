// words.js: where the words come from. lehja measures the voice itself; the words are only
// context, so every source here is optional and the words box always stays editable.
//
//   1. the browser's own speech recognition, live while you speak (Chrome, Edge, Safari, Android)
//   2. the server's speech to text, after the take, when the host set a key (Sarvam AI for
//      code-mixed Hindi and English, Whisper on Groq, or Wispr Flow)
//   3. Whisper running on this device (WebGPU, or WebAssembly), opt-in: nothing leaves the phone,
//      no key, a one-time model download
//   4. typing or the keyboard's own dictation
//
// The recording is never lost when a word source fails: words are filled in after the take, or not.

import { IOS } from "./audio.js";

const LS = "lehja.words";
export const FIREFOX = /firefox|fxios/i.test(navigator.userAgent);
export const hasBrowserAsr = () => !!(window.SpeechRecognition || window.webkitSpeechRecognition);

export const wordsPref = {
  // auto | browser | server | device | type
  get() { try { return localStorage.getItem(LS) || "auto"; } catch { return "auto"; } },
  set(v) { try { localStorage.setItem(LS, v); } catch { /* private mode */ } },
};

// what the server can do, asked once
let serverInfo = null;
export async function serverStt() {
  if (serverInfo) return serverInfo;
  try {
    const r = await fetch("/api/integrations").then((x) => x.json());
    const p = r.transcript_sources?.server_stt || {};
    serverInfo = { providers: p, ready: Object.values(p).some((x) => x.set) };
  } catch { serverInfo = { providers: {}, ready: false }; }
  return serverInfo;
}

// should the browser's live recognition run for this take?
export function useLiveAsr(serverReady) {
  const pref = wordsPref.get();
  if (!hasBrowserAsr() || pref === "type" || pref === "server" || pref === "device") return false;
  if (pref === "browser") return true;
  // auto: on iPhone, live recognition fights the recording for the one microphone, so when the
  // server can supply the words after the take, let it, and keep the recording clean
  if (IOS && serverReady) return false;
  return true;
}

// the exact reason, in words a person can act on
export function asrErrorText(code) {
  switch (code) {
    case "network":
      return IOS ? "Safari's speech service could not be reached. Check the connection; the words can come from the box."
        : "This browser has no working speech service (error: network). Chrome and Edge have one; Brave, Opera, Arc and in-app browsers usually do not.";
    case "not-allowed": case "service-not-allowed":
      return IOS ? "Speech recognition is off on this iPhone (error: " + code + "). Turn on Settings, General, Keyboard, Enable Dictation, then reload."
        : "Speech recognition was blocked for this page (error: " + code + "). Allow the microphone for this site, or use another word source.";
    case "audio-capture":
      return "Speech recognition could not get the microphone (error: audio-capture). Another app or tab may be using it.";
    case "language-not-supported":
      return "This browser cannot recognise that language (error: language-not-supported). Switch the words language.";
    case "unsupported":
      return FIREFOX ? "Firefox has no speech recognition. Your voice is still measured; the words come from the server, this device, or the box."
        : "This browser has no speech recognition. Your voice is still measured; the words come from the server, this device, or the box.";
    default:
      return `Speech recognition stopped (error: ${code || "unknown"}). Your voice is still measured.`;
  }
}

// after the take: fill an empty words box from the server, then from this device
export async function wordsAfter(take, { lang = "auto", onStatus } = {}) {
  const pref = wordsPref.get();
  if (pref === "type" || pref === "browser" || !take?.blob) return null;
  const srv = await serverStt();
  if (srv.ready && pref !== "device") {
    onStatus?.("Getting the words...");
    try {
      const fd = new FormData();
      fd.append("audio", take.blob, "turn.wav"); fd.append("lang", lang);
      const r = await fetch("/api/transcribe", { method: "POST", body: fd }).then((x) => x.json());
      if (r.text) return { text: r.text, source: r.provider };
    } catch { /* fall through to the device */ }
  }
  if ((pref === "device" || (pref === "auto" && deviceModel.loaded)) && take.pcm) {
    onStatus?.(deviceModel.loaded ? "Getting the words on this device..." : "Loading the speech model on this device...");
    try {
      const text = await deviceModel.transcribe(take.pcm, lang, onStatus);
      if (text) return { text, source: "device" };
    } catch (e) { console.warn("on-device words failed", e); }
  }
  return null;
}

// ---------- Whisper on this device, in a worker ----------
export const deviceModel = {
  loaded: false, worker: null, pending: new Map(), id: 0,
  supported() { return typeof WebAssembly === "object" && "Worker" in window; },
  ensure(onStatus) {
    if (this.worker) return;
    this.worker = new Worker(new URL("./whisper-worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = (e) => {
      const m = e.data;
      if (m.status) { onStatus?.(m.status); if (m.ready) this.loaded = true; return; }
      const p = this.pending.get(m.id); if (!p) return;
      this.pending.delete(m.id);
      if (m.error) p.reject(new Error(m.error)); else { this.loaded = true; p.resolve(m.text); }
    };
  },
  transcribe(pcm, lang, onStatus) {
    this.ensure(onStatus);
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      const copy = pcm.slice();
      this.worker.postMessage({ id, pcm: copy, lang }, [copy.buffer]);
      setTimeout(() => { if (this.pending.delete(id)) reject(new Error("timeout")); }, 180000);
    });
  },
  preload(onStatus) { this.ensure(onStatus); this.worker.postMessage({ preload: true }); },
};
