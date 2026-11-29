// Lehja client for browsers and Node 18+. No dependencies.
//   import { Lehja } from "./lehja.mjs";
//   const lehja = new Lehja("http://localhost:3000");
//   const { lml, decision } = await lehja.analyze(wavBlob, { transcript, speakerId: "kamla" });
//   const live = lehja.stream({ speakerId: "kamla", onPitch: (st) => draw(st) }); live.push(pcm16); live.end(text)

export class Lehja {
  constructor(baseUrl = "http://localhost:3000") { this.base = baseUrl.replace(/\/$/, ""); }

  async #post(path, audio, fields, raw = false) {
    const fd = new FormData();
    fd.append("audio", audio, "turn.wav");
    for (const [k, v] of Object.entries(fields)) fd.append(k, v);
    const r = await fetch(this.base + path, { method: "POST", body: fd });
    if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
    return raw ? r.text() : r.json();
  }

  analyze(audio, { transcript = "", speakerId = "" } = {}) {
    return this.#post("/api/analyze", audio, { transcript, speaker_id: speakerId });
  }

  lml(audio, { transcript = "", speakerId = "" } = {}) {
    return this.#post("/api/analyze", audio, { transcript, speaker_id: speakerId, format: "lml" }, true);
  }

  wrap(audio, messages, { transcript = "", speakerId = "" } = {}) {
    return this.#post("/api/lml/wrap", audio, { messages: JSON.stringify(messages), transcript, speaker_id: speakerId });
  }

  // Streaming: push 16 kHz mono Int16Array frames, get live pitch, then the full result.
  stream({ speakerId = "", onPitch = () => {}, onResult = () => {} } = {}) {
    const ws = new WebSocket(this.base.replace(/^http/, "ws") + `/ws/listen?speaker_id=${encodeURIComponent(speakerId)}`);
    ws.binaryType = "arraybuffer";
    const queue = [];
    ws.onopen = () => { while (queue.length) ws.send(queue.shift()); };
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "pitch") onPitch(m.st, m.t); else onResult(m);
    };
    const send = (x) => (ws.readyState === 1 ? ws.send(x) : queue.push(x));
    return {
      push: (int16) => send(int16.buffer.slice(int16.byteOffset, int16.byteOffset + int16.byteLength)),
      end: (transcript = "") => send(JSON.stringify({ type: "end", transcript })),
      close: () => ws.close(),
    };
  }
}
