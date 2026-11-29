// Whisper on this device (opt-in). Loads Transformers.js and a multilingual Whisper model the first
// time it is asked for, then transcribes 16 kHz takes without sending audio anywhere.
// WebGPU when the browser has it, WebAssembly otherwise.

const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";
const MODEL = "onnx-community/whisper-base";
let asr = null, loading = null;

async function load() {
  if (asr) return asr;
  if (loading) return loading;
  loading = (async () => {
    const { pipeline, env } = await import(LIB);
    env.allowLocalModels = false;
    const gpu = !!(self.navigator && navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
    let last = 0;
    asr = await pipeline("automatic-speech-recognition", MODEL, {
      device: gpu ? "webgpu" : "wasm",
      dtype: gpu ? { encoder_model: "fp32", decoder_model_merged: "q4" } : "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.progress - last > 4) { last = p.progress; postMessage({ status: `Downloading the speech model, ${Math.round(p.progress)}%` }); }
      },
    });
    postMessage({ status: `Speech model ready on this device (${gpu ? "WebGPU" : "WebAssembly"})`, ready: true });
    return asr;
  })();
  return loading;
}

self.onmessage = async (e) => {
  const { id, pcm, lang, preload } = e.data;
  try {
    const run = await load();
    if (preload) return;
    // Hinglish: leave the language open; Whisper keeps English words when it is not forced to Hindi
    const opts = { task: "transcribe", chunk_length_s: 30 };
    if (lang === "hi-IN") opts.language = "hindi"; else if (lang === "en-IN") opts.language = "english";
    const out = await run(pcm, opts);
    postMessage({ id, text: (out?.text || "").trim() });
  } catch (err) {
    postMessage({ id, error: String(err?.message || err) });
  }
};
