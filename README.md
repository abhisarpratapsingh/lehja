# lehja (लहजा): the listening layer for voice AI

**A transcript keeps the words. lehja keeps the way they were said.**

Most voice agents in India turn speech into text, then hand the text to a language model. The tune of the voice is thrown away on the first step. In Hindi that is not a small loss: a yes-or-no question is often the exact words of a statement. "Paanch saal hi bharna hai." confirms. "Paanch saal hi bharna hai?" asks. A transcript writes both the same way, so agents log consent that was never given.

lehja runs beside any speech-to-text. It measures how something was said against the speaker's own normal voice, writes it as LML tags any language model can read, and acts by one rule enforced in code: **tone can only add care, never take service away.**

Built for the Wispr Flow x Scaler *India Runs on Voice* hackathon, Round 2 (theme: everyday access for all). It works across all five tracks: everyday access, civic services, healthcare, education and small business.

- **Demo video (2:46):** https://youtu.be/ccUWUieA3z4
- **Live product:** https://lehja-beryl.vercel.app
- **Pitch deck:** [docs/deck/lehja-deck.pdf](docs/deck/lehja-deck.pdf)

## Run it

```bash
docker compose up
```
Open **http://localhost:3000** in Chrome. No API keys and no `.env` file are needed: the voice is measured on your machine. Use the microphone, or type the words when speech recognition mishears. Saved voice calibrations live in the `lehja-data` volume.

Optional, in a `.env` file next to `docker-compose.yml` (every setting is listed in `.env.example`): `SARVAM_API_KEY`, `GROQ_API_KEY` or `WISPR_API_KEY` to have a server speech-to-text supply the words for audio that comes without them, and `LEHJA_API_KEYS`, `LEHJA_SITE_ORIGINS` and the `LEHJA_RATE_*` limits if you host the API for others. With no keys the API is open, with a per-address limit on the endpoints that analyse audio. Hosting for others (keys set, or on Vercel), voice profiles are not saved or listed on the server: each caller's profile stays on their device, and `LEHJA_SERVER_PROFILES` overrides this. Uploaded audio is limited to 60 s per turn.

Without Docker (Python 3.12, plus ffmpeg on the PATH for browser audio formats):
```bash
python -m venv .venv && .venv/bin/pip install -r core/requirements.txt   # Windows: .venv\Scripts\pip
cd core && ../.venv/bin/uvicorn lehja.api:app --port 3000                # Windows: ..\.venv\Scripts\uvicorn
```

### Environment variables and API keys

None are required: `docker compose up` starts the app at http://localhost:3000 with no `.env` file and no keys. Every variable is listed with a placeholder in `.env.example`. A feature whose key is not set says so and falls back (browser speech recognition, on-device Whisper, or typing).

| Variable | Needed? | What it does |
|---|---|---|
| `PORT` | No (default 3000) | Port the app listens on |
| `SARVAM_API_KEY` | Optional key | Words from Sarvam speech-to-text (saaras v4, code-mixed Hindi and English) for audio sent without a transcript |
| `GROQ_API_KEY` | Optional key | Words from Whisper large v3 on Groq |
| `WISPR_API_KEY` | Optional key | Words from the Wispr Flow API |
| `LEHJA_STT` | No | Order the word sources are tried, default `sarvam,groq,wispr` |
| `SARVAM_STT_URL`, `GROQ_STT_URL`, `GROQ_STT_MODEL`, `WISPR_API_URL` | No | Endpoint and model overrides for the word sources |
| `LEHJA_API_KEYS` | Hosting only | `name:key` pairs; when set, other apps must send a key |
| `LEHJA_SITE_ORIGINS` | Hosting only | Your own site's origins, which may call without a key |
| `LEHJA_RATE_DEMO`, `LEHJA_RATE_KEY` | No | Heavy calls per minute per address and per key |
| `LEHJA_IP_HEADER` | Hosting only | The one header your proxy sets with the caller's address |
| `LEHJA_SERVER_PROFILES` | No | `on` or `off`: save and list voice profiles on the server (default on when self-hosted) |
| `LEHJA_SPEAKER_MODEL` | No | Path of the voiceprint model, or `off` for pitch only |
| `LEHJA_DATA_DIR`, `LEHJA_WEB_DIR`, `LEHJA_BENCH_RESULTS` | No | Where profiles, the web app and benchmark numbers live |

## The app

- **The look**: the voice is drawn as one line of ink nodes joined by tapered necks, like the mark: node size is loudness, height is pitch against your normal. A statement lands low in ink, a question ends in an orange dot lifted above the line, risk ends in sindoor. A field of dots sits behind every page and answers the pointer, the voice and each decision. Respects reduced motion.
- **Product** (the landing page): "paise aa gaye" is set on its own tune, so the words rise and fall with the voice and the full stop flips to an orange question mark. Hold or tap the button (or Space, anywhere) and say it as news, then as a question. No microphone? Draw the tune on the dots and lehja tells you what it would hear, and hums it back. Below: the one moment each call turns on, playable as a tune; how it works; the eight things it hears; the rule; the API; what it does not do.
- **Demo calls**: one scenario per hackathon track. You play the caller; two agents run the same script, one with the transcript only, one with lehja. A ledger shows what each agent wrote down as understood. The call ends with the count of answers each agent wrote down that were never clearly given, and an evidence report with the words, caveats and audio behind every consent.
- **Your voice**: a 30-second calibration in four lines. Every line is checked before it is kept (too quiet, clipped, too short, noisy, or a question that did not rise) and you are asked to record it again with the reason. Shows your resting pitch, pace and the shape of your statements and questions.
- **Accuracy**: a lab to record your own question/statement pairs and measure lehja on your voice; it exports a zip for `bench/import_lab.py`.
- **Docs**: how it plugs into any voice system, code for each path, word sources, LML, the First Law, latency, privacy and limits.

| Track | Scenario | The moment a transcript gets wrong |
|---|---|---|
| Everyday access | Insurance verification call | "paanch saal hi bharna hai?" logged as consent |
| Civic services | Grievance closure call | A tired "haan theek hai" closes an unpaid pension complaint |
| Healthcare | Post-discharge follow-up | A flat "theek hoon" marks a heart patient stable |
| Education | Safe UPI lesson | A rising "PIN lagta hai?" marked as learned |
| Small business | Voice khata for a kirana store | "Sharma ji ne chuka diya?" closes a 1,200 rupee entry |

Both agents follow the same rules, including handing over to a person after three unresolved answers on one step. Both understand a plain "nahi": a clear no is never recorded as consent, and on steps where no is the right answer ("Any chest pain?" "Nahi.") it counts as the answer. A bare "haan ji" is not an answer to "tell me in your own words". The only difference between the agents is the voice. Doubts lehja clears during the call do not hold anything up; only risk words, possible coaching, repeated non-answers or rising strain do.

## Put it on top of any voice system

```bash
# words from your own STT (Wispr Flow, Whisper, a phone bot), voice from lehja
curl -F audio=@turn.wav -F transcript="paanch saal hi bharna hai" -F speaker_id=kamla \
     http://localhost:3000/api/analyze
```
| Need | Endpoint |
|---|---|
| Full result: LML, signals with reasons, Reflex decision, pitch track | `POST /api/analyze` |
| Just the markup | `POST /api/analyze` with `format=lml` |
| Is this recording good enough to measure? (level, clipping, length, room noise, a question that did not rise) | `POST /api/check` with `kind=neutral\|question\|emphasis\|free\|turn` |
| W3C EmotionML 1.0 export | `POST /api/analyze` with `format=emotionml` |
| Any chat LLM: your history in, history out with the new turn in LML and the hint in the system prompt | `POST /api/lml/wrap` |
| Streaming: send 16 kHz PCM16 frames, get live pitch every 0.25 s and the result at end of turn (up to 60 s per utterance) | `WS /ws/listen` |
| Words for a take from a server speech-to-text, when a key is set | `POST /api/transcribe` |
| Which transcript sources are active | `GET /api/integrations` |

SDKs: `sdk/python/lehja_client.py` (standard library only) and `sdk/js/lehja.mjs` (browser and Node 18+, includes streaming). Full API docs at http://localhost:3000/docs.

## How it works

1. **Calibrate** (optional, about 30 s): a calm line, a question, one stressed word, free speech. Without it lehja learns a session baseline from calm turns.
2. **Measure**: pitch in semitones (so deep and high voices compare fairly), end-of-sentence movement, pauses, rhythm, loudness, voice quality.
3. **Hear** (8 detectors): question vs statement, kind of yes, hesitation, flat vs heated, words vs voice mismatch, a second voice, reading a script, emphasis. Plus a strain arc across the call. Each abstains on short or noisy audio.
4. **Write LML**: `<lml baseline="personal" speaker="kamla"><polar_question p="0.88">paanch saal hi bharna hai</polar_question><state arousal="+0.4"/></lml>`. When the words themselves say yes or no, the root carries `words="yes|no"`, so a model sees both channels: a tag can turn a yes into a question or a doubt, and nothing turns a no into a yes.
5. **Reflex**: YAML policies turn signals into actions. Allowed: answer as a question, confirm, slow down, simplify, offer another language, reassure, pause a risky step, ask privately, hand to a person, flag. Refused in code: deny service, end the call, lower priority, change a price, label someone a fraudster.

## Proof

```bash
cd core && pip install -r requirements.txt pytest httpx && python -m pytest -q   # 105 tests
python bench/run_bench.py --synthetic   # pipeline sanity check on generated voices, not a claim
python bench/run_bench.py               # your recorded pairs in bench/pairs.csv + bench/clips/
```
The tests cover features, calibration, each detector on synthetic voices with known answers, the First Law, every track scenario (the lehja agent never records a question as understood), refusals ("nahi" is never consent, for either agent), open questions, lessons that teach again, no escalation on a single hard answer, take quality checks and edge-silence trimming, EmotionML validity, the LLM wrap, streaming, speech-to-text fallbacks, the stateless API, and API keys and rate limits on HTTP and the streaming socket. The shipped `bench/results.json` is synthetic and labelled so in the app; real numbers come from recorded pairs (`bench/import_lab.py`, then `bench/run_bench.py --dir`).

## Layout
```
core/lehja/        audio, quality (take checks), features, baseline, detectors, lexicon, lml (LML + EmotionML),
                   reflex + policies.yaml, agent (two agents, records, evidence report), api, access (keys, limits),
                   stt (optional server speech-to-text), adapters/wispr.py, scenarios/*.yaml (5 tracks)
web/               no-build front end: index.html, css/site.css, js/{app,ink,tray,field,audio,words,device,lab}.js,
                   brand/, fonts (OFL)
app.py, vercel.json  the same app as a serverless entry (the hosted demo)
sdk/               python and javascript clients
bench/             minimal-pairs benchmark
docs/deck/         lehja-deck.pdf, the pitch deck
```

## Honest limits
- Detectors are explainable rules on acoustic measurements, tuned on synthetic voices. Real-speech accuracy must come from recorded pairs before any claim.
- Second-voice detection groups by pitch; two speakers with similar pitch can be missed.
- The Wispr Flow adapter follows Wispr Flow's published REST shape but is not exercised against the live API in tests (no key in CI).
- lehja hears meaning (asked, unsure, prompted), not personality. It is not for hiring, grading or monitoring employees, and it never makes a decision that reduces service.

## Dependencies
Open source and offline: Praat (parselmouth), NumPy, SciPy, FastAPI. The words are the only thing that may come from elsewhere, and every source is optional: the browser's speech recognition, an on-device Whisper model the browser downloads when you turn it on, Sarvam AI, Whisper on Groq or Wispr Flow (each only with its own key), or typing. No paid API in the core path. In Docker the second-voice detector also checks voiceprints with WeSpeaker ResNet34 (26.5 MB ONNX model, CC BY 4.0, run by ONNX Runtime, fetched at build time), so two people with the same pitch range are told apart; on Vercel, or with `LEHJA_SPEAKER_MODEL=off`, it uses pitch alone. Fonts: Instrument Sans and Anek Devanagari (SIL Open Font License).
