"""Optional voiceprint check (voices.py). These tests do not need the ONNX model: a stand-in
embedder gives each synthetic speaker its own voice, so they test the clustering and the
detector wiring the same way in Docker, on Vercel and in a clean clone."""

import numpy as np
import pytest

from lehja import voices
from lehja.baseline import Baseline
from lehja.detectors import analyze
from lehja.features import extract
from tests import synth as s

SR = s.SR
_real_session = voices._session  # lru_cached; the fixtures swap it out


def same_pitch_pair(seed=0):
    """Two people in the same pitch range (both ~150 Hz): the second one quieter, in the middle."""
    return s.join(s.silence(0.2), s.phrase(1.8, 150, 142, seed=seed), s.silence(0.4),
                  s.phrase(1.4, 152, 146, loud=0.5, tilt=1.4, seed=seed + 5), s.silence(0.4),
                  s.phrase(1.8, 151, 140, seed=seed + 1), s.silence(0.2))


@pytest.fixture
def fake_voiceprints(monkeypatch):
    """Embedder stand-in: loud chunks are speaker A, quiet chunks speaker B."""
    a, b = np.zeros(256), np.zeros(256)
    a[0], b[1] = 1.0, 1.0
    _real_session.cache_clear()
    monkeypatch.setattr(voices, "_session", lambda: object())

    def embed(y):
        return a if np.sqrt(np.mean(y ** 2)) > 0.12 else b
    monkeypatch.setattr(voices, "embed", embed)
    yield


@pytest.fixture
def model_off(monkeypatch):
    monkeypatch.setenv("LEHJA_SPEAKER_MODEL", "off")
    _real_session.cache_clear()
    yield
    _real_session.cache_clear()


def test_fbank_is_kaldi_shaped():
    y = np.random.default_rng(0).normal(0, 0.05, SR).astype(np.float32)
    F = voices.fbank(y)
    assert F.shape == (98, 80)  # 25 ms frames every 10 ms over 1 s
    assert np.isfinite(F).all()
    assert np.abs(F.mean(axis=0)).max() < 1e-3  # mean-normalised per band


def test_off_switch_means_pitch_only(model_off):
    y = same_pitch_pair()
    assert not voices.available()
    assert voices.split(y, SR, extract(y, SR).segments) is None


def test_missing_model_file_is_not_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("LEHJA_SPEAKER_MODEL", str(tmp_path / "absent.onnx"))
    _real_session.cache_clear()
    try:
        assert voices.embed(np.zeros(SR, np.float32)) is None
    finally:
        _real_session.cache_clear()


def test_voiceprint_hears_a_second_voice_pitch_cannot(model_off, fake_voiceprints):
    y = same_pitch_pair()
    f = extract(y, SR)
    sv = analyze(f, Baseline()).signals["second_voice"]
    assert sv.p >= 0.5 and sv.label == "second_voice"
    assert "voiceprint" in sv.why[0]
    # the other voice's spans land on the quiet middle phrase (2.4 to 3.8 s)
    a, b = sv.spans[0]
    assert 1.8 <= a <= 2.8 and 3.2 <= b <= 4.4


def test_pitch_only_misses_the_same_pitch_pair(model_off):
    sv = analyze(extract(same_pitch_pair(), SR), Baseline()).signals["second_voice"]
    assert sv.p < 0.5  # the gap the voiceprint closes


def test_one_voice_stays_one_voice(model_off, fake_voiceprints):
    y = s.one_speaker_long(base=150)
    sv = analyze(extract(y, SR), Baseline()).signals["second_voice"]
    assert sv.p < 0.5
