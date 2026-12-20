"""audio_events against ground truth: constructed glides, notes and hits with known boundaries."""

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from audio_mcp import server

SR = 48000


def tone(f0, f1, dur, env=None, fade=0.02, amp=0.2):
    """Phase-continuous sine, gliding f0 -> f1 at a constant rate in semitones, with linear fades."""
    t = np.arange(int(SR * dur)) / SR
    k = np.log(f1 / f0) / dur
    phase = 2 * np.pi * (f0 * t if k == 0 else f0 * np.expm1(k * t) / k)
    x = amp * np.sin(phase) * np.clip(np.minimum(t, dur - t) / fade, 0, 1)
    return x if env is None else x * env(t)


def events(tmp_path, x, pad=0.25, **kw):
    x = np.pad(x, int(pad * SR))
    path = tmp_path / "x.wav"
    sf.write(str(path), x, SR, subtype="FLOAT")
    return server.audio_events(str(path), **kw)


def hits(specs, total=2.0, decay=8.0):
    """Ringing sines (start_s, hz, amp) that overlap the next one."""
    y = np.zeros(int(total * SR))
    for at, hz, amp in specs:
        i = int(at * SR)
        t = np.arange(len(y) - i) / SR
        y[i:] += amp * np.sin(2 * np.pi * hz * t) * np.exp(-decay * t)
    return y


def starts(out):
    return [e["start_s"] for e in out["events"]]


# ---------------------------------------------------------------- splitting


@pytest.mark.parametrize("dur", [0.3, 0.4, 0.6, 1.0])
@pytest.mark.parametrize(
    "f0, f1", [(800, 1700), (400, 800), (300, 1200), (1700, 800), (800, 400), (1200, 300), (1000, 5000), (150, 400)]
)
def test_smooth_glide_is_one_event(tmp_path, f0, f1, dur):
    out = events(tmp_path, tone(f0, f1, dur))
    assert out["event_count"] == 1, out["as_text"]
    assert out["as_text"][0].count("sharp attack") <= 1
    if max(f0, f1) <= 2000:  # the pitch tracker's range
        # The tracker averages over ~40 ms and the ends are medians, so ~60 ms of the glide goes unseen.
        full = 12 * np.log2(f1 / f0)
        assert out["events"][0]["glide_semitones"] == pytest.approx(full, abs=abs(full) / dur * 0.07)


def test_harmonic_glide_is_one_event(tmp_path):
    x = sum(tone(200 * k, 600 * k, 0.6) / k for k in range(1, 6))
    assert events(tmp_path, x)["event_count"] == 1


def test_vibrato_is_one_event(tmp_path):
    t = np.arange(SR) / SR
    phase = 2 * np.pi * np.cumsum(880 * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 5.5 * t))) / SR
    x = 0.2 * np.sin(phase) * np.clip(np.minimum(t, 1 - t) / 0.02, 0, 1)
    assert events(tmp_path, x)["event_count"] == 1


@pytest.mark.parametrize("notes", [(440, 554, 659, 880), (440, 466.2, 493.9, 523.3), (880, 659, 554, 440)])
def test_legato_notes_at_one_level_still_split(tmp_path, notes):
    """No level change at all between notes: only the pitch step marks them."""
    phase = 2 * np.pi * np.cumsum(np.repeat(notes, SR // 4)) / SR
    out = events(tmp_path, 0.2 * np.sin(phase))
    assert starts(out) == pytest.approx([0.25, 0.5, 0.75, 1.0], abs=0.04)
    # The later notes don't attack, they just change pitch.
    assert ["sharp attack" in line for line in out["as_text"]] == [True, False, False, False]


@pytest.mark.parametrize("slide_ms", [10, 40, 80])
def test_notes_joined_by_a_slide_still_split(tmp_path, slide_ms):
    n = SR * slide_ms // 1000
    log_hz = np.repeat(np.log2([440, 554, 659, 880]), SR // 4)
    log_hz = np.convolve(np.pad(log_hz, (n // 2, n - 1 - n // 2), "edge"), np.ones(n) / n, "valid")
    fade = np.clip(np.minimum(np.arange(SR), SR - np.arange(SR)) / (0.02 * SR), 0, 1)
    out = events(tmp_path, 0.2 * fade * np.sin(2 * np.pi * np.cumsum(2**log_hz) / SR))
    for change in (0.5, 0.75, 1.0):
        assert min(abs(s - change) for s in starts(out)) < 0.05


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 96000])
def test_glide_at_other_sample_rates(tmp_path, sr):
    t = np.arange(int(0.6 * sr)) / sr
    x = 0.2 * np.sin(2 * np.pi * np.cumsum(400 * 3 ** (t / 0.6)) / sr) * np.clip(np.minimum(t, 0.6 - t) / 0.02, 0, 1)
    path = tmp_path / "g.wav"
    sf.write(str(path), np.pad(x, sr // 4), sr, subtype="FLOAT")
    assert server.audio_events(str(path))["event_count"] == 1


@pytest.mark.parametrize("notes", [(880,) * 4, (880, 660, 990, 700)])
def test_overlapping_hits_still_split(tmp_path, notes):
    out = events(tmp_path, hits([(0.2 * i, hz, 0.2) for i, hz in enumerate(notes)], total=1.0), pad=0.1)
    assert starts(out) == pytest.approx([0.1, 0.3, 0.5, 0.7], abs=0.03)
    assert all("sharp attack" in line for line in out["as_text"])


def test_hit_during_a_glide_still_splits(tmp_path):
    x = tone(400, 800, 0.8, amp=0.1)
    x[int(0.4 * SR) :] += hits([(0, 1500, 0.4)], total=0.4)
    out = events(tmp_path, x)
    assert starts(out) == pytest.approx([0.25, 0.65], abs=0.03)


def test_noise_and_timbre_changes_at_one_level_still_split(tmp_path):
    """Evidence of a glide is what removes a split, so changes with no level rise and no pitch step keep theirs."""
    rng = np.random.default_rng(3)
    n = SR // 2
    t = np.arange(n) / SR
    noise = rng.standard_normal(2 * n)
    low = signal.sosfilt(signal.butter(4, 800, fs=SR, output="sos"), noise)[n:]
    high = signal.sosfilt(signal.butter(4, 3000, "highpass", fs=SR, output="sos"), noise)[n:]
    sine = np.sin(2 * np.pi * 440 * t)
    square = signal.sawtooth(2 * np.pi * 440 * t, 0.5) + 0.5 * np.sin(2 * np.pi * 2200 * t)
    for a, b in ((low, high), (sine, low), (sine, square)):
        x = np.r_[0.1 * a / np.std(a), 0.1 * b / np.std(b)]
        assert min(abs(s - 0.75) for s in starts(events(tmp_path, x))) < 0.04
