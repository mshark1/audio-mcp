"""The small-speaker estimate is a fixed high-pass in front of the loudness meter, so for steady tones the right
answer can be calculated from the two filters' responses without running either of them."""

import json
import math

import numpy as np
import pytest
import soundfile as sf

from audio_mcp import loudness, server

CUTOFF, ORDER = 500.0, 4  # the documented model; changing it changes every reported loss


def highpass_power(hz, sr):
    """Power response of a digital Butterworth high-pass (textbook closed form, bilinear transform)."""
    return 1 / (1 + (math.tan(math.pi * CUTOFF / sr) / math.tan(math.pi * hz / sr)) ** (2 * ORDER))


def k_power(hz, sr):
    """K-weighting power response at any sample rate: the two analog prototypes, evaluated at the frequency the
    bilinear transform maps `hz` to. test_k_weighting_reference checks this against the standard's own table."""

    def s(f0):
        return 1j * math.tan(math.pi * hz / sr) / math.tan(math.pi * f0 / sr)

    a, q = s(1681.974450955533), 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    shelf = (vh * a * a + vh**0.4996667741545416 / q * a + 1) / (a * a + a / q + 1)
    b, q = s(38.13547087602444), 0.5003270373238773
    return abs(shelf * b * b / (b * b + b / q + 1)) ** 2


@pytest.mark.parametrize("hz", [30, 150, 1200, 8000])
def test_k_weighting_reference(hz):
    """k_power agrees with the 48 kHz coefficients printed in ITU-R BS.1770-4 (tables 1 and 2)."""
    z = np.exp(-2j * np.pi * hz / 48000 * np.arange(3))
    shelf = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
    rlb = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])
    table = np.prod([abs(np.dot(b, z) / np.dot(a, z)) ** 2 for b, a in (shelf, rlb)])
    assert 10 * math.log10(k_power(hz, 48000) / table) == pytest.approx(0, abs=0.05)


def expected_loss(tones, sr):
    before = sum(a * a * k_power(hz, sr) for hz, a in tones)
    after = sum(a * a * k_power(hz, sr) * highpass_power(hz, sr) for hz, a in tones)
    return 10 * math.log10(before / after)


def write(path, x, sr):
    sf.write(path, x, sr, subtype="FLOAT")
    return str(path)


def tone_mix(tones, sr, dur=2.0):
    t = np.arange(int(sr * dur)) / sr
    fade = np.sin(np.pi / 2 * np.clip(np.minimum(t, dur - t) / 0.2, 0, 1)) ** 2
    return fade * sum(a * np.sin(2 * np.pi * hz * t) for hz, a in tones)


def analyze(path):
    rep = server.audio_analyze(path, pitch=False, rhythm=False)
    json.dumps(rep, allow_nan=False)  # no NaN or infinity may reach the client
    return rep


def speaker_issues(rep):
    return [i for i in rep["issues"] if "small speaker" in i["message"]]


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize(
    "tones",
    [[(150, 0.2)], [(500, 0.2)], [(1200, 0.2)], [(150, 0.2), (1200, 0.2)], [(150, 0.4), (1200, 0.05)]],
    ids=["low", "cutoff", "mid", "equal-mix", "bass-heavy-mix"],
)
def test_loss_matches_filter_math(tmp_path, tones, sr):
    rep = analyze(write(tmp_path / "t.wav", tone_mix(tones, sr), sr))
    got, want = rep["small_speaker"], expected_loss(tones, sr)
    assert got["loss_db"] == pytest.approx(want, abs=0.15)
    assert got["lufs_momentary_max"] == pytest.approx(rep["levels"]["lufs_momentary_max"] - want, abs=0.15)
    assert "500 Hz" in got["note"] and "estimate" in got["note"]
    issues = speaker_issues(rep)
    assert len(issues) == (want >= 6)
    assert all(i["severity"] == "info" for i in issues)


def test_stereo_and_short_clips(tmp_path):
    sr = 48000
    x = tone_mix([(150, 0.2), (1200, 0.2)], sr)
    mono = analyze(write(tmp_path / "m.wav", x, sr))["small_speaker"]
    stereo = analyze(write(tmp_path / "s.wav", np.stack([x, x], axis=1), sr))["small_speaker"]
    assert stereo["loss_db"] == mono["loss_db"]
    assert stereo["lufs_momentary_max"] == pytest.approx(mono["lufs_momentary_max"] + 3.01, abs=0.1)
    # Shorter than the 400 ms loudness window, where integrated LUFS is undefined.
    blip = analyze(write(tmp_path / "b.wav", tone_mix([(2000, 0.5)], sr)[sr : sr + 2400], sr))["small_speaker"]
    assert blip["loss_db"] == pytest.approx(0, abs=0.3)
    one = analyze(write(tmp_path / "one.wav", np.array([0.5]), sr))["small_speaker"]
    assert one["loss_db"] is not None


def test_silence_and_sounds_that_vanish(tmp_path):
    sr = 48000
    silent = analyze(write(tmp_path / "z.wav", np.zeros(sr), sr))
    assert silent["small_speaker"]["lufs_momentary_max"] is None
    assert silent["small_speaker"]["loss_db"] is None
    assert not speaker_issues(silent)
    deep = analyze(write(tmp_path / "deep.wav", tone_mix([(30, 0.5)], sr), sr))
    assert deep["small_speaker"]["loss_db"] > 60
    assert speaker_issues(deep)
    faint = analyze(write(tmp_path / "faint.wav", tone_mix([(100, 1e-4)], sr), sr))  # inaudible to begin with
    assert not speaker_issues(faint)


def test_sample_rate_too_low_to_model(tmp_path):
    sr = 1600
    rep = analyze(write(tmp_path / "low.wav", tone_mix([(150, 0.2)], sr), sr))
    assert rep["small_speaker"]["loss_db"] is None
    assert "sample rate" in rep["small_speaker"]["note"]
    assert not speaker_issues(rep)


def test_chunk_boundaries_do_not_matter(tmp_path, monkeypatch):
    p = write(tmp_path / "n.wav", 0.1 * np.random.default_rng(1).standard_normal(3 * 44100), 44100)
    whole = analyze(p)["small_speaker"]
    monkeypatch.setattr(loudness, "CHUNK", 12345)
    assert analyze(p)["small_speaker"] == whole


def test_survey_rows(tmp_path):
    sr = 48000
    write(tmp_path / "low.wav", tone_mix([(150, 0.2)], sr), sr)
    write(tmp_path / "mid.wav", tone_mix([(1200, 0.2)], sr), sr)
    out = server.audio_batch_survey(str(tmp_path))
    rows = {f["name"]: f["small_speaker"] for f in out["files"]}
    assert rows["low.wav"]["loss_db"] == pytest.approx(expected_loss([(150, 1)], sr), abs=0.15)
    assert rows["mid.wav"]["loss_db"] == pytest.approx(0, abs=0.05)
    assert all("note" not in row for row in rows.values())  # said once for the whole set
    assert "500 Hz" in out["small_speaker_note"]
