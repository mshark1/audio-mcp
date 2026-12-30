"""audio_compare against pairs whose true difference is known by construction."""

import json
import re

import numpy as np
import pytest
import soundfile as sf

from audio_mcp import server

SR = 48000


def save(path, x, seconds=None):
    if seconds:
        x = np.pad(x, (0, int(seconds * SR) - len(x)))
    sf.write(str(path), x.astype(np.float32), SR, subtype="FLOAT")
    return str(path)


def tone(hz, seconds, amp):
    t = np.arange(int(SR * seconds)) / SR
    return amp * np.sin(2 * np.pi * hz * t) * np.clip(np.minimum(t, seconds - t) / 0.01, 0, 1)


def noise(seconds, amp=0.05, seed=1):
    return amp * np.random.default_rng(seed).standard_normal(int(SR * seconds))


def compare(tmp_path, a, b, seconds=None):
    out = server.audio_compare(save(tmp_path / "a.wav", a, seconds), save(tmp_path / "b.wav", b, seconds))
    json.dumps(out, allow_nan=False)
    return out


def lines(out, word):
    return [s for s in out["summary"] if word in s]


def band_lines(out):
    return [s for s in out["summary"] if re.match(r"\w+ band [+-]", s)]


# ---------------------------------------------------------------- loudest moment (#21)


@pytest.mark.parametrize("seconds, stated", [(3, True), (12, False)])
def test_loudest_moment_of_short_files(tmp_path, seconds, stated):
    """B starts twice as loud as it goes on, then is matched to A's integrated loudness."""
    a = tone(1000, seconds, 0.05)
    b = np.concatenate([tone(1000, 0.5, 0.1), tone(1000, seconds - 0.5, 0.05)])
    levels = [server.audio_analyze(save(tmp_path / "x.wav", x))["levels"]["lufs_integrated"] for x in (a, b)]
    out = compare(tmp_path, a, b * 10 ** ((levels[0] - levels[1]) / 20))
    moment = out["metrics"]["levels.lufs_momentary_max"]
    assert abs(out["metrics"]["levels.lufs_integrated"]["change"]) < 0.1
    assert moment["change"] == pytest.approx(6.02 + levels[0] - levels[1], abs=0.1)
    want = [f"B's loudest moment is {moment['change']:.1f} LU louder (momentary max)."] if stated else []
    assert lines(out, "loudest moment") == want
    assert bool(lines(out, "No large differences")) != stated


def test_level_is_stated_when_integrated_loudness_is_undefined(tmp_path):
    clip = compare(tmp_path, tone(1000, 0.2, 0.1), tone(1000, 0.2, 0.05))  # under 0.4 s
    assert "B's loudest moment is 6.0 LU quieter (momentary max)." in clip["summary"]
    gated = compare(tmp_path, tone(1000, 12, 0.1), tone(1000, 12, 0.0001))  # B is below the -70 LUFS gate
    assert "B's loudest moment is 60.0 LU quieter (momentary max)." in gated["summary"]
    assert not band_lines(gated)


# ---------------------------------------------------------------- band balance (#22)


def test_silence_is_not_a_band_change(tmp_path):
    out = compare(tmp_path, tone(1000, 2, 0.1), tone(1000, 0.5, 0.1), seconds=5)
    assert not band_lines(out)
    # A quarter of the sound; the number stays.
    assert out["band_level_change_db"]["mid"] == pytest.approx(-6.1, abs=0.6)


def test_faint_band_is_left_out_of_the_summary(tmp_path):
    out = compare(tmp_path, tone(1000, 2, 0.1) + tone(60, 2, 1e-4), tone(1000, 2, 0.1) + tone(60, 2, 2e-5), seconds=5)
    assert out["summary"] == ["No large differences in level, length, brightness or band balance."]
    assert out["band_level_change_db"]["sub"] == pytest.approx(-14.0, abs=0.2)


@pytest.mark.parametrize("gain_db", [0, -20, -70])
def test_gain_alone_is_not_a_band_change(tmp_path, gain_db):
    x = noise(2) + tone(100, 2, 0.1)
    assert not band_lines(compare(tmp_path, x, x * 10 ** (gain_db / 20)))


def test_band_present_in_only_one_file_is_reported(tmp_path):
    low, both = tone(1000, 2, 0.1), tone(1000, 2, 0.1) + tone(5000, 2, 0.01)
    assert len(lines(compare(tmp_path, low, both), "presence band +")) == 1
    assert len(lines(compare(tmp_path, both, low), "presence band -")) == 1


def test_eq_with_gain_is_reported_despite_silence(tmp_path):
    """A -12 dB cut of one of three tones, a +6 dB gain, and B in a file with more silence."""
    tones = [tone(150, 2, 0.05), tone(1000, 2, 0.05), tone(5000, 2, 0.02)]
    a, b = sum(tones), 2 * (tones[0] + tones[1] + tones[2] * 10 ** (-12 / 20))
    out = server.audio_compare(save(tmp_path / "a.wav", a, 3), save(tmp_path / "b.wav", b, 9))
    assert [s.split()[0] for s in band_lines(out)] == ["presence"]


def test_removing_rumble_reports_only_the_rumble(tmp_path):
    """24 Hz rumble carries 80% of the power but little of the loudness; the other bands didn't change."""
    rest = noise(3)
    out = compare(tmp_path, rest + tone(24, 3, 0.14), rest)
    assert [s.split()[0] for s in band_lines(out)] == ["sub"]


def test_silent_file_has_no_band_balance(tmp_path):
    out = compare(tmp_path, np.zeros(SR), tone(1000, 1, 0.1))
    assert out["summary"] == ["A has no audible sound in its mono mix, so band balance was not compared."]
    both = compare(tmp_path, np.zeros(SR), np.zeros(SR))
    assert both["summary"] == ["No large differences in level, length, brightness or band balance."]


# ---------------------------------------------------------------- null test (#24)


def test_different_audio_has_no_offset_polarity_or_residual(tmp_path):
    nt = compare(tmp_path, tone(900, 1, 0.1), tone(1300, 1, 0.1), seconds=5)["null_test"]
    assert nt["verdict"] == "different audio"
    for key in ("offset_ms", "polarity_inverted", "residual_db", "residual_after_gain_match_db"):
        assert nt[key] is None, key
    assert "shifts up to 1.0 s" in nt["note"]


def test_tiny_share_of_the_energy_does_not_win(tmp_path):
    """A is B plus noise 14 dB down, and ends with a clean, faint copy of B (0.25% of the energy) 800 ms later. The
    faint copy matches B perfectly, but the alignment that matters is the one at 0."""
    b = noise(0.1)
    a = np.concatenate([b + noise(0.1, 0.01, seed=2), np.zeros(int(0.7 * SR)), 0.05 * b])
    nt = compare(tmp_path, a, b, seconds=3)["null_test"]
    assert nt["offset_ms"] == 0
    assert nt["residual_db"] == pytest.approx(10 * np.log10(0.0425 / 1.0425), abs=0.3)


@pytest.mark.parametrize("lead_ms", [0, 100, 900])
@pytest.mark.parametrize("gain", [1.0, -0.25])
def test_short_sound_with_other_leading_silence_aligns(tmp_path, lead_ms, gain):
    x = noise(0.15)
    nt = compare(tmp_path, x, gain * np.pad(x, (int(SR * lead_ms / 1000), 0)), seconds=3)["null_test"]
    assert nt["offset_ms"] == lead_ms
    assert nt["polarity_inverted"] is (gain < 0)
    assert nt["verdict"].startswith("identical" if gain == 1 else "same audio, only the level differs")


def test_decaying_sound_with_its_attack_trimmed_aligns(tmp_path):
    """Trimming 300 ms leaves 5% of the energy, which is all of B but only a small part of A."""
    x = noise(2, 0.2) * np.exp(-5 * np.arange(2 * SR) / SR)
    nt = compare(tmp_path, x, x[int(0.3 * SR) :], seconds=3)["null_test"]
    assert nt["offset_ms"] == -300
    assert nt["verdict"].startswith("identical")
