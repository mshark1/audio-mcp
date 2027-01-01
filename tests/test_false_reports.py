"""Clean sounds must not be reported as faulty, and the real faults they resemble must still be."""

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from audio_mcp import analysis, server

SR = 48000
T = np.arange(SR * 2) / SR
FADE = np.clip(np.minimum(T, 2 - T) / 0.005, 0, 1)


def write(path, x, subtype="FLOAT", sr=SR):
    sf.write(str(path), np.asarray(x, dtype=np.float64), sr, subtype=subtype)
    return str(path)


def analyze(tmp_path, x, subtype="FLOAT"):
    return server.audio_analyze(write(tmp_path / "x.wav", x, subtype), pitch=False, rhythm=False)


def messages(rep):
    return " ".join(i["message"] for i in rep["issues"])


def tone(hz, amp=0.1):
    return amp * FADE * np.sin(2 * np.pi * hz * T)


def hiss(level_db, seed=1):
    return 10 ** (level_db / 20) * np.random.default_rng(seed).standard_normal(len(T))


def lowpassed(x, hz):
    return signal.sosfilt(signal.ellip(12, 0.1, 90, hz, fs=SR, output="sos"), x)


# ---------------------------------------------------------------- clean signals


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
@pytest.mark.parametrize("hz", [40, 60, 100, 150, 200, 237, 440, 1000, 2000, 6000])
def test_clean_sine_has_no_false_reports(tmp_path, hz, subtype):
    rep = analyze(tmp_path, tone(hz, 0.11), subtype)
    assert rep["levels"]["flat_top_samples"] == 0
    text = messages(rep)
    for phrase in ("flat-topped", "Noise floor", "low-bitrate"):
        assert phrase not in text


def test_clean_synthesized_sounds_have_no_false_reports(tmp_path):
    t = T[: int(0.4 * SR)]
    edge = np.clip(np.minimum(t, 0.4 - t) / 0.02, 0, 1)
    sweep = 2 * np.pi * 800 * 0.4 / np.log(1700 / 800) * ((1700 / 800) ** (t / 0.4) - 1)
    sounds = {
        "chord": tone(440) + tone(554) + tone(659),
        "harmonics": sum(tone(1200 * k, 0.1 / k) for k in range(1, 6)),
        "glide": 0.2 * edge * np.sin(sweep),
        "short beep": 0.2 * edge * np.sin(2 * np.pi * 1000 * t),
        "low chord": tone(55) + tone(82.5) + tone(110),
        "stereo": np.column_stack([tone(100), tone(150)]),
        "low triangle": 0.9 * FADE * signal.sawtooth(2 * np.pi * 110 * T, 0.5),
    }
    for name, x in sounds.items():
        text = messages(analyze(tmp_path, x))
        for phrase in ("flat-topped", "Noise floor", "low-bitrate"):
            assert phrase not in text, (name, text)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
@pytest.mark.parametrize("wave", ["saw", "square"])
@pytest.mark.parametrize("note", ["A0", "E1", "G1"])
def test_low_synthesized_notes_do_not_look_low_bitrate(tmp_path, note, wave, sr):
    out = str(tmp_path / "low.wav")
    server.audio_synthesize({"sample_rate": sr, "layers": [{"wave": wave, "freq": note, "duration": 1.0}]}, out)
    rep = server.audio_analyze(out, pitch=False, rhythm=False)
    assert "low-bitrate" not in messages(rep)
    assert rep["spectrum"]["content_upper_limit_hz"] > 0.95 * sr / 2


def bell_with_echo(sr=SR):
    """Eight strikes of four decaying partials (620 to 3348 Hz) with a filtered feedback echo, from issue #23."""
    n = sr * 5
    x = np.zeros(n)
    for at in (0, 0.2, 0.4, 0.6, 1.5, 1.7, 1.9, 2.1):
        for hz, level, d in ((620, 0.16, 0.9), (1240, 0.08, 0.6), (1711, 0.064, 0.4), (3348, 0.019, 0.15)):
            t = np.arange(int(sr * d)) / sr
            i = int(at * sr)
            x[i : i + len(t)] += level * np.minimum(t / 0.002, (1e-4 / level) ** (t / d)) * np.sin(2 * np.pi * hz * t)
    b, a = signal.butter(2, 2600 / (sr / 2))
    wet, out, delay = x, x.copy(), int(0.19 * sr)
    for _ in range(13):
        wet = np.concatenate([np.zeros(delay), signal.lfilter(b, a, wet)])[:n]
        out += 0.45 * wet
        wet = 0.32 * wet
    return out


@pytest.mark.parametrize("sr", [44100, 48000, 88200, 96000])
def test_clean_bell_with_echo_at_different_rates(tmp_path, sr):
    x = 0.5 * bell_with_echo(sr)
    rep = server.audio_analyze(write(tmp_path / "bell.wav", x, sr=sr))
    assert "low-bitrate" not in messages(rep)
    assert 3000 < rep["spectrum"]["content_upper_limit_hz"] < 4500


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("gain", [0.5, 0.7, 1.0])
@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_24", "PCM_16", "PCM_16 dithered", "PCM_U8"])
def test_rounding_noise_does_not_make_a_bell_look_low_bitrate(tmp_path, subtype, gain, sr):
    x = gain * bell_with_echo(sr)
    if "dithered" in subtype:
        rng = np.random.default_rng(1)
        x = x + (rng.random(len(x)) - rng.random(len(x))) / 32768
    rep = server.audio_analyze(write(tmp_path / "bell.wav", x, subtype.split()[0], sr), pitch=False, rhythm=False)
    assert "low-bitrate" not in messages(rep)
    if subtype != "PCM_U8":  # 8-bit noise fills the spectrum up to 24 kHz, so there the check never applies
        assert 3000 < rep["spectrum"]["content_upper_limit_hz"] < 4000


# ---------------------------------------------------------------- real faults


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
@pytest.mark.parametrize("limit", [0.99, 0.97, 0.8])
@pytest.mark.parametrize("hz", [20, 40, 100, 200, 1000])
def test_clipped_then_turned_down_is_still_reported(tmp_path, hz, limit, subtype):
    x = 0.15 * np.clip(FADE * np.sin(2 * np.pi * hz * T), -limit, limit)
    rep = analyze(tmp_path, x, subtype)
    assert rep["levels"]["flat_top_samples"] > 1000
    assert "flat-topped" in messages(rep)


def test_clipping_in_one_channel_beside_a_clean_low_tone(tmp_path):
    clean = tone(60, 0.3)
    clipped = 0.3 * np.clip(1.4 * FADE * np.sin(2 * np.pi * 300 * T), -1, 1)
    both = analyze(tmp_path, np.column_stack([clean, clipped]))["levels"]["flat_top_samples"]
    alone = analyze(tmp_path, clipped)["levels"]["flat_top_samples"]
    assert alone > 1000
    assert both == alone  # the clean channel adds nothing and hides nothing


def test_flat_top_count_does_not_depend_on_chunk_size(tmp_path, monkeypatch):
    x = 0.3 * np.clip(1.4 * FADE * np.sin(2 * np.pi * 90 * T), -1, 1)
    whole = analyze(tmp_path, x)["levels"]["flat_top_samples"]
    monkeypatch.setattr(analysis, "CHUNK", 1000)
    assert analyze(tmp_path, x)["levels"]["flat_top_samples"] == whole > 1000
    assert analyze(tmp_path, tone(90))["levels"]["flat_top_samples"] == 0


@pytest.mark.parametrize("level", [-30, -45, -49])
def test_steady_hiss_is_still_reported(tmp_path, level):
    assert f"Noise floor around {level}." in messages(analyze(tmp_path, hiss(level)))


@pytest.mark.parametrize("amp", [0.1, 0.9])
@pytest.mark.parametrize("level", [-40, -48])
def test_hiss_under_a_tone_is_reported_at_its_own_level(tmp_path, amp, level):
    text = messages(analyze(tmp_path, tone(1000, amp) + hiss(level)))
    assert "Noise floor around" in text
    reported = float(text.split("Noise floor around ")[1].split(" dBFS")[0])
    assert reported == pytest.approx(level, abs=3)  # not the level of the tone


def test_hiss_between_sounds_and_coloured_noise_are_reported(tmp_path):
    pings = 0.3 * np.exp(-25 * (T % 0.5)) * np.sin(2 * np.pi * 1400 * (T % 0.5))
    assert "Noise floor" in messages(analyze(tmp_path, pings + hiss(-45)))
    brown = signal.sosfilt(signal.butter(1, 30, fs=SR, output="sos"), hiss(0))
    assert "Noise floor" in messages(analyze(tmp_path, 0.02 * brown / brown.std()))


def test_band_limited_broadband_material_is_still_reported(tmp_path):
    saws = sum(0.1 * signal.sawtooth(2 * np.pi * f * T) for f in (110, 220.5, 277.2, 329.6))
    for name, x in {
        "noise 4k": lowpassed(hiss(-14), 4000),
        "noise 8k": lowpassed(hiss(-14), 8000),
        "saw chord 8k": lowpassed(saws, 8000),
    }.items():
        rep = analyze(tmp_path, x)
        dark = rep["spectrum"]["brightness"] in ("very dark", "dark/warm")  # exempt before and after
        assert dark or "low-bitrate" in messages(rep), name


def dense_music(seconds=4):
    """Decaying sawtooth chords with noise hits: hundreds of partials up to the top."""
    t = np.arange(SR * seconds) / SR
    beat = t % 1
    saws = sum(0.2 * signal.sawtooth(2 * np.pi * f * t) for f in (110, 220.5, 277.2, 329.6))
    hits = 0.2 * np.exp(-40 * (t % 0.25)) * np.random.default_rng(2).standard_normal(len(t))
    fade = np.clip(np.minimum(t, seconds - t) / 0.02, 0, 1)
    return 0.7 * fade * (saws * np.exp(-1.5 * beat) + hits)


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
@pytest.mark.parametrize("limit", [5000, 8000, 11000, 15000])
def test_band_limited_music_with_a_wide_dynamic_range_is_reported(tmp_path, limit, subtype):
    x = lowpassed(dense_music(), limit)
    t = np.arange(len(x)) / SR
    swell = 10 ** (-20 * (1 + np.cos(2 * np.pi * t / 4)) / 20)  # 40 dB from quietest to loudest
    # A loud plain beep, then the music 35 dB down: the loudest frames alone would look like a pure tone.
    after_beep = x * 10 ** (-35 / 20)
    after_beep[:SR] += 0.5 * np.hanning(SR) * np.sin(2 * np.pi * 1000 * t[:SR])
    for name, y in {"steady": x, "quieter": 0.5 * x, "swelling": x * swell, "after a beep": after_beep}.items():
        rep = analyze(tmp_path, y, subtype)
        assert "low-bitrate" in messages(rep), (name, rep["spectrum"]["content_upper_limit_hz"])


@pytest.mark.parametrize("rate", [8000, 16000, 22050])
def test_upsampled_music_is_reported(tmp_path, rate):
    clean = ("kaiser", 12.0)  # the default filter leaves images only 60 dB down
    x = signal.resample_poly(dense_music(), rate // 50, SR // 50, window=clean)
    x = signal.resample_poly(x, SR // 50, rate // 50, window=clean)
    assert "low-bitrate" in messages(analyze(tmp_path, x, "PCM_16"))


# ---------------------------------------------------------------- delivery and compare use the same counts


def test_delivery_clipping_check_on_low_sines(tmp_path):
    def clipping(x):
        rep = server.audio_check_delivery(write(tmp_path / "d.wav", x), "game_sfx")
        return next(c for c in rep["checks"] if c["check"] == "clipping"), rep["fix"]["cannot_fix"]

    check, cannot = clipping(tone(100))
    assert check["status"] == "pass" and not any("lipp" in c for c in cannot)
    check, _ = clipping(0.1 * np.clip(1.4 * FADE * np.sin(2 * np.pi * 100 * T), -1, 1))
    assert check["status"] != "pass" and "flat-topped" in check["measured"]


# ---------------------------------------------------------------- survey


def steady(seconds, amp=0.0562):
    return amp * np.sin(2 * np.pi * 1000 * np.arange(int(SR * seconds)) / SR)


def decaying(seconds, amp=0.1835, rate=3):
    t = np.arange(int(SR * seconds)) / SR
    return amp * np.exp(-rate * t) * np.sin(2 * np.pi * 1000 * t)


def make_set(tmp_path, **files):
    d = tmp_path / "set"
    d.mkdir()
    for name, x in files.items():
        write(d / f"{name}.wav", x)
    return str(d)


def momentary_findings(out):
    return [f for f in out["findings"] if "loudest moment" in f]


def loudness_ops(out):
    return [
        op for s in out["suggested_fixes"] for op in s["audio_batch_process_operations"] if op["op"] == "normalize_lufs"
    ]


def test_survey_reports_momentary_spread_and_its_fix_works(tmp_path):
    folder = make_set(tmp_path, steady=steady(3), decay=decaying(3))
    out = server.audio_batch_survey(folder)
    assert out["stats"]["range_lufs_momentary_max"] == pytest.approx(6.1, abs=0.1)
    (finding,) = momentary_findings(out)
    assert "6.1 dB" in finding and "decay.wav" in finding and "steady.wav" in finding
    (op,) = loudness_ops(out)
    assert op["measure"] == "momentary_max"
    server.audio_batch_process(
        folder, out["suggested_fixes"][0]["audio_batch_process_operations"], str(tmp_path / "out")
    )
    after = server.audio_batch_survey(str(tmp_path / "out"))
    assert after["stats"]["range_lufs_momentary_max"] < 0.3
    assert not momentary_findings(after) and not loudness_ops(after)


def test_survey_momentary_threshold(tmp_path):
    base = steady(3)
    under = server.audio_batch_survey(make_set(tmp_path, a=base, b=base * 10 ** (4.8 / 20)))
    assert not momentary_findings(under)
    assert "momentary max" in under["findings"][0]  # "consistent" says what was compared
    (tmp_path / "2").mkdir()
    over = server.audio_batch_survey(make_set(tmp_path / "2", a=base, b=base * 10 ** (5.2 / 20)))
    assert len(momentary_findings(over)) == 1


def test_survey_compares_clips_too_short_for_integrated_loudness(tmp_path):
    out = server.audio_batch_survey(make_set(tmp_path, a=steady(0.2, 0.1), b=steady(0.2, 0.2)))
    assert len(momentary_findings(out)) == 1 and len(loudness_ops(out)) == 1


def test_survey_gives_one_loudness_fix_that_does_not_undo_itself(tmp_path):
    # Decaying sounds match by loudest moment but sit more than 6 LU from the steady ones when integrated.
    folder = make_set(
        tmp_path,
        a=steady(3, 0.05),
        b=steady(3, 0.05),
        c=steady(3, 0.05),
        d=steady(3, 0.05),
        ring=decaying(3, 0.5, 8),
    )
    out = server.audio_batch_survey(folder)
    assert len(loudness_ops(out)) == 1 and loudness_ops(out)[0]["measure"] == "momentary_max"
    server.audio_batch_process(folder, loudness_ops(out), str(tmp_path / "out"))
    after = server.audio_batch_survey(str(tmp_path / "out"))
    assert not momentary_findings(after) and not loudness_ops(after)


def test_survey_leaves_long_files_to_integrated_loudness(tmp_path):
    quiet_then_loud = np.concatenate([steady(11, 0.02), steady(1, 0.2)])
    out = server.audio_batch_survey(make_set(tmp_path, a=steady(12, 0.06), b=quiet_then_loud))
    assert out["stats"]["range_lufs_momentary_max"] > 5
    assert not momentary_findings(out)


def test_survey_mixed_lengths_points_the_fix_at_the_short_files(tmp_path):
    out = server.audio_batch_survey(
        make_set(tmp_path, steady=steady(3), decay=decaying(3), long1=steady(12), long2=steady(12))
    )
    assert len(momentary_findings(out)) == 1
    (fix,) = [s for s in out["suggested_fixes"] if "target" in s]
    assert sorted(p.replace("\\", "/").split("/")[-1] for p in fix["target"]) == ["decay.wav", "steady.wav"]
