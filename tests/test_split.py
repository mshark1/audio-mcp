"""audio_split, shorten_pauses and speed, checked against recordings built from known sounds and gaps."""

import numpy as np
import pytest
import soundfile as sf

from audio_mcp import server
from audio_mcp.audio_io import AudioError, load
from audio_mcp.dsp import quiet_spans

SR = 44100
TAKES = [(0.7, 1.2), (2.0, 2.3), (3.3, 4.1), (5.0, 5.4)]  # seconds; gaps of 0.8, 1.0 and 0.9 s


def recording(noise_db=None, takes=TAKES, total=6.0, sr=SR, level=0.4):
    n = int(total * sr)
    x = np.zeros(n)
    for i, (a, b) in enumerate(takes):
        t = np.arange(round(a * sr), round(b * sr))
        x[t] = level * np.sin(2 * np.pi * 300 * (i + 1) * t / sr)
    if noise_db is not None:
        x += 10 ** (noise_db / 20) * np.random.default_rng(1).standard_normal(n)
    return x.astype(np.float32)


def write(path, x, sr=SR, subtype="FLOAT"):
    sf.write(str(path), x, sr, subtype=subtype)
    return str(path)


@pytest.mark.parametrize("noise_db", [None, -70, -50, -35])
@pytest.mark.parametrize("sr", [8000, 44100])
def test_split_finds_each_take_at_any_noise_level(tmp_path, noise_db, sr):
    src = write(tmp_path / "s.wav", recording(noise_db, sr=sr), sr)
    rep = server.audio_split(src, str(tmp_path / "out"), pad_ms=0)
    assert [(c["start"], c["end"]) for c in rep["clips"]] == [pytest.approx(t, abs=0.012) for t in TAKES]
    for c, (a, b) in zip(rep["clips"], TAKES):
        assert c["start"] <= a and c["end"] >= b  # never cuts into the sound


def test_split_clips_are_exact_copies_and_named(tmp_path):
    x = recording(-60)
    src = write(tmp_path / "s.wav", x)
    names = ["france", "Côte d'Ivoire", "japan", "st. lucia"]
    rep = server.audio_split(src, str(tmp_path / "out"), names=names, subtype="FLOAT")
    assert rep["written"] == 4
    for c, name in zip(rep["clips"], names):
        assert c["file"] == f"{name}.wav"
        y, _ = sf.read(str(tmp_path / "out" / c["file"]), dtype="float32")
        a = round(c["start"] * SR)
        near = [np.array_equal(y, x[i : i + len(y)]) for i in range(a - 30, a + 30)]  # start is rounded to 1 ms
        assert any(near)


def test_padding_never_reaches_the_next_clip(tmp_path):
    src = write(tmp_path / "s.wav", recording())
    clips = server.audio_split(src, str(tmp_path / "out"), pad_ms=5000, dry_run=True)["clips"]
    assert all(p["end"] <= q["start"] + 0.002 for p, q in zip(clips, clips[1:]))
    assert clips[0]["start"] == 0 and clips[-1]["end"] == 6.0


def test_wrong_name_count_and_dry_run_write_nothing(tmp_path):
    src = write(tmp_path / "s.wav", recording())
    out = tmp_path / "out"
    with pytest.raises(AudioError, match=r"3 names for 4 clips.*0\.6\d-1\.2\ds"):
        server.audio_split(src, str(out), names=["a", "b", "c"])
    rep = server.audio_split(src, str(out), dry_run=True)
    assert rep["written"] == 0 and rep["clip_count"] == 4
    assert not out.exists()


def test_segments_use_file_times_and_flag_chopped_sounds(tmp_path):
    src = write(tmp_path / "s.wav", recording(-60))
    segs = [{"start": 1.9, "end": 2.4, "name": "whole"}, {"start": 3.5, "end": 4.5, "name": "chopped"}]
    clips = server.audio_split(src, str(tmp_path / "out"), segments=segs, start=1.5)["clips"]
    assert (clips[0]["start"], clips[0]["end"]) == (1.9, 2.4)
    assert "cuts_into_sound" not in clips[0]
    assert clips[1]["cuts_into_sound"] == ["start"]
    whole = load(str(tmp_path / "out" / "whole.wav"))
    assert whole.duration == pytest.approx(0.5, abs=1e-3)


def test_short_sounds_are_listed_not_silently_dropped(tmp_path):
    x = recording()
    x[int(1.6 * SR) : int(1.6 * SR) + 40] = 0.5  # a 1 ms click in the first gap
    rep = server.audio_split(write(tmp_path / "s.wav", x), str(tmp_path / "o"), min_gap_s=0.2, dry_run=True)
    assert rep["clip_count"] == 4
    assert [s["start"] for s in rep["skipped_short_sounds"]] == [pytest.approx(1.6, abs=0.01)]


def test_a_channel_with_sound_is_not_quiet():
    x = recording()
    antiphase = np.stack([x, -x], axis=1)  # cancels when averaged to mono
    one_side = np.stack([np.zeros_like(x), x], axis=1)
    for stereo in (antiphase, one_side):
        assert len(quiet_spans(stereo, SR, 0.5)[0]) == 5


def test_sound_in_the_last_samples_is_not_quiet():
    x = np.zeros((SR + 100, 2), dtype=np.float32)
    x[: SR // 4] = 0.5
    x[-50:, 1] = 0.5
    spans, _ = quiet_spans(x, SR, 0.1)
    assert len(spans) == 1 and spans[0][1] <= len(x) - 50


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"names": ["a", "A", "b", "c"]}, "Two clips"),
        ({"names": ["a", "../evil", "b", "c"]}, "file name"),
        ({"names": ["a", "nul", "b", "c"]}, "file name"),
        ({"names": "abcd"}, "names"),
        ({"segments": []}, "non-empty"),
        ({"segments": [{"start": 1}]}, "Segment #1"),
        ({"segments": [{"start": 2, "end": 1}]}, "after start"),
        ({"segments": [{"start": 5, "end": 9}]}, "outside"),
        ({"segments": [{"start": "x", "end": 9}]}, "number"),
        ({"min_gap_s": -1}, "min_gap_s"),
        ({"subtype": "PCM_99"}, "accepts"),
        ({"threshold_db": 0}, "No sound above"),
    ],
)
def test_bad_split_requests_write_nothing(tmp_path, kwargs, message):
    src = write(tmp_path / "s.wav", recording())
    with pytest.raises(AudioError, match=message):
        server.audio_split(src, str(tmp_path / "out"), **kwargs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("n", [1, 64, SR])
@pytest.mark.parametrize("value", [0.0, 0.5])
def test_nothing_to_split_is_a_clear_error(tmp_path, n, value):
    src = write(tmp_path / "s.wav", np.full(n, value, dtype=np.float32))
    with pytest.raises(AudioError, match="No quiet gaps"):
        server.audio_split(src, str(tmp_path / "out"))


def test_split_never_overwrites_by_default_nor_the_source_ever(tmp_path):
    src = write(tmp_path / "s.wav", recording())
    server.audio_split(src, str(tmp_path / "out"))
    (tmp_path / "out" / "s_01.wav").unlink()
    with pytest.raises(AudioError, match="already exists"):
        server.audio_split(src, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "s_01.wav").exists()  # checked before writing the first clip
    with pytest.raises(AudioError, match="replace the source"):
        server.audio_split(src, str(tmp_path), segments=[{"start": 0, "end": 1, "name": "s"}], overwrite=True)


def test_split_respects_the_sandbox(tmp_path, monkeypatch):
    inside = tmp_path / "inside"
    inside.mkdir()
    src = write(inside / "s.wav", recording())
    monkeypatch.setenv("AUDIO_MCP_ALLOWED_DIRS", str(inside))
    with pytest.raises(AudioError, match="not allowed"):
        server.audio_split(src, str(tmp_path / "outside"))
    assert not (tmp_path / "outside").exists()


def run_op(tmp_path, x, sr=SR, **op):
    src = write(tmp_path / "in.wav", x, sr)
    rep = server.audio_process(src, [op], output=str(tmp_path / "o.wav"), overwrite=True, subtype="FLOAT")
    return load(rep["output"]).samples, rep["operations"][0]


@pytest.mark.parametrize("noise_db", [None, -50])
def test_shorten_pauses_length_and_untouched_sound(tmp_path, noise_db):
    x = recording(noise_db)
    y, note = run_op(tmp_path, x, op="shorten_pauses", max_s=0.3)
    assert "3 shortened" in note
    # Gaps were 0.8 + 1.0 + 0.9 s and become 0.3 each; the first and last silences stay.
    assert len(y) / SR == pytest.approx(6.0 - 1.8, abs=0.04)
    spans, _ = quiet_spans(y, SR, 0.2)
    assert [(b - a) / SR for a, b in spans[1:-1]] == [pytest.approx(0.3, abs=0.015)] * 3
    first, last = int(1.2 * SR), int(5.0 * SR)
    assert np.array_equal(y[:first, 0], x[:first])
    assert np.array_equal(y[-(len(x) - last) :, 0], x[last:])
    if noise_db is not None:  # the room tone runs through the joins without a dip or a bump
        for a, b in spans[1:-1]:
            mid = y[a + 500 : b - 500, 0]
            assert 20 * np.log10(np.sqrt(np.mean(mid**2))) == pytest.approx(noise_db, abs=1)


def test_shorten_pauses_keep_leaves_longer_pauses_longer(tmp_path):
    y, _ = run_op(tmp_path, recording(), op="shorten_pauses", max_s=0.4, keep=0.5)
    gaps = [(b - a) / SR for a, b in quiet_spans(y, SR, 0.2)[0][1:-1]]
    assert gaps == [pytest.approx(g, abs=0.02) for g in (0.6, 0.7, 0.65)]


def test_shorten_pauses_leaves_other_audio_alone(tmp_path):
    for x in (recording(), np.zeros(SR, np.float32), np.full(SR, 0.5, np.float32), np.ones(1, np.float32)):
        y, note = run_op(tmp_path, x, op="shorten_pauses", max_s=2)
        assert "nothing changed" in note and np.array_equal(y[:, 0], x)


@pytest.mark.parametrize("semitones", [-24, -7, -1, 0, 1, 3.5, 12])
def test_speed_moves_pitch_and_length_together(tmp_path, semitones):
    t = np.arange(2 * SR) / SR
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y, _ = run_op(tmp_path, x, op="speed", semitones=semitones)
    factor = 2 ** (semitones / 12)
    assert len(y) == pytest.approx(len(x) / factor, rel=1e-3, abs=2)
    n = 1 << 20
    hz = np.argmax(np.abs(np.fft.rfft(y[:, 0] * np.hanning(len(y)), n))) * SR / n
    assert abs(1200 * np.log2(hz / (440 * factor))) < 1.5  # cents
    mid = y[len(y) // 4 : -len(y) // 4, 0]
    assert np.max(np.abs(mid)) == pytest.approx(0.5, abs=0.01)


def test_speeding_up_does_not_alias(tmp_path):
    t = np.arange(SR) / SR
    x = (0.5 * np.sin(2 * np.pi * 15000 * t)).astype(np.float32)  # would land at 30 kHz, above Nyquist
    y, _ = run_op(tmp_path, x, op="speed", factor=2)
    assert np.max(np.abs(y[1000:-1000])) < 0.005


@pytest.mark.parametrize(
    "op",
    [
        {"op": "speed"},
        {"op": "speed", "factor": 2, "semitones": 12},
        {"op": "speed", "factor": 0},
        {"op": "speed", "factor": "fast"},
        {"op": "speed", "semitones": 1e9},
        {"op": "speed", "semitones": float("nan")},
        {"op": "shorten_pauses", "max_s": 0},
        {"op": "shorten_pauses", "keep": 1},
        {"op": "shorten_pauses", "max_s": "long"},
        {"op": "shorten_pauses", "threshold_db": "quiet"},
    ],
)
def test_bad_op_values_fail_cleanly(tmp_path, op):
    with pytest.raises(AudioError) as e:
        run_op(tmp_path, recording(), **op)
    assert "Internal error" not in str(e.value)
