"""Known sample positions, no external recordings."""

import numpy as np
import soundfile as sf

from audio_mcp import server

SR = 48000


def analyze(tmp_path, samples):
    path = tmp_path / "voice.wav"
    sf.write(path, samples, SR, subtype="FLOAT")
    report = server.audio_analyze(str(path), pitch=False, rhythm=False)
    return [item["message"] for item in report["issues"] if "Possible internal" in item["message"]]


def test_internal_faults(tmp_path):
    t = np.arange(6 * SR) / SR
    x = 0.2 * np.sin(2 * np.pi * 173 * t) + 0.06 * np.sin(2 * np.pi * 519 * t)
    x[SR] += 0.5
    x[3 * SR : 3 * SR + 1104] = 0
    messages = analyze(tmp_path, x)
    assert any("click" in m and "1.0s" in m for m in messages)
    assert any("dropout" in m and "3.0s" in m for m in messages)


def test_no_internal_faults_for_common_transients(tmp_path):
    t = np.arange(SR) / SR
    tone = np.sin(2 * np.pi * 230 * t)
    rng = np.random.default_rng(8)
    pause = tone * 0.2
    pause[SR // 4 : SR // 2] = 0
    drum = 0.8 * np.exp(-35 * t) * np.sin(2 * np.pi * 80 * t)
    plosive = 0.15 * rng.normal(size=SR) * np.exp(-45 * t)
    assert not analyze(tmp_path, np.concatenate([pause, drum, plosive, np.sign(tone) * 0.2, np.clip(2 * tone, -1, 1)]))


def test_chunk_seams_and_absolute_time(monkeypatch):
    from audio_mcp import analysis

    monkeypatch.setattr(analysis, "CHUNK", 4096)
    x = np.full(SR, 0.1, dtype=np.float32)
    x[4096] += 0.5
    x[8190:9000] = 0
    issues = analysis.internal_faults(x, SR, 2.0)
    assert len(issues) == 2
    assert issues[0]["message"].count("2.0853s") == 1
    assert issues[1]["message"].count("2.1706s") == 1


def test_time_list_is_bounded(tmp_path):
    x = np.full(SR, 0.1, dtype=np.float32)
    x[1000::1000] += 0.5
    messages = analyze(tmp_path, x)
    assert len(messages) == 1
    assert messages[0].count(", ") == 4
