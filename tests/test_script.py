"""Exercise the tool with fixed transcripts instead of a downloaded model."""

import numpy as np
import soundfile as sf

from audio_mcp import server


def test_check_script(tmp_path, monkeypatch):
    lines = ["It's TAKE twenty-one!", "Go go now please", "blue", "turn left turn left", ""]
    expected = ["It’s take 21.", "go now", "red blue", "turn left", "missing"]
    clips = {}
    for i, text in enumerate(expected):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.zeros(8000), 16000)
        clips[str(path)] = text

    def fake(audio, model, language, word_timestamps):
        assert audio.sr == 16000 and not word_timestamps
        assert language == "en" and model == "tiny"
        return {"text": lines.pop(0), "language": "en"}

    monkeypatch.setattr(server.transcribe_mod, "transcribe", fake)
    rows = server.audio_check_script(clips, model="tiny", language="en")["files"]
    assert [row["path"] for row in rows] == list(clips)
    assert rows[0]["verdict"] == "check by ear"
    assert rows[1]["repeated"] == ["go"]
    assert rows[1]["extra"] == ["please"]
    assert rows[2]["missing"] == ["red"]
    assert rows[3]["repeated"] == ["turn", "left"]
    assert rows[4]["missing"] == ["missing"]
    assert all(row["verdict"] == "review differences" for row in rows[1:])


def test_comparison_limits_and_replacements():
    from audio_mcp.script import _compare, _words

    row = _compare(["take", "blue"], ["take", "green"])
    assert row["missing"] == ["blue"]
    assert row["extra"] == ["green"]
    assert not row["truncated"]
    row = _compare(["hello"], ["hello"] + ["more"] * 12)
    assert row["truncated"] and len(row["extra"]) == 10
    assert _words("1024", True) == _words("one thousand twenty-four", True)
    assert _words("21", False) == ["21"]
    assert _compare(["go", "go"], ["go", "go"])["verdict"] == "check by ear"
