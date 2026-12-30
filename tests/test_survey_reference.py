"""audio_batch_survey(reference=...): sets that are meant to differ in loudness, against known gains."""

import numpy as np
import pytest
import soundfile as sf

from audio_mcp import server
from audio_mcp.audio_io import AudioError

SR = 48000


def tone(db, seconds=1.0, hz=1000):
    return 0.1 * 10 ** (db / 20) * np.sin(2 * np.pi * hz * np.arange(int(SR * seconds)) / SR)


def make_set(folder, sr=SR, **files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, x in files.items():
        sf.write(str(folder / f"{name}.wav"), x, sr, subtype="FLOAT")
    return str(folder)


def diffs(out, key="lufs_momentary_max"):
    return {f["name"].removesuffix(".wav"): f["vs_reference"][key] for f in out["files"]}


def test_differences_equal_the_gains_and_are_not_a_fault(tmp_path):
    gains = {"alarm": 0.0, "finish": 1.7, "warning": -4.4, "info": -11.5, "level": 0.3}
    folder = make_set(tmp_path / "ui", **{k: tone(g) for k, g in gains.items()})
    out = server.audio_batch_survey(folder, reference="alarm.wav")
    for key in ("lufs_momentary_max", "lufs"):
        assert diffs(out, key) == pytest.approx(gains, abs=0.011)  # rows are rounded to 0.01
    assert out["findings"] == [
        "Louder than alarm.wav at their loudest moment: finish.wav (+1.7 LU).",
        "Quieter than alarm.wav at their loudest moment: info.wav (-11.5 LU), warning.wav (-4.4 LU).",
        "Level with alarm.wav at their loudest moment (within 0.5 LU): level.wav (+0.3 LU).",
        "Sample rate, channels, format and leading silence are consistent.",
    ]
    assert out["suggested_fixes"] == []

    plain = server.audio_batch_survey(folder)
    assert any("equally loud" in f for f in plain["findings"]) and any("set median" in f for f in plain["findings"])
    assert plain["suggested_fixes"][0]["why"].endswith("; skip this if the files are meant to differ")
    # Apart from the new key, the rows and stats don't depend on the reference.
    assert [{k: v for k, v in f.items() if k != "vs_reference"} for f in out["files"]] == plain["files"]
    assert out["stats"] == plain["stats"]


def test_level_boundary_agrees_with_the_number_shown(tmp_path):
    folder = make_set(tmp_path, ref=tone(0), a=tone(0.53), b=tone(-0.53), c=tone(0.57), d=tone(-0.57))
    louder, quieter, level, _ = server.audio_batch_survey(folder, reference="ref.wav")["findings"]
    assert "c.wav (+0.6 LU)." in louder and "d.wav (-0.6 LU)." in quieter
    assert "a.wav (+0.5 LU)" in level and "b.wav (-0.5 LU)" in level


def test_other_checks_stay(tmp_path):
    folder = make_set(tmp_path, ref=tone(0), a=tone(-20), padded=np.concatenate([np.zeros(SR // 5), tone(0)]))
    make_set(tmp_path, sr=44100, rate=tone(0))
    out = server.audio_batch_survey(folder, reference="ref.wav")
    text = " ".join(out["findings"])
    assert "Mixed sample rate" in text and "start with silence" in text and "are consistent" not in text
    ops = [op["op"] for s in out["suggested_fixes"] for op in s["audio_batch_process_operations"]]
    assert ops == ["resample", "trim_silence"]


def test_long_and_mixed_length_sets(tmp_path):
    # Without a reference these take the integrated-loudness fix, a separate code path from the short sets.
    for i, files in enumerate(
        (
            {"ref": tone(0, 11), "a": tone(-12, 11), "b": tone(-9, 11)},
            {"ref": tone(0, 11), "a": tone(-12, 1), "b": tone(-9, 11)},
        )
    ):
        folder = make_set(tmp_path / str(i), **files)
        plain = server.audio_batch_survey(folder)
        assert plain["suggested_fixes"] and all("meant to differ" in s["why"] for s in plain["suggested_fixes"])
        out = server.audio_batch_survey(folder, reference="ref.wav")
        assert diffs(out) == pytest.approx({"ref": 0, "a": -12, "b": -9}, abs=0.011)
        assert out["suggested_fixes"] == [] and len(out["findings"]) == 2


def test_clips_too_short_for_integrated_loudness(tmp_path):
    folder = make_set(tmp_path, ref=tone(0, 0.2), a=tone(-8, 0.2), long=tone(0, 1))
    out = server.audio_batch_survey(folder, reference="ref.wav")
    assert diffs(out)["a"] == pytest.approx(-8, abs=0.011)
    assert diffs(out, "lufs") == {"ref": None, "a": None, "long": None}


def test_silent_files_are_not_given_a_number(tmp_path):
    folder = make_set(tmp_path, silent=np.zeros(SR), a=tone(0), b=tone(-20))
    out = server.audio_batch_survey(folder, reference="silent.wav")
    assert set(diffs(out).values()) == {None} and set(diffs(out, "lufs").values()) == {None}
    assert "silent.wav is silent" in out["findings"][0]
    assert not any("median" in f or "equally" in f for f in out["findings"]) and out["suggested_fixes"] == []

    out = server.audio_batch_survey(folder, reference="a.wav")
    assert diffs(out)["silent"] is None and diffs(out)["b"] == pytest.approx(-20, abs=0.011)
    assert any(f == "Silent, so not compared with a.wav: silent.wav." for f in out["findings"])


def test_one_file_set(tmp_path):
    out = server.audio_batch_survey(make_set(tmp_path, only=tone(0)), reference="only.wav")
    assert out["files"][0]["vs_reference"] == {"lufs_momentary_max": 0.0, "lufs": 0.0}
    assert "only file surveyed" in out["findings"][0]


def test_long_lists_are_capped_with_the_largest_first(tmp_path):
    folder = make_set(tmp_path, ref=tone(0), **{f"q{i:02}": tone(-i, 0.4) for i in range(1, 14)})
    finding = server.audio_batch_survey(folder, reference="ref.wav")["findings"][0]
    assert "loudest moment: q13.wav (-13.0 LU), q12.wav" in finding and finding.endswith(
        "q04.wav (-4.0 LU) and 3 more."
    )


def test_ambiguous_name_needs_a_path(tmp_path, monkeypatch):
    make_set(tmp_path / "set" / "boss", alarm=tone(-6))
    folder = make_set(tmp_path / "set", alarm=tone(0), x=tone(-3))
    with pytest.raises(AudioError, match="2 files are named 'alarm.wav'; pass the reference's full path"):
        server.audio_batch_survey(folder, reference="alarm.wav")
    monkeypatch.setenv("AUDIO_MCP_ROOT", str(tmp_path))
    # Absolute, relative to the folder, and relative to where the target path itself starts.
    for ref in (str(tmp_path / "set" / "boss" / "alarm.wav"), "boss/alarm.wav", "set/boss/alarm.wav"):
        assert diffs(server.audio_batch_survey("set", reference=ref))["x"] == pytest.approx(3, abs=0.011)
    assert diffs(server.audio_batch_survey("set", reference="set/alarm.wav"))["x"] == pytest.approx(-3, abs=0.011)
    # Findings must tell the two apart: by path within the folder, or in full for a list of files.
    out = server.audio_batch_survey(folder, reference="boss/alarm.wav")
    assert out["findings"][0] == (
        "Louder than boss/alarm.wav at their loudest moment: alarm.wav (+6.0 LU), x.wav (+3.0 LU)."
    )
    top, boss = (str((tmp_path / "set" / p).resolve()) for p in ("alarm.wav", "boss/alarm.wav"))
    out = server.audio_batch_survey([top, boss], reference=top)
    assert out["findings"][0] == f"Quieter than {top} at their loudest moment: {boss} (-6.0 LU)."


def test_same_file_listed_twice_is_not_ambiguous(tmp_path):
    make_set(tmp_path, ref=tone(0), a=tone(-6))
    ref, a = str(tmp_path / "ref.wav"), str(tmp_path / "a.wav")
    out = server.audio_batch_survey([ref, a, ref], reference="ref.wav")
    assert [f["vs_reference"]["lufs"] for f in out["files"]] == pytest.approx([0, -6, 0], abs=0.011)
    assert "ref.wav (" not in " ".join(out["findings"])


def test_reference_outside_the_set_or_unreadable(tmp_path):
    folder = make_set(tmp_path / "set", a=tone(0), sfx_b=tone(0))
    make_set(tmp_path, alarm=tone(0))
    for kw in ({"reference": str(tmp_path / "alarm.wav")}, {"reference": "a.wav", "pattern": "sfx*"}):
        with pytest.raises(AudioError, match="is not one of the . files surveyed"):
            server.audio_batch_survey(folder, **kw)
    (tmp_path / "set" / "junk.wav").write_bytes(b"not audio")
    with pytest.raises(AudioError, match="The reference junk.wav could not be analyzed: Could not decode"):
        server.audio_batch_survey(folder, reference="junk.wav")
    assert server.audio_batch_survey(folder, reference="a.wav")["unreadable"]
