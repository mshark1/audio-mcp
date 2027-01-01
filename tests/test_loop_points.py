"""Loop points stored in a WAV survive edits and stay on the same audio."""

import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_mcp import loops, process, server

SR = 8000
N, START, END = 16001, 4000, 12000  # an odd length, so 8-bit data needs a pad byte


def smpl(points, note=60):
    body = struct.pack("<9I", 0, 0, 125000, note, 0, 0, 0, len(points), 0)
    for i, (start, end, kind, count) in enumerate(points):
        body += struct.pack("<6I", i, kind, start, end - 1, 0, count)
    return b"smpl" + struct.pack("<I", len(body)) + body


def write(path, points=((START, END, 0, 0),), x=None, sr=SR, note=60):
    """A WAV whose loop points are added by hand, independently of the code under test."""
    if x is None:
        x = 0.3 * np.sin(2 * np.pi * 200 * np.arange(N) / sr)
    sf.write(str(path), x, sr, subtype="PCM_16")
    data = path.read_bytes() + smpl(points, note)
    path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
    return str(path)


def stored(path):
    """(start, end, kind, play count) per loop, read straight from the bytes. Also checks the file is well formed."""
    data = Path(path).read_bytes()
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    pos, found = 12, []
    while pos < len(data):
        name, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        if name == b"smpl":
            count = struct.unpack("<I", data[pos + 36 : pos + 40])[0]
            for i in range(count):
                _, kind, start, last, _, plays = struct.unpack_from("<6I", data, pos + 44 + 24 * i)
                found.append((start, last + 1, kind, plays))
        pos += 8 + size + (size & 1)
    assert pos == len(data)
    return found


def edit(tmp_path, ops, out="out.wav", src=None, **kw):
    rep = server.audio_process(src or write(tmp_path / "in.wav"), ops, str(tmp_path / out), **kw)
    return rep, (stored(rep["output"]) if out.endswith(".wav") else None)


@pytest.mark.parametrize(
    "ops, expected",
    [
        ([{"op": "gain", "db": -3}], (4000, 12000)),
        ([{"op": "lowpass", "hz": 1000}, {"op": "to_stereo"}], (4000, 12000)),
        ([{"op": "crop", "start": 0.25, "end": 1.75}], (2000, 10000)),
        ([{"op": "pad", "start": 0.5, "end": 1}], (8000, 16000)),
        ([{"op": "resample", "rate": 16000}], (8000, 24000)),
        ([{"op": "speed", "factor": 2}], (2000, 6000)),
        ([{"op": "reverse"}], (4001, 12001)),
        ([{"op": "pad", "start": 0.5}, {"op": "resample", "rate": 4000}, {"op": "crop", "start": 0.25}], (3000, 7000)),
    ],
)
def test_loop_points_follow_the_audio(tmp_path, ops, expected):
    rep, found = edit(tmp_path, ops)
    assert found == [(*expected, 0, 0)]
    assert rep["warnings"] == []


@pytest.mark.parametrize("subtype", ["PCM_U8", "PCM_16", "PCM_24", "FLOAT"])
def test_written_file_is_valid_in_every_sample_format(tmp_path, subtype):
    rep, found = edit(tmp_path, [{"op": "gain", "db": 0}], subtype=subtype)
    assert found == [(START, END, 0, 0)]
    assert sf.info(rep["output"]).frames == N


def test_every_loop_keeps_its_kind_play_count_and_root_note(tmp_path):
    points = [(0, N, 0, 0), (START, END, 1, 3), (100, 900, 2, 0)]
    src = write(tmp_path / "in.wav", points, note=72)
    rep, found = edit(tmp_path, [{"op": "gain", "db": -3}], src=src)
    assert found == points
    assert loops.read(tmp_path / "out.wav", N).root_note == (72, 0)


def test_whole_file_loop_stays_whole_after_resampling(tmp_path):
    src = write(tmp_path / "in.wav", [(0, N, 0, 0)])
    rep, found = edit(tmp_path, [{"op": "resample", "rate": 11025}], src=src)
    assert found == [(0, sf.info(rep["output"]).frames, 0, 0)]


def test_end_stored_one_frame_late_is_read_as_the_end_of_the_file(tmp_path):
    src = write(tmp_path / "in.wav", [(0, N + 1, 0, 0)])
    assert edit(tmp_path, [{"op": "gain", "db": 0}], src=src)[1] == [(0, N, 0, 0)]


def test_cutting_into_a_loop_keeps_the_rest_and_says_so(tmp_path):
    rep, found = edit(tmp_path, [{"op": "crop", "start": 0, "end": 1}])
    assert found == [(4000, 8000, 0, 0)]
    assert len(rep["warnings"]) == 1 and "crop cut into a loop" in rep["warnings"][0]


def test_cutting_a_loop_away_says_so(tmp_path):
    rep, found = edit(tmp_path, [{"op": "crop", "start": 0, "end": 0.25}])
    assert found == []
    assert "loop points were dropped" in rep["warnings"][0]


@pytest.mark.parametrize(
    "then, where",
    [
        ([{"op": "pad", "start": 1}], "1.500-2.000s"),
        ([{"op": "crop", "start": 0.25, "end": 0.75}], "0.250-0.500s"),
        ([{"op": "resample", "rate": 16000}], "0.500-1.000s"),
    ],
)
def test_warning_gives_the_final_position_after_later_edits(tmp_path, then, where):
    rep, _ = edit(tmp_path, [{"op": "crop", "end": 1}, *then])
    assert len(rep["warnings"]) == 1 and where in rep["warnings"][0]


def test_crossfading_a_cut_loop_settles_the_warning(tmp_path):
    rep, found = edit(tmp_path, [{"op": "crop", "end": 1}, {"op": "loop_crossfade", "seconds": 0.05}])
    assert found == [(0, 7600, 0, 0)] and rep["warnings"] == []


def test_many_loops_give_one_warning_per_kind(tmp_path):
    src = write(tmp_path / "in.wav", [(9000 + i, END + i, 0, 0) for i in range(60)])
    assert len(edit(tmp_path, [{"op": "crop", "end": 0.5}], src=src)[0]["warnings"]) == 1
    rep, found = edit(tmp_path, [{"op": "crop", "end": 1.25}], out="cut.wav", src=src)
    assert len(found) == 60 and len(rep["warnings"]) == 1 and "59 more" in rep["warnings"][0]


def test_more_loops_than_the_limit_says_so(tmp_path):
    src = write(tmp_path / "in.wav", [(i, END + i, 0, 0) for i in range(100)])
    rep, found = edit(tmp_path, [{"op": "gain", "db": 0}], src=src)
    assert len(found) == loops.MAX_LOOPS and "first 64 of the file's 100" in rep["warnings"][0]


def test_fine_tuning_is_kept_while_the_loop_length_is(tmp_path):
    src = tmp_path / "in.wav"
    write(src)
    data = bytearray(src.read_bytes())
    data[-8:-4] = struct.pack("<I", 0x80000000)
    src.write_bytes(data)
    for ops, fraction in (([{"op": "pad", "start": 1}], 0x80000000), ([{"op": "resample", "rate": 4000}], 0)):
        rep = server.audio_process(str(src), ops, str(tmp_path / "out.wav"), overwrite=True)
        assert struct.unpack("<I", Path(rep["output"]).read_bytes()[-8:-4])[0] == fraction


@pytest.mark.parametrize("op", [n for n in process.OPS if n not in ("mix", "append")])
def test_loop_moves_do_not_hold_the_audio_in_memory(op):
    params = {"gain": {"db": 0}, "highpass": {"hz": 50}, "lowpass": {"hz": 900}, "eq": {"hz": 500, "db": 1}}
    params |= {"low_shelf": {"hz": 500, "db": 1}, "high_shelf": {"hz": 500, "db": 1}, "resample": {"rate": 4000}}
    params |= {"speed": {"factor": 2}}
    x = 0.3 * np.sin(2 * np.pi * 200 * np.arange(N, dtype=np.float32) / SR)[:, None]
    x[6000:12000] = 0
    _, _, _, *move = process.OPS[op](x.astype(np.float32), SR, **params.get(op, {}))
    held = [c.cell_contents for c in (move[0].__closure__ or ())] if move else []
    assert not [v for v in held if isinstance(v, np.ndarray)]


def test_trim_silence_moves_loop_points(tmp_path):
    x = 0.3 * np.sin(2 * np.pi * 200 * np.arange(N) / SR)
    x += 0.2 * np.linspace(-1, 1, N)  # no two cycles alike
    x[:2000] = 0
    src = write(tmp_path / "in.wav", x=x)
    rep, found = edit(tmp_path, [{"op": "trim_silence", "pad_ms": 0}], src=src)
    start, end = found[0][:2]
    assert START - 2000 <= start < START - 1500
    before, after = sf.read(src, dtype="int16")[0], sf.read(rep["output"])[0]
    np.testing.assert_allclose(after[start:end], before[START:END] / 32768, atol=1e-6)  # the same audio loops


def test_shortened_pause_inside_a_loop_moves_only_its_end(tmp_path):
    x = 0.3 * np.sin(2 * np.pi * 200 * np.arange(N) / SR)
    x[6000:10000] = 0
    src = write(tmp_path / "in.wav", x=x)
    rep, found = edit(tmp_path, [{"op": "shorten_pauses", "max_s": 0.1}], src=src)
    removed = N - sf.info(rep["output"]).frames
    assert removed > 2500
    assert found == [(START, END - removed, 0, 0)]


def test_loop_crossfade_makes_existing_loop_points_cover_the_file(tmp_path):
    rep, found = edit(tmp_path, [{"op": "loop_crossfade", "seconds": 0.05}])
    assert found == [(0, N - 400, 0, 0)]


def test_mix_and_append_leave_the_loop_where_it_was(tmp_path):
    other = tmp_path / "other.wav"
    sf.write(str(other), np.full(4000, 0.1), SR)
    ops = [{"op": "mix", "path": str(other), "at": 1.9}, {"op": "append", "path": str(other), "gap": 0.1}]
    assert edit(tmp_path, ops)[1] == [(START, END, 0, 0)]


def test_format_that_cannot_keep_loop_points_says_so(tmp_path):
    rep, _ = edit(tmp_path, [{"op": "gain", "db": -3}], out="out.ogg")
    assert any("0.500-1.500s" in w and ".wav" in w for w in rep["warnings"])


def test_files_without_loop_points_get_none(tmp_path):
    sf.write(str(tmp_path / "plain.wav"), np.full(N, 0.1), SR)
    rep, found = edit(tmp_path, [{"op": "loop_crossfade"}], src=str(tmp_path / "plain.wav"))
    assert found == [] and rep["warnings"] == []


def test_batch_and_in_place_edits_keep_loop_points(tmp_path):
    (tmp_path / "in").mkdir()
    src = write(tmp_path / "in" / "a.wav")
    rep = server.audio_batch_process(str(tmp_path / "in"), [{"op": "gain", "db": -3}], str(tmp_path / "out"))
    assert stored(rep["results"][0]["output"]) == [(START, END, 0, 0)]
    server.audio_process(src, [{"op": "gain", "db": -3}], src, overwrite=True)
    assert stored(src) == [(START, END, 0, 0)]


def test_an_op_that_does_not_say_how_frames_move_drops_loop_points_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.setitem(process.OPS, "halve", lambda x, sr: (x[::2], sr, "halve"))
    rep, found = edit(tmp_path, [{"op": "halve"}])
    assert found == []
    assert rep["warnings"] == ["halve removed the file's loop points."]


@pytest.mark.parametrize("chunk", [b"smpl\x04\0\0\0abcd", b"smpl\xff\xff\xff\xff" + b"\xff" * 80])
def test_damaged_chunk_is_ignored(tmp_path, chunk):
    p = tmp_path / "in.wav"
    sf.write(str(p), np.full(N, 0.1), SR, subtype="PCM_16")
    p.write_bytes(p.read_bytes() + (b"\0" if p.stat().st_size & 1 else b"") + chunk)
    assert edit(tmp_path, [{"op": "gain", "db": 0}], src=str(p))[1] == []


def test_godot_music_still_loops_after_a_batch_edit(tmp_path):
    for name in ("before", "after"):
        (tmp_path / name / "music").mkdir(parents=True)
        (tmp_path / name / "project.godot").write_text("config_version=5\n")
        (tmp_path / name / "music" / "theme.wav.import").write_text(
            '[remap]\n\nimporter="wav"\n\n[params]\n\nedit/loop_mode=0\n'
        )
    write(tmp_path / "before" / "music" / "theme.wav")
    server.audio_batch_process(
        str(tmp_path / "before" / "music"), [{"op": "gain", "db": -3}], str(tmp_path / "after" / "music")
    )
    issues = server.audio_check_game_project(str(tmp_path / "after"))["issues"]
    assert not [i for i in issues if "doesn't loop" in i["problem"]]
