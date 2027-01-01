"""Loop points stored in WAV files (the RIFF 'smpl' chunk), kept through edits.

soundfile neither reports nor writes this chunk, so it's read and appended here. Game engines and samplers use it:
Godot's default import setting, "Detect From WAV", loops a file only if the chunk is there.
Layout: nine uint32 header fields (the eighth is the loop count), then six per loop: id, type, start, end, fraction, play
count. `end` is the last frame played; in this module a loop's `end` is exclusive, like a Python slice.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

MAX_LOOPS = 64


@dataclass(frozen=True)
class Loop:
    start: int
    end: int
    kind: int = 0  # 0 forward, 1 ping-pong, 2 backward
    play_count: int = 0  # 0 = forever
    fraction: int = 0  # fine tuning of the loop length, for samplers
    cut_by: str = ""  # the edit that removed part of this loop


@dataclass
class LoopPoints:
    loops: list[Loop] = field(default_factory=list)
    root_note: tuple[int, int] = (60, 0)  # MIDI note and fraction, which samplers read from the same chunk
    notes: list[str] = field(default_factory=list)  # loop points lost so far, at most one line per edit

    def moved(self, move, old_len: int, new_len: int, op: str) -> LoopPoints:
        """The loop points after an edit. `move(start, end)` gives a loop's new position, which may reach outside the
        audio; None means the edit kept every frame where it was."""
        if not self.loops or (move is None and old_len == new_len):
            return self
        if move is None:
            return replace(self, loops=[], notes=[*self.notes, f"{op} removed the file's loop points."])
        kept, lost = {}, 0  # a dict keeps the order and drops duplicates
        for loop in self.loops:
            a, b = move(loop.start, loop.end)
            start, end = max(0, a), min(new_len, b)
            if end - start < 2:
                lost += 1
                continue
            cut_by = loop.cut_by or (op if (start, end) != (a, b) else "")
            if op == "loop_crossfade":
                cut_by = ""  # it has just made a clean seam
            fraction = loop.fraction if end - start == loop.end - loop.start else 0
            kept[replace(loop, start=start, end=end, fraction=fraction, cut_by=cut_by)] = None
        notes = self.notes
        if lost:
            what = "a loop, so its" if lost == 1 else f"{lost} loops, so their"
            notes = [*notes, f"{op} removed the audio of {what} loop points were dropped."]
        return replace(self, loops=list(kept), notes=notes)

    def warnings(self, sr: int) -> list[str]:
        """What the caller should know once all edits are done, with the loops' final positions."""
        out = list(self.notes)
        cut = [loop for loop in self.loops if loop.cut_by]
        if cut:
            first, more = cut[0], f" ({len(cut) - 1} more loops were cut too)" if len(cut) > 1 else ""
            out.append(
                f"{first.cut_by} cut into a loop, which now runs {first.start / sr:.3f}-{first.end / sr:.3f}s{more}. "
                "Check that it still loops cleanly."
            )
        return out


def read_chunk(path: Path, name: bytes, limit: int) -> bytes | None:
    """Up to `limit` bytes of the first RIFF chunk called `name`, or None if there isn't one."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            for _ in range(10000):
                ch = f.read(8)
                if len(ch) < 8:
                    return None
                size = struct.unpack("<I", ch[4:])[0]
                if ch[:4] == name:
                    return f.read(min(size, limit))
                f.seek(size + (size & 1), 1)
    except OSError:
        return None
    return None


def read(path: Path, frames: int) -> LoopPoints:
    """The loop points of a WAV with `frames` frames. Empty if it has none or they make no sense.
    Plain RIFF only: the rare RF64 and big-endian RIFX variants are not read."""
    limit = 36 + 24 * MAX_LOOPS
    data = read_chunk(path, b"smpl", limit)
    if data is None or len(data) < 36:
        return LoopPoints()
    header = struct.unpack("<9I", data[:36])
    loops = []
    for i in range(min(header[7], (len(data) - 36) // 24)):
        _id, kind, start, last, fraction, count = struct.unpack_from("<6I", data, 36 + 24 * i)
        end = min(last + 1, frames)  # some programs store the length instead of the last frame
        if end - start >= 2:
            loops.append(Loop(start, end, kind, count, fraction))
    notes = (
        [f"Only the first {MAX_LOOPS} of the file's {header[7]} loops were kept."]
        if len(data) == limit and header[7] > MAX_LOOPS
        else []
    )
    return LoopPoints(loops, (header[3], header[4]), notes)


def append(path: Path, points: LoopPoints, sr: int) -> None:
    """Add a 'smpl' chunk to the end of a WAV that has just been written."""
    note, fraction = points.root_note
    body = struct.pack("<9I", 0, 0, round(1e9 / sr), note, fraction, 0, 0, len(points.loops), 0)
    for i, loop in enumerate(points.loops):
        body += struct.pack("<6I", i, loop.kind, loop.start, loop.end - 1, loop.fraction, loop.play_count)
    with open(path, "r+b") as f:
        size = f.seek(0, os.SEEK_END)
        if size & 1:  # chunks start on even bytes
            f.write(b"\0")
        f.write(b"smpl" + struct.pack("<I", len(body)) + body)
        size = f.tell()
        f.seek(4)
        f.write(struct.pack("<I", size - 8))
