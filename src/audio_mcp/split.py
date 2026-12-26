"""Cut one recording into many files, at the quiet gaps or at given times."""

from __future__ import annotations

import math

import numpy as np

from .audio_io import Audio, AudioError, check_subtype, resolve_path, save
from .dsp import amp_db, quiet_spans, r

MAX_CLIPS = 500
KEEP_FORMATS = {".wav", ".flac", ".aif", ".aiff"}  # lossy sources become WAV rather than being encoded twice
BAD_NAME_CHARS = set('<>:"/\\|?*')
RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10))}


def _seconds(value, what: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise AudioError(f"{what} must be a number of seconds, 0 or more.")
    return value


def _check_name(name) -> str:
    """A clip name usable as a file name on every OS, or an AudioError."""
    name = str(name).strip()
    if (
        not name
        or name.endswith(".")
        or any(c in BAD_NAME_CHARS or ord(c) < 32 for c in name)
        or name.split(".")[0].strip().lower() in RESERVED_NAMES
    ):
        raise AudioError(
            f"'{name}' can't be used as a file name. Use a plain name without folders or any of <>:\"/\\|?*"
        )
    return name


def _from_segments(audio: Audio, segments, spans, threshold) -> list[dict]:
    if not isinstance(segments, list) or not segments:
        raise AudioError('segments must be a non-empty list, e.g. [{"start": 0.5, "end": 1.2, "name": "france"}].')
    clips = []
    t0, t1 = audio.offset, audio.offset + audio.duration
    for i, seg in enumerate(segments, 1):
        if not isinstance(seg, dict) or not {"start", "end"} <= seg.keys() or seg.keys() - {"start", "end", "name"}:
            raise AudioError(f"Segment #{i} must be an object with start, end and optionally name.")
        start, end = _seconds(seg["start"], f"Segment #{i} start"), _seconds(seg["end"], f"Segment #{i} end")
        if start < t0 - 1e-3 or end > t1 + 0.01:  # rounded times may run a hair past the end
            raise AudioError(f"Segment #{i} ({start:g}-{end:g}s) is outside the audio ({t0:g}-{t1:.3f}s).")
        a = max(0, round((start - t0) * audio.sr))
        b = min(audio.frames, round((end - t0) * audio.sr))
        if b <= a:
            raise AudioError(f"Segment #{i}: end ({end:g}s) must be after start ({start:g}s).")
        clip = {"a": a, "b": b, "name": seg.get("name")}
        if threshold is not None:
            edges = [
                edge
                for edge, at, limit in (("start", a, 0), ("end", b, audio.frames))
                if at != limit and not any(lo <= at <= hi for lo, hi in spans)
            ]
            if edges:
                clip["cuts_into_sound"] = edges
        clips.append(clip)
    return clips


def _from_gaps(audio: Audio, spans, pad_s: float, min_clip_s: float) -> tuple[list[dict], list[dict]]:
    """Whatever lies between the quiet spans, with up to `pad_s` of the gap (never more than half) on each side."""
    n, pad = audio.frames, int(pad_s * audio.sr)
    clips, skipped = [], []
    edges = [(0, 0), *spans, (n, n)]
    for (g0, a), (b, g1) in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        if b - a < min_clip_s * audio.sr:
            skipped.append({"start": r(audio.offset + a / audio.sr, 3), "end": r(audio.offset + b / audio.sr, 3)})
            continue
        before = a - g0 if g0 == 0 else (a - g0) // 2
        after = g1 - b if g1 == n else (g1 - b) // 2
        clips.append({"a": a - min(pad, before), "b": b + min(pad, after), "name": None})
    return clips, skipped


def split(
    audio: Audio,
    output_dir: str,
    segments: list[dict] | None = None,
    names: list[str] | None = None,
    min_gap_s: float = 0.5,
    threshold_db: float | None = None,
    pad_ms: float = 50.0,
    min_clip_s: float = 0.05,
    subtype: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Everything is checked before the first file is written, so a mistake never leaves half a set behind."""
    out_dir = resolve_path(output_dir)
    ext = audio.path.suffix.lower()
    ext = ext if ext in KEEP_FORMATS else ".wav"
    check_subtype(ext, subtype)
    min_gap_s = _seconds(min_gap_s, "min_gap_s")
    pad_s, min_clip_s = _seconds(pad_ms, "pad_ms") / 1000, _seconds(min_clip_s, "min_clip_s")
    if segments is not None:
        spans, threshold = quiet_spans(audio.samples, audio.sr, 0.0, threshold_db)
        clips, skipped = _from_segments(audio, segments, spans, threshold), []
    else:
        spans, threshold = quiet_spans(audio.samples, audio.sr, min_gap_s, threshold_db)
        if threshold is None:
            raise AudioError(
                "No quiet gaps stand out in this audio, so there is nothing to split at. Look at audio_timeline or "
                "audio_view, then pass threshold_db, or give exact `segments` (e.g. from audio_events or audio_transcribe)."
            )
        clips, skipped = _from_gaps(audio, spans, pad_s, min_clip_s)
        if not clips:
            raise AudioError(
                f"No sound above {threshold:.0f} dBFS lasts {min_clip_s:g}s; lower threshold_db or min_clip_s."
            )
    if len(clips) > MAX_CLIPS:
        raise AudioError(f"That makes {len(clips)} clips; the limit is {MAX_CLIPS}. Raise min_gap_s or use start/end.")

    def times(c):
        return audio.offset + c["a"] / audio.sr, audio.offset + c["b"] / audio.sr

    if names is not None:
        if not isinstance(names, list) or len(names) != len(clips):
            count = len(names) if isinstance(names, list) else "no list of"
            found = ", ".join("{:.2f}-{:.2f}s".format(*times(c)) for c in clips[:60])
            raise AudioError(
                f"Got {count} names for {len(clips)} clips; nothing was written. Clips: {found}. Adjust min_gap_s, "
                "threshold_db or min_clip_s, or pass `segments` with names."
            )
        for c, name in zip(clips, names):
            c["name"] = name
    width = max(2, len(str(len(clips))))
    dests, seen = [], set()
    for i, c in enumerate(clips, 1):
        name = f"{audio.path.stem}_{i:0{width}d}" if c["name"] is None else _check_name(c["name"])
        dest = resolve_path(out_dir / f"{name}{ext}")
        if str(dest).lower() in seen:
            raise AudioError(
                f"Two clips would be named '{dest.name}' (letter case is ignored). Give each its own name."
            )
        seen.add(str(dest).lower())
        if dest == audio.path:
            raise AudioError(f"Clip '{dest.name}' would replace the source recording. Choose another name or folder.")
        if dest.exists() and not overwrite and not dry_run:
            raise AudioError(f"{dest} already exists; nothing was written. Use another output_dir or overwrite=true.")
        dests.append(dest)

    rows, warnings = [], []
    for c, dest in zip(clips, dests):
        x = audio.samples[c["a"] : c["b"]]
        if not dry_run:
            _, w = save(x, audio.sr, dest, overwrite=overwrite, subtype=subtype)
            warnings += [f"{dest.name}: {m}" for m in w]
        start, end = times(c)
        row = {"file": dest.name, "start": r(start, 3), "end": r(end, 3), "duration_s": r(end - start, 3)}
        row["peak_dbfs"] = r(amp_db(np.max(np.abs(x))), 1)
        if "cuts_into_sound" in c:
            row["cuts_into_sound"] = c["cuts_into_sound"]
        rows.append(row)
    return {
        "output_dir": str(out_dir),
        "written": 0 if dry_run else len(rows),
        "clip_count": len(rows),
        "threshold_dbfs": r(threshold, 1),
        "clips": rows,
        **({"skipped_short_sounds": skipped[:50]} if skipped else {}),
        "warnings": warnings,
    }
