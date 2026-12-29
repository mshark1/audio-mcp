"""Folder-level work: survey many files for consistency, and apply one edit chain to many files."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .analysis import SMALL_SPEAKER_NOTE, analyze, quick_levels
from .audio_io import DEFAULT_SUBTYPES, AudioError, check_subtype, load, readable_extensions, resolve_path, save
from .dsp import r
from .process import apply_chain

MAX_FILES = 500
FULL_ANALYSIS_LIMIT_S = 600.0
# Up to this length a file is heard as one sound, so its loudest moment matters more than its average.
SHORT_FILE_S = 10.0
MOMENTARY_RANGE_LIMIT_DB = 5.0


def collect(target: str | list[str], pattern: str = "*") -> list[Path]:
    """Files from a directory (recursive glob) or an explicit list of paths."""
    if isinstance(target, list):
        paths = [resolve_path(p) for p in target]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise AudioError(f"Files not found: {missing[:10]}")
    else:
        d = resolve_path(target)
        if not d.is_dir():
            raise AudioError(f"Not a directory: {d}. Pass a folder or a list of file paths.")
        exts = readable_extensions()
        paths = sorted(p for p in d.rglob(pattern) if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise AudioError(f"No audio files found ({', '.join(sorted(readable_extensions()))}).")
    if len(paths) > MAX_FILES:
        raise AudioError(
            f"{len(paths)} files is more than the {MAX_FILES} limit; narrow it with `pattern` or a subfolder."
        )
    return paths


def survey(target: str | list[str], pattern: str = "*") -> dict:
    """Analyze every file and report how consistent the set is, with outliers and suggested fixes."""
    rows, errors = [], []
    for p in collect(target, pattern):
        try:
            audio = load(p, end=FULL_ANALYSIS_LIMIT_S)
            rep = analyze(audio, pitch=False, rhythm=False)
        except AudioError as e:
            errors.append(f"{p.name}: {e}")
            continue
        lv, si, sp = rep["levels"], rep["silence"], rep["spectrum"]
        rows.append(
            {
                "file": str(p),
                "name": p.name,
                "duration_s": rep["duration_s"],
                "sample_rate": rep["sample_rate"],
                "channels": rep["channels"],
                "format": rep["format"],
                "lufs": lv["lufs_integrated"],
                "lufs_momentary_max": lv["lufs_momentary_max"],
                "rms_dbfs": lv["rms_dbfs"],
                "true_peak_dbtp": lv["true_peak_dbtp"],
                "small_speaker": {k: rep["small_speaker"][k] for k in ("lufs_momentary_max", "loss_db")},
                "leading_silence_s": si.get("leading_s"),
                "trailing_silence_s": si.get("trailing_s"),
                "centroid_hz": sp.get("centroid_hz"),
                "issues": [f"{i['severity']}: {i['message']}" for i in rep["issues"] if i["severity"] != "info"],
            }
        )
    if not rows:
        raise AudioError("No file could be analyzed: " + "; ".join(errors[:5]))

    findings, suggestions = [], []
    # Loudness: integrated LUFS where defined; for sets of short one-shots, momentary max loudness (any length).
    use_lufs = sum(row["lufs"] is not None for row in rows) >= 0.8 * len(rows)
    key = "lufs" if use_lufs else "lufs_momentary_max"
    vals = np.array([row[key] for row in rows if row[key] is not None])
    med = float(np.median(vals))
    spread = float(np.percentile(vals, 90) - np.percentile(vals, 10)) if len(vals) > 1 else 0.0
    unit = "LUFS" if use_lufs else "LUFS momentary max"
    loud = [(row["name"], row[key]) for row in rows if row[key] is not None and abs(row[key] - med) > 6]
    for name, v in loud:
        findings.append(
            f"{name} is {abs(v - med):.1f} dB {'louder' if v > med else 'quieter'} than the set median ({v:.1f} vs {med:.1f} {unit})."
        )
    # Short sounds can match on average and still differ at their loudest moment (a decaying and a steady one).
    moments = [(row["lufs_momentary_max"], row) for row in rows if row["lufs_momentary_max"] is not None]
    momentary_range = max(v for v, _ in moments) - min(v for v, _ in moments) if moments else None
    short = sorted(((v, row) for v, row in moments if row["duration_s"] <= SHORT_FILE_S), key=lambda m: m[0])
    uneven = len(short) > 1 and short[-1][0] - short[0][0] > MOMENTARY_RANGE_LIMIT_DB
    if uneven:
        (low, quietest), (high, loudest) = short[0], short[-1]
        findings.append(
            f"Short files differ by {high - low:.1f} dB at their loudest moment (LUFS momentary max): "
            f"{loudest['name']} {high:.1f}, {quietest['name']} {low:.1f}. They won't sound equally loud."
        )
    all_short = len(short) == len(moments)
    if uneven and (all_short or not (spread > 6 or loud)):
        fix = {
            "why": f"loudest moments of the short files (up to {SHORT_FILE_S:g} s) span {high - low:.1f} dB",
            # No limiter: clicks too short to reach the target stay light rather than being crushed.
            "audio_batch_process_operations": [
                {
                    "op": "normalize_lufs",
                    "lufs": round(float(np.median([v for v, _ in short]))),
                    "measure": "momentary_max",
                    "ceiling_db": -1,
                }
            ],
        }
        if not all_short:
            fix["target"] = [row["file"] for _, row in short]  # pass this instead of the folder
        suggestions.append(fix)
    elif (spread > 6 or loud) and not (use_lufs and all_short):
        # (An all-short set that is even at its loudest moments needs no fix; matching averages would undo that.)
        if use_lufs:
            op = {"op": "normalize_lufs", "lufs": round(med), "limit": True}
        else:
            # Short one-shots: match loudness but don't limit; clicks too short to reach the target should stay
            # light (they stop at the true-peak ceiling) rather than be crushed by a limiter.
            op = {"op": "normalize_lufs", "lufs": round(med), "measure": "momentary_max", "ceiling_db": -1}
        suggestions.append(
            {
                "why": f"loudness spread is {spread:.1f} dB (10th-90th percentile)",
                "audio_batch_process_operations": [op],
            }
        )

    for field, label in (("sample_rate", "sample rate"), ("channels", "channel count"), ("format", "format")):
        counts = Counter(row[field] for row in rows)
        if len(counts) > 1:
            common = counts.most_common(1)[0][0]
            odd = [row["name"] for row in rows if row[field] != common]
            findings.append(
                f"Mixed {label}: most files are {common}; different: {odd[:10]}{' ...' if len(odd) > 10 else ''}."
            )
            if field == "sample_rate":
                suggestions.append(
                    {
                        "why": "mixed sample rates",
                        "audio_batch_process_operations": [{"op": "resample", "rate": common}],
                    }
                )

    padded = [row["name"] for row in rows if (row["leading_silence_s"] or 0) > 0.05]
    if padded and len(padded) < len(rows):
        findings.append(f"{len(padded)} file(s) start with silence (>50 ms) while others don't: {padded[:10]}.")
        suggestions.append(
            {
                "why": "inconsistent leading silence (delays playback of one-shots)",
                "audio_batch_process_operations": [{"op": "trim_silence"}],
            }
        )
    problem = [row["name"] for row in rows if row["issues"]]
    if problem:
        findings.append(f"{len(problem)} file(s) have warnings or errors (see each file's `issues`): {problem[:10]}.")

    compared = f"integrated LUFS{' and LUFS momentary max' if len(short) > 1 else ''}" if use_lufs else unit
    return {
        "file_count": len(rows),
        "findings": findings
        or [f"The set is consistent in loudness ({compared}), sample rate, channels, format and leading silence."],
        "suggested_fixes": suggestions,
        "stats": {
            f"median_{key}": r(med, 1),
            f"spread_{key}_p10_p90": r(spread, 1),
            "range_lufs_momentary_max": r(momentary_range, 1),  # loudest file minus quietest
            "total_duration_s": r(sum(row["duration_s"] for row in rows), 1),
            "sample_rates": dict(Counter(row["sample_rate"] for row in rows)),
        },
        "small_speaker_note": SMALL_SPEAKER_NOTE,
        "files": rows,
        **({"unreadable": errors} if errors else {}),
    }


def process_many(
    target: str | list[str],
    operations: list[dict],
    output_dir: str,
    pattern: str = "*",
    overwrite: bool = False,
    subtype: str | None = None,
) -> dict:
    """Apply one edit chain to many files, writing results (same names) into output_dir."""
    paths = collect(target, pattern)
    out_dir = resolve_path(output_dir)
    if any(p.parent == out_dir for p in paths) and not overwrite:
        raise AudioError(
            "output_dir contains the input files; choose a different folder (or pass overwrite=true to replace them)."
        )
    base = resolve_path(target) if isinstance(target, str) else None
    dests = {}
    for p in paths:
        dest = out_dir / (p.relative_to(base) if base else Path(p.name))
        dests[p] = dest if dest.suffix.lower() in DEFAULT_SUBTYPES else dest.with_suffix(".wav")
    # A flat list or conversion to WAV can map different inputs to one output.
    # Even overwrite=True should not silently discard an earlier result.
    seen = set()
    for p in paths:
        dest = resolve_path(dests[p])
        if dest in seen:
            raise AudioError(f"Multiple inputs have the same output: {dest}. Rename them or process separately.")
        if dest != p and dest in dests:
            raise AudioError(f"Output {dest} would replace another input. Choose a different output folder.")
        seen.add(dest)
    # A bad subtype would fail every file the same way, so refuse before writing anything.
    for ext in sorted({d.suffix.lower() for d in dests.values()}):
        check_subtype(ext, subtype)
    results, errors = [], []
    for p in paths:
        try:
            audio = load(p)
            x, sr, log = apply_chain(audio, operations)
            written, warnings = save(x, sr, dests[p], overwrite=overwrite, subtype=subtype)
            after = quick_levels(x, sr)
            results.append(
                {
                    "file": p.name,
                    "output": str(written),
                    "lufs": after["lufs_integrated"],
                    "peak_dbfs": after["peak_dbfs"],
                    "notes": log,
                    "warnings": warnings,
                }
            )
        except AudioError as e:
            errors.append(f"{p.name}: {e}")
    return {
        "processed": len(results),
        "failed": len(errors),
        "output_dir": str(out_dir),
        "results": results,
        "errors": errors,
    }
