"""MCP server exposing the audio tools."""

from __future__ import annotations

import functools

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import analysis, audio_io, batch, delivery, events, godot, pitch, script, synth
from . import compare as compare_mod
from . import process as process_mod
from . import render as render_mod
from . import split as split_mod
from . import transcribe as transcribe_mod
from .audio_io import AudioError

INSTRUCTIONS = """Tools for perceiving and editing audio. You cannot hear audio directly; these tools turn sound into
numbers, images and note lists you can reason about.

Typical loop: audio_analyze (measurements + an `issues` list) -> audio_events / audio_view (what happens when) ->
audio_process (fix, writes a new file) -> audio_compare (verify what changed).
For many files: audio_batch_survey (consistency + suggested fixes) -> audio_batch_process.
One recording holding many takes, words or sounds: audio_split -> audio_batch_survey.
Reads WAV, FLAC, OGG/Vorbis, Opus, MP3, AIFF, CAF; with FFmpeg installed also M4A/AAC, WMA and the audio of
video files (MP4, MOV, WebM, MKV). Edited files are written as WAV/FLAC/OGG/AIFF/MP3.
Use absolute paths. Times are seconds. Levels are dBFS (0 = digital maximum). Loudness references:
-14 LUFS music streaming, -16 LUFS podcasts/voice, -23 LUFS broadcast (EBU R128).
Pitch/melody tools assume one note at a time; chords and full mixes give approximate results."""

mcp = MCPServer("audio", instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES_FILE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def tool(**kwargs):
    """Register an MCP tool whose unexpected exceptions still reach the caller as a readable error.

    Expected problems raise AudioError (a ToolError) with advice. Anything else is a bug: by default the MCP SDK
    would hide it behind "Error executing tool", leaving the agent nothing to act on or report."""

    def register(fn):
        @functools.wraps(fn)
        def safe(*args, **kw):
            try:
                return fn(*args, **kw)
            except ToolError:
                raise
            except MemoryError:
                raise AudioError("Ran out of memory. Pass start/end to work on a shorter section.") from None
            except Exception as e:
                raise AudioError(
                    f"Internal error in {fn.__name__}: {type(e).__name__}: {e}. This is a bug in audio-mcp; "
                    "please report it at the project's issue tracker with the call and a description of the input."
                ) from e

        mcp.tool(**kwargs)(safe)
        return safe

    return register


@tool(annotations=READ_ONLY)
def audio_info(path: str) -> dict:
    """Fast metadata without decoding: format, sample rate, channels, duration.
    Files read through FFmpeg (M4A/AAC, WMA, MP4/MOV/WebM/MKV video) report decoded_via="ffmpeg", the container
    as format and the codec as subtype; without FFmpeg they fail with install instructions.
    If `path` is a directory, lists the audio files inside it (recursively)."""
    p = audio_io.resolve_path(path)
    return audio_io.list_audio(p) if p.is_dir() else audio_io.file_info(p)


@tool(annotations=READ_ONLY)
def audio_analyze(
    path: str, start: float | None = None, end: float | None = None, pitch: bool = True, rhythm: bool = True
) -> dict:
    """Measure an audio file (or the start..end section): peak/true-peak/RMS/LUFS loudness, clipping, DC offset,
    a loudness sparkline over time, silence and noise floor, stereo correlation/width/balance, spectral balance
    (band energy, brightness, tonal vs noisy, strongest frequencies as notes), pitch, onsets/tempo,
    start/end clicks and loop-seam quality. `small_speaker` estimates how much quieter the loudest moment gets on a
    phone or laptop speaker (`loss_db`, from a fixed 500 Hz high-pass; real devices vary).
    Ends with `issues`: plain-language problems ranked by severity.
    Set pitch/rhythm to false to run faster."""
    return analysis.analyze(audio_io.load(path, start, end), pitch=pitch, rhythm=rhythm)


@tool(annotations=READ_ONLY)
def audio_timeline(path: str, segments: int = 24, start: float | None = None, end: float | None = None) -> dict:
    """How the sound changes over time: per-segment RMS, peak and brightness, plus a loudness sparkline.
    Streams the file, so it works on recordings of any length; use it to find where to zoom in."""
    return analysis.timeline(path, segments, start, end)


@tool(annotations=WRITES_FILE)  # only with save_to, but the hint covers every call the tool can make
def audio_view(
    path: str,
    kind: str = "both",
    start: float | None = None,
    end: float | None = None,
    freq_scale: str = "log",
    max_freq: float | None = None,
    pitch_overlay: bool = False,
    save_to: str | None = None,
    overwrite: bool = False,
) -> Image:
    """Render a picture of the sound. kind: 'both' (waveform above spectrogram), 'waveform' or 'spectrogram'.
    Spectrogram: time left to right, frequency bottom to top, brighter = louder. The default log scale is spaced like
    musical pitch, labels every C, E and A, and keeps the notes of a chord apart. Horizontal lines are pitched
    tones/harmonics, vertical stripes are clicks/transients, diffuse haze is noise. Red dashed lines on the
    waveform mark 0 dBFS (clipping). Zoom with start/end; pitch_overlay draws the detected f0 in cyan.
    save_to optionally also writes the PNG to disk; an existing file is only replaced with overwrite=true."""
    out = audio_io.check_writable(save_to, overwrite) if save_to else None
    png = render_mod.render(audio_io.load(path, start, end), kind, freq_scale, max_freq, pitch_overlay)
    if out:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(png)
        except OSError as e:
            raise AudioError(f"Could not write {out}: {e}") from None
    return Image(data=png, format="png")


@tool(annotations=READ_ONLY)
def audio_melody(
    path: str, start: float | None = None, end: float | None = None, fmin: float = 50.0, fmax: float = 2000.0
) -> dict:
    """Transcribe a monophonic line (voice, whistle, solo instrument, synth lead, SFX pitch) into notes with
    start times, durations, note names and cents deviation, plus a compact text form.
    Narrow fmin/fmax to the expected range for better accuracy (e.g. bass 40-400, voice 80-1000)."""
    audio = audio_io.load(path, start, end)
    return pitch.melody(audio.mono, audio.sr, audio.offset, fmin, fmax)


@tool(annotations=READ_ONLY)
def audio_events(
    path: str,
    start: float | None = None,
    end: float | None = None,
    threshold_db: float | None = None,
    split_on_onsets: bool = True,
) -> dict:
    """Split the audio into distinct sound events (hits, notes, words/syllables, SFX layers) and describe each:
    start/end, level, attack, whether it is held, fades or swells (`decay_db`: level near the end relative to the
    peak), tonal vs noisy, brightness, pitch and pitch glide. `as_text` gives one line per event, e.g.
    "0.52-0.81s | -14dB | tonal | bright | glide A5->A4 (-12st, fades 20dB) | sharp attack". Also reports spacing
    regularity and the sequence of pitches. Quieter repeats at a steady delay are marked "possible echo" (`echo_of`:
    index of the event repeated; a deliberate repeat can look the same), and `without_echoes` counts the rest. The threshold adapts to the background level; set threshold_db
    (dBFS) to override. split_on_onsets=false keeps continuous sounds (e.g. a sentence) as one event."""
    return events.detect_events(audio_io.load(path, start, end), threshold_db, split_on_onsets)


@tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
def audio_transcribe(
    path: str,
    start: float | None = None,
    end: float | None = None,
    model: str = transcribe_mod.DEFAULT_MODEL,
    language: str | None = None,
    word_timestamps: bool = True,
    initial_prompt: str | None = None,
) -> dict:
    """Speech to text (Whisper, runs locally). Returns the text, timed segments, per-word timings with
    confidence, detected language, speaking rate, long pauses and `uncertain_words` (likely mis-hearings).
    model: tiny/base/small/medium/large-v3/turbo (bigger = more accurate, slower; first use downloads it).
    language: ISO code like "en" to skip detection. initial_prompt: names or jargon to help spelling.
    Use start/end to transcribe part of a long recording."""
    return transcribe_mod.transcribe(audio_io.load(path, start, end), model, language, word_timestamps, initial_prompt)


@tool(annotations=READ_ONLY)
def audio_check_script(
    clips: dict[str, str], model: str = transcribe_mod.DEFAULT_MODEL, language: str | None = None
) -> dict:
    """Check 1–50 short voice clips against a script with local Whisper (speech extra).
    Map each file path to its expected line (up to 1000 characters). Reports up to ten missing,
    extra and repeated words per clip. Ignores case and punctuation, expands English integers
    below one million. Check by ear even on a match. First use may download the model."""
    return script.check_script(clips, model, language)


@tool(annotations=READ_ONLY)
def audio_batch_survey(target: str | list[str], pattern: str = "*", reference: str | None = None) -> dict:
    """Analyze a folder (recursive; filter with a glob `pattern` like "*.wav" or "footstep*") or a list of
    files, and report how consistent they are: loudness outliers, short sounds (up to 10 s) whose loudest moments
    differ by more than 5 dB, mixed sample rates/channels/formats,
    inconsistent leading silence, files with problems. Includes `suggested_fixes` with ready-to-use
    operations for audio_batch_process (if a fix has `target`, pass that file list instead of the folder), and a
    per-file table (including each file's estimated small-speaker loss).
    reference: for sets that are MEANT to differ in loudness (an alarm above a warning above an info blip), the
    name or path of one file in the set, e.g. "alarm.wav". Each row then gains `vs_reference` (LU above or below
    that file, by loudest moment and by integrated loudness; null if not measurable), the findings say which files
    are louder, quieter or level (within 0.5 LU), and loudness differences are neither faulted nor given a fix."""
    return batch.survey(target, pattern, reference)


@tool(annotations=WRITES_FILE)
def audio_batch_process(
    target: str | list[str],
    operations: list[dict],
    output_dir: str,
    pattern: str = "*",
    overwrite: bool = False,
    subtype: str | None = None,
) -> dict:
    """Apply one operations chain (same format as audio_process) to every file in a folder or list, writing
    results with the same relative names into output_dir. Refuses to write into the input folder unless
    overwrite=true. Example: normalize a set of sound effects to the same loudness:
    [{"op":"trim_silence"}, {"op":"normalize_lufs","lufs":-18,"limit":true}].
    subtype: sample format for every output, e.g. PCM_16, PCM_24, FLOAT, or PCM_U8 for 8-bit WAV (retro or
    low-memory targets: combine with to_mono and resample). Checked before any file is written."""
    return batch.process_many(target, operations, output_dir, pattern, overwrite, subtype)


@tool(annotations=READ_ONLY)
def audio_compare(path_a: str, path_b: str) -> dict:
    """A/B two files: plain-language summary, metric deltas (loudness, loudest moment, peak, brightness, tempo, pitch),
    per-band level changes, spectral-shape similarity, issues fixed or introduced, and a null test
    (aligns and subtracts) that tells whether B is identical, gain-changed, lightly or heavily changed; for
    "different audio" its offset, polarity and residuals are null. The summary names a band only if it changed
    by 3 dB more or less than the whole file and isn't very faint; band_level_change_db has every band.
    Use after audio_process to verify an edit did what you intended and nothing else."""
    return compare_mod.compare(path_a, path_b)


@tool(annotations=WRITES_FILE)
def audio_process(
    path: str, operations: list[dict], output: str | None = None, overwrite: bool = False, subtype: str | None = None
) -> dict:
    """Apply operations in order and write a NEW file (default: <name>_processed.<ext> next to the input;
    the input is never modified unless output==path and overwrite=true; M4A/video inputs default to WAV output). Each operation is an object, e.g.
    [{"op":"highpass","hz":80}, {"op":"normalize_lufs","lufs":-16}, {"op":"fade_out","seconds":0.5}].
    Ops: gain(db) normalize_peak(db=-1, true_peak=false) normalize_rms(db=-20)
    normalize_lufs(lufs=-16, ceiling_db=-1, limit=false, measure=integrated|momentary_max) trim_silence(threshold_db=-60, pad_ms=10)
    denoise(reduction_db=12, sensitivity=1, noise_start, noise_end) [verify speech afterwards with audio_transcribe]
    limit(ceiling_db=-1, release_ms=60, lookahead_ms=5) compress(threshold_db=-18, ratio=3, attack_ms=10, release_ms=120, knee_db=6, makeup_db=0)
    fade_in/fade_out(seconds, curve=cosine|linear|equal_power) crop(start, end) pad(start, end)
    highpass/lowpass(hz, order=4) eq(hz, db, q=1) low_shelf/high_shelf(hz, db) remove_dc to_mono to_stereo
    shorten_pauses(max_s=0.5, keep=0, threshold_db=auto) [long pauses inside speech] speed(factor | semitones) [tape-style: length and pitch together]
    resample(rate) reverse polarity(channel=None) loop_crossfade(seconds=0.05) mix(path, at=0, gain_db=0) append(path, gap=0).
    subtype: e.g. PCM_16, PCM_24, FLOAT, PCM_U8 (8-bit) for WAV. Loop points stored in a WAV are kept in WAV output and follow the edits.
    Returns before/after levels and any warnings."""
    audio = audio_io.load(path)
    x, sr, log, loops = process_mod.apply_chain(audio, operations)
    target = output or audio_io.default_output(audio.path, "processed")
    written, warnings = audio_io.save(x, sr, target, overwrite=overwrite, subtype=subtype, loops=loops)
    return {
        "output": str(written),
        "operations": log,
        "before": analysis.quick_levels(audio.samples, audio.sr),
        "after": analysis.quick_levels(x, sr),
        "warnings": warnings,
    }


@tool(annotations=WRITES_FILE)
def audio_split(
    path: str,
    output_dir: str,
    segments: list[dict] | None = None,
    names: list[str] | None = None,
    min_gap_s: float = 0.5,
    threshold_db: float | None = None,
    pad_ms: float = 50.0,
    min_clip_s: float = 0.05,
    start: float | None = None,
    end: float | None = None,
    subtype: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Cut one recording into separate files (takes, words, footsteps, sound effects). The source is never modified.
    By default it cuts at quiet gaps of at least min_gap_s, keeping up to pad_ms of the gap around each clip; the
    threshold adapts to the background level (reported as threshold_dbfs; set threshold_db in dBFS to override).
    Use dry_run=true first to see the clips without writing. `names` gives one file name per clip, in order
    (without extension); if the count doesn't match, nothing is written and the error lists the clips found.
    Otherwise clips are <source>_01, _02... Sounds shorter than min_clip_s are left out and listed.
    To cut at exact times instead, pass segments: [{"start":0.52,"end":1.31,"name":"france"}, ...], e.g. from
    audio_transcribe words or audio_events. Then `cuts_into_sound` marks edges that aren't in a quiet spot: move them.
    Times are seconds in the source file. Gaps can't tell a retake or a cough from a wanted take, so check speech
    clips with audio_transcribe. WAV/FLAC/AIFF sources keep their format; others become WAV. subtype as in audio_process."""
    return split_mod.split(
        audio_io.load(path, start, end), output_dir, segments, names, min_gap_s, threshold_db, pad_ms, min_clip_s,
        subtype, overwrite, dry_run,
    )  # fmt: skip


SYNTH_DESCRIPTION = (
    """Generate audio from a declarative spec: tones, sweeps, chords, noise bursts, simple melodies and
layered sound effects (band-limited oscillators, ADSR envelopes, vibrato, tremolo, filters, panning).
Example laser zap: {"layers":[{"wave":"square","freq":1800,"freq_end":200,"duration":0.25,
"envelope":{"attack":0.002,"release":0.1},"lowpass":6000}]}.
Example melody: {"layers":[{"wave":"triangle","sequence":[["C4",0.25],["E4",0.25],["G4",0.5]]}]}.
Full schema:
"""
    + synth.SPEC_HELP
)


@tool(description=SYNTH_DESCRIPTION, annotations=WRITES_FILE)
def audio_synthesize(spec: dict, output: str, overwrite: bool = False) -> dict:
    x, sr = synth.synthesize(spec)
    written, warnings = audio_io.save(x, sr, output, overwrite=overwrite)
    return {"output": str(written), **analysis.quick_levels(x, sr), "warnings": warnings}


@tool(annotations=READ_ONLY)
def audio_check_delivery(path: str, spec: str, start: float | None = None, end: float | None = None) -> dict:
    """Check a file against a delivery spec and get a verdict (pass / pass with warnings / fail), one entry per
    criterion (required, measured, status, note), and `fix`: an ordered audio_process operations list that was
    simulated on this file (`fix.verified`), plus `cannot_fix` for problems no processing can solve (clipping,
    a noise floor too high to remove without damaging speech, wrong length).
    Specs: apple_podcasts, spotify, youtube, ebu_r128, atsc_a85, acx_audiobook, game_sfx
    (spec="list" describes them). Each result cites its sources and the date they were checked.
    After a fix that includes denoise, verify the words with audio_transcribe."""
    if str(spec).strip().lower() == "list":
        return delivery.spec_list()
    delivery.get_spec(spec)  # an unknown spec fails before the file is read
    return delivery.check_delivery(audio_io.load(path, start, end), spec)


@tool(annotations=READ_ONLY)
def audio_check_game_project(
    project_dir: str, categories: dict[str, str] | None = None, max_files: int = 150, max_seconds: float = 90.0
) -> dict:
    """Audit the audio of a Godot 4 project (the folder with project.godot): inventory of every .wav/.ogg/.mp3 with
    a category (ui, sfx, voice, music, ambience, inferred from folder/file names; override with `categories`,
    e.g. {"audio/stingers": "music", "*/click_*": "ui"}), import settings from the .import files (music/ambience
    that doesn't loop, SFX/UI that do, clicky loop seams, never-imported files), loudness consistency per
    category (one-shots by LUFS momentary max, music/ambience by integrated LUFS; outliers, median, spread),
    per-file problems (clipping, leading silence, clicky ends, DC offset, mixed sample rates, stereo SFX) and
    res:// references in .tscn/.tres/.gd/.cs files (broken paths, wrong letter case, unreferenced files).
    Returns `summary`, per-category `categories` stats with `suggested_batch` for audio_batch_process, and
    `issues` sorted problem > warning > info, each with a res:// file and a `fix` (audio_process operations or
    an editor step). res://x means <project_dir>/x. Read-only: never modifies the project.
    Analyzes at most max_files files, each over its first max_seconds (loop seams use the real loop points)."""
    return godot.check_project(project_dir, categories, max_files, max_seconds)


def main():
    mcp.run()
