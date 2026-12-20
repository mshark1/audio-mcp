"""Event segmentation: split audio into distinct sounds and describe each one."""

from __future__ import annotations

import numpy as np

from . import echoes
from . import pitch as pitch_mod
from .analysis import _brightness_word, onset_envelope, pick_onsets
from .audio_io import Audio
from .dsp import amp_db, describe_hz, frame_rms, hz_to_midi, octave_flatness, parabolic, pow_db, r, runs, stft_chunks

HOP_S = 0.01
MIN_SPLIT_S = 0.03
RISE_DB = 3.0  # a real attack lifts the level at least this much above what came just before
SHAPE_DB = 6.0  # level changes smaller than this within an event count as "held"
GLIDE_SPAN_S = 0.08  # how far either side of an onset to follow the pitch


def _level_rise(lv: np.ndarray, i: int) -> float:
    """How far the level climbs at frame i, in dB. Infinite at the start of the audio."""
    before = lv[max(0, i - 3) : i]
    return float(lv[i : i + 4].max() - before.min()) if len(before) else float("inf")


def _peak_track(x: np.ndarray, sr: int, centre: float) -> tuple[np.ndarray, np.ndarray]:
    """Strongest frequency in 20 ms windows around `centre` (seconds). Reaches above the pitch tracker's range."""
    n = int(0.02 * sr)
    times = centre + np.arange(-GLIDE_SPAN_S, GLIDE_SPAN_S + 1e-9, HOP_S)
    first = np.round(times * sr).astype(int) - n // 2
    ok = (first >= 0) & (first + n <= len(x))
    times, first = times[ok], first[ok]
    if not len(first):
        return times, np.zeros(0)
    frames = x[first[:, None] + np.arange(n)] * np.hanning(n)
    n_fft = 4 << int(np.ceil(np.log2(n)))
    mag = np.abs(np.fft.rfft(frames, n_fft))
    hz = np.array([parabolic(m, int(np.argmax(m)))[0] for m in mag]) * sr / n_fft
    level = amp_db(mag.max(axis=1))
    hz[(hz < 20) | (level < level.max() - 30)] = np.nan
    return times, hz


def _moves_smoothly(times: np.ndarray, hz: np.ndarray, centre: float) -> bool:
    """True if the frequency slides through `centre` without a step. A glide follows a smooth curve closely; a jump
    between two notes leaves a large misfit for its size. Steady and erratic tracks are both False."""
    sel = (np.abs(times - centre) <= GLIDE_SPAN_S) & np.isfinite(hz)
    if sel.sum() < 6:
        return False
    t, semis = (times[sel] - centre) / GLIDE_SPAN_S, 12 * np.log2(hz[sel])
    travel = float(np.ptp(semis))
    if travel < 0.1:
        return False
    misfit = semis - np.polyval(np.polyfit(t, semis, 3), t)
    return float(np.sqrt(np.mean(misfit**2))) < 0.05 * travel


def _slides_between_notes(times: np.ndarray, hz: np.ndarray, centre: float) -> bool:
    """True for a portamento: a steady note either side of `centre`, at different pitches."""
    sides = []
    for lo, hi in ((-0.16, -0.09), (0.09, 0.16)):
        side = hz[(times >= centre + lo) & (times <= centre + hi)]
        side = 12 * np.log2(side[np.isfinite(side)])
        if len(side) < 4 or np.ptp(side) > 0.2:
            return False
        sides.append(float(np.median(side)))
    return abs(sides[1] - sides[0]) >= 0.8


def _inside_glide(x: np.ndarray, sr: int, lv: np.ndarray, f0_times: np.ndarray, f0: np.ndarray, frame: int) -> bool:
    """Whether an onset is only a smooth glide crossing frequency bands, not a new sound. The onset detector reacts to
    energy appearing in a band, which a sweep does all the time. This needs positive evidence (no level rise and a
    pitch that slides), so chords, noise and timbre changes keep their onsets."""
    if _level_rise(lv, frame) >= RISE_DB:
        return False
    centre = frame * HOP_S
    near = slice(*np.searchsorted(f0_times, [centre - 0.16, centre + 0.16]))
    if _slides_between_notes(f0_times[near], f0[near], centre):
        return False
    return _moves_smoothly(f0_times[near], f0[near], centre) or _moves_smoothly(*_peak_track(x, sr, centre), centre)


def _level_shape(seg: np.ndarray, sr: int, cut: bool) -> tuple[float | None, str | None]:
    """(level near the end relative to the peak in dB, "held" / "fades" / "swells"), or (None, None) when the sound is
    too short to have a shape. `cut` means the next event follows directly, so the end may contain its attack."""
    hop = max(1, int(0.005 * sr))
    env = amp_db(frame_rms(seg, 2 * hop, hop))
    if cut:
        env = env[:-2]
    # The last moments hold the fade-out that stops a click, then background. Stop where the level starts to plunge
    # (over 400 dB/s), looking back at most 50 ms so that a real decay is still measured.
    tail = max(0, len(env) - 1 - min(10, len(env) // 3))
    plunges = np.flatnonzero(np.diff(env[tail:]) < -2.0)
    if len(plunges):
        env = env[: tail + int(plunges[0])]  # the frame before already overlaps the fade
    if len(env) < 6:
        return None, None
    peak = float(env.max())
    decay = float(env[-1]) - peak
    if decay <= -SHAPE_DB:
        return decay, "fades"
    late = int(np.argmax(env >= peak - 3.0)) > len(env) / 2
    return decay, "swells" if late and env[4] <= peak - SHAPE_DB else "held"


def _short_term_flatness(seg: np.ndarray, sr: int) -> float:
    """Energy-weighted spectral flatness of 40 ms frames."""
    n_fft = 1 << int(np.ceil(np.log2(0.04 * sr)))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    total = weight = 0.0
    for _, mag in stft_chunks(seg, n_fft, n_fft // 2):
        p = mag.astype(np.float64) ** 2
        energy = p.sum(axis=1)
        total += float(energy @ octave_flatness(p, freqs))
        weight += float(energy.sum())
    return total / max(weight, 1e-30)


def _character_word(flatness: float) -> str:
    return "noisy" if flatness > 0.35 else "mixed" if flatness > 0.08 else "tonal"


def _describe(
    x: np.ndarray,
    sr: int,
    f0_times,
    f0,
    a: int,
    b: int,
    offset: float,
    lv: np.ndarray,
    hop: int,
    sweeps: bool = False,
    cut: bool = False,
) -> tuple[dict, echoes.Sound]:
    seg = x[a:b]
    n_fft = 1 << int(np.ceil(np.log2(max(len(seg), 64))))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    mag = np.sqrt(spec)
    centroid = float(np.sum(freqs * mag) / max(np.sum(mag), 1e-12))
    flatness = float(octave_flatness(spec, freqs))
    fl, fr = a // hop, max(a // hop + 1, b // hop)
    if cut and fr - fl > 1:
        fr -= 1  # the last frame overlaps the next event's attack
    env = lv[fl:fr]
    attack_i = int(np.argmax(env >= env.max() - 3.0))  # time to come within 3 dB of the peak
    decay, shape = _level_shape(seg, sr, cut)
    start, end = a / sr + offset, b / sr + offset
    ev = {
        "start_s": r(start, 3),
        "end_s": r(end, 3),
        "dur_s": r(end - start, 3),
        "peak_dbfs": r(amp_db(np.max(np.abs(seg))), 1),
        "rms_dbfs": r(pow_db(np.mean(seg.astype(np.float64) ** 2)), 1),
        "attack_ms": int(round(attack_i * HOP_S * 1000)),
        "decay_db": r(decay, 1),
        "level_shape": shape,
        "character": _character_word(flatness),
        "brightness": _brightness_word(centroid),
        "centroid_hz": r(centroid, 0),
    }
    sel = (f0_times >= start) & (f0_times < end)
    voiced = f0[sel][np.isfinite(f0[sel])]
    if sel.any() and len(voiced) >= max(3, 0.3 * sel.sum()):
        ev["pitch"] = describe_hz(float(np.median(voiced)))
        k = max(1, min(5, len(voiced) // 8))  # edges of the voiced region, a few frames each
        f_start, f_end = float(np.median(voiced[:k])), float(np.median(voiced[-k:]))
        glide = 12 * np.log2(f_end / f_start)
        if abs(glide) >= 1:
            ev["glide_semitones"] = r(glide, 1)
            ev["pitch_start"], ev["pitch_end"] = describe_hz(f_start), describe_hz(f_end)
    if sweeps or "glide_semitones" in ev:
        # Over its whole length a sweep fills the spectrum like noise does; judge it moment by moment.
        ev["character"] = _character_word(min(flatness, _short_term_flatness(seg, sr)))
    # For echo matching, look only at how the sound begins: its last frames can contain the next sound's attack.
    head = seg[: max(1, min(int(0.1 * sr), len(seg) - 2 * hop))]
    n_head = 1 << int(np.ceil(np.log2(0.1 * sr)))
    head_power = np.abs(np.fft.rfft(head * np.hanning(len(head)), n_head)) ** 2
    sound = echoes.Sound(
        start=start,
        peak_db=float(amp_db(np.max(np.abs(head)))),
        midi=float(hz_to_midi(np.median(voiced))) if "pitch" in ev else None,
        colour=echoes.colour(head_power, np.fft.rfftfreq(n_head, 1 / sr)),
    )
    return ev, sound


def _pattern(events: list[dict]) -> dict:
    """Timing regularity and pitch sequence of three or more events."""
    out = {}
    if len(events) >= 3:
        ioi = np.diff([e["start_s"] for e in events])
        cv = float(np.std(ioi) / np.mean(ioi)) if np.mean(ioi) > 0 else 0.0
        out["spacing"] = {
            "mean_s": r(np.mean(ioi), 3),
            "pattern": "very regular" if cv < 0.05 else "regular" if cv < 0.2 else "irregular",
        }
        notes = [e["pitch"]["note"] for e in events if "pitch" in e]
        if len(notes) >= 3:
            out["pitched_sequence"] = " ".join(notes[:64])
    return out


def _line(ev: dict, attacks: bool = True) -> str:
    parts = [f"{ev['start_s']:.2f}-{ev['end_s']:.2f}s", f"{ev['rms_dbfs']:.0f}dB", ev["character"], ev["brightness"]]
    shape = ev["level_shape"]
    if shape == "fades":
        shape = f"fades {-ev['decay_db']:.0f}dB"
    if "glide_semitones" in ev:
        change = f"{ev['glide_semitones']:+g}st" + (f", {shape}" if shape else "")
        parts.append(f"glide {ev['pitch_start']['note']}->{ev['pitch_end']['note']} ({change})")
    elif "pitch" in ev:
        parts.append(ev["pitch"]["note"])
    if ev["attack_ms"] <= 10:
        if attacks:  # a piece cut from a steady sound is at its peak from the start, which isn't an attack
            parts.append("sharp attack")
    elif ev["attack_ms"] >= 100:
        parts.append(f"slow attack {ev['attack_ms']}ms")
    if shape and "glide_semitones" not in ev:
        parts.append(shape)
    return " | ".join(parts)


def detect_events(
    audio: Audio,
    threshold_db: float | None = None,
    split_on_onsets: bool = True,
    min_gap_s: float = 0.05,
    min_dur_s: float = 0.01,  # clicks and ticks are real events; one 10 ms frame is enough
    max_events: int = 200,
) -> dict:
    """Find sound events with hysteresis on the level envelope, optionally split at onsets."""
    x, sr = audio.mono, audio.sr
    hop = max(1, int(HOP_S * sr))
    # Pad so the final partial frame is measured too; otherwise a sound in the last few ms is invisible.
    lv = amp_db(frame_rms(np.pad(x, (0, 2 * hop)), 2 * hop, hop))
    floor = float(np.percentile(lv, 10))
    top = float(np.percentile(lv, 99.5))
    if threshold_db is not None:
        on = threshold_db
    else:
        # 12 dB above the background, but never more than 6 dB below the loudest part: continuous material with
        # no quiet gaps (music, a held drone) becomes one region that onsets then split into notes.
        on = min(max(floor + 12.0, top - 40.0), top - 6.0)
    off = on - 6.0
    if top < on or top <= -90.0:
        return {
            "event_count": 0,
            "threshold_dbfs": r(on, 1),
            "comment": "Silent." if top <= -90.0 else "Nothing rises above the detection threshold.",
            "as_text": [],
            "events": [],
        }

    regions = [(a, b) for a, b in runs(lv > off) if lv[a:b].max() > on]
    merged: list[list[int]] = []
    gap = int(round(min_gap_s / HOP_S))
    for a, b in regions:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    f0_times, f0, _ = pitch_mod.track(x, sr)
    glides: set[int] = set()  # onsets explained by a glide
    region_starts = {a for a, _ in merged}
    if split_on_onsets:
        env, times, fps = onset_envelope(x, sr)
        onset_frames = np.round(times[pick_onsets(env, fps)] / HOP_S).astype(int)
        # Splitting inside a sound needs longer pieces than a standalone event: a 4 ms click is an event, but a
        # glide or decay shouldn't be chopped into 10 ms fragments.
        min_len = max(1, int(round(max(min_dur_s, MIN_SPLIT_S) / HOP_S)))
        split = []
        for a, b in merged:
            inner = [int(o) for o in onset_frames if a + min_len <= o <= b - min_len]
            # Level still climbing steadily from the start: the same attack, not a second one.
            inner = [o for o in inner if o - a > 6 or np.diff(lv[a : o + 1]).min() < 0.5]
            inside = {o for o in inner if _inside_glide(x, sr, lv, f0_times, f0, o)}
            glides |= inside
            cuts = [a] + [o for o in inner if o not in inside] + [b]
            cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] >= min_len or c == b]
            split.extend(zip(cuts[:-1], cuts[1:]))
        merged = [list(s) for s in split if s[1] > s[0]]

    merged = [(a, b) for a, b in merged if (b - a) * HOP_S >= min_dur_s]
    f0_times = f0_times + audio.offset
    events, lines, sounds = [], [], []
    for i, (a, b) in enumerate(merged[:max_events]):
        end = min(len(x), b * hop + hop)  # frames are 2 hops long, so extend the last one
        if i + 1 < len(merged):
            end = min(end, merged[i + 1][0] * hop)
        sweeps = any(a <= g < b for g in glides)
        cut = i + 1 < len(merged) and merged[i + 1][0] <= b
        ev, sound = _describe(x, sr, f0_times, f0, a * hop, end, audio.offset, lv, hop, sweeps, cut)
        events.append(ev)
        sounds.append(sound)
        lines.append(_line(events[-1], attacks=a in region_starts or _level_rise(lv, a) >= RISE_DB))

    out = {
        "event_count": len(merged),
        "threshold_dbfs": r(on, 1),
        "background_level_dbfs": r(floor, 1),
        "sounding_fraction": r(sum(e["dur_s"] for e in events) / audio.duration, 2),
    }
    out.update(_pattern(events))
    echo_of, delay = echoes.find_echoes(sounds, audible_db=on, end=audio.offset + audio.duration)
    if echo_of:
        for i, source in echo_of.items():
            events[i]["echo_of"] = source
            lines[i] += f" | possible echo of {events[source]['start_s']:.2f}s"
        first_hand = [e for i, e in enumerate(events) if i not in echo_of]
        out["without_echoes"] = {"event_count": len(first_hand), "echo_delay_s": r(delay, 2), **_pattern(first_hand)}
    out["as_text"] = lines[:60]
    out["events"] = events
    if len(merged) > max_events:
        out["truncated"] = (
            f"described the first {max_events} of {len(merged)} events; pass start/end for later sections"
            + (" (without_echoes covers only these)" if echo_of else "")
        )
    return out
