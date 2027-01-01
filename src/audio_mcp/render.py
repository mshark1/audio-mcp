"""Waveform and spectrogram images, laid out for a vision model to read."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from . import pitch as pitch_mod  # noqa: E402
from .audio_io import Audio, AudioError  # noqa: E402
from .dsp import NOTE_NAMES, amp_db, pow_db, stft_chunks  # noqa: E402

KINDS = ("both", "waveform", "spectrogram")
LOW_HZ = 20.0
ROWS_PER_OCTAVE = 24
# Window lengths in seconds for the pitch-scaled spectrogram. Each row uses the shortest one that can still tell its
# pitch from the next semitone, up to the longest: low notes get long windows, high sounds get sharp timing.
WINDOWS = (0.02, 0.04, 0.08, 0.16)
SEMITONE_CYCLES = 34  # a Hann window this many cycles long separates two tones a semitone apart


def _hz_label(v, _pos=None):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _waveform(ax, audio: Audio):
    sr, t0 = audio.sr, audio.offset
    chans = audio.samples if audio.channels <= 2 else audio.mono[:, None]
    labels = ["L", "R"] if chans.shape[1] == 2 else ["mono"]
    colors = ["#1f77b4", "#ff7f0e"]
    n = len(chans)
    for c in range(chans.shape[1]):
        y = chans[:, c]
        if n <= 4000:
            ax.plot(t0 + np.arange(n) / sr, y, lw=0.8, color=colors[c], label=labels[c])
        else:
            edges = np.linspace(0, n, 2401).astype(int)[:-1]
            ax.fill_between(
                t0 + edges / sr,
                np.minimum.reduceat(y, edges),
                np.maximum.reduceat(y, edges),
                step="post",
                lw=0,
                alpha=0.6,
                color=colors[c],
                label=labels[c],
            )
    for lim in (-1, 1):
        ax.axhline(lim, color="red", lw=0.6, ls="--")
    ax.set_ylim(-1.08, 1.08)
    ax.set_ylabel("amplitude")
    ax.grid(alpha=0.3)
    if chans.shape[1] == 2:
        ax.legend(loc="upper right", fontsize=8)


def _column_power(x, sr: int, nperseg: int, max_columns: int = 1600):
    """Power spectrogram with at most `max_columns` time columns. Each column averages every STFT frame in its
    time span, so on long files nothing between columns is skipped. Streams, so memory stays small."""
    hop = nperseg // 8 if len(x) < 200 * nperseg else nperseg // 2
    n_frames = 1 + max(0, len(x) - nperseg) // hop
    cols = min(max_columns, n_frames)
    col_of_frame = (np.arange(n_frames) * cols) // n_frames
    S = np.zeros((nperseg // 2 + 1, cols))
    counts = np.bincount(col_of_frame, minlength=cols)
    for i0, mag in stft_chunks(x, nperseg, hop):
        idx = col_of_frame[i0 : i0 + len(mag)]
        np.add.at(S.T, idx, mag.astype(np.float64) ** 2)
    S /= np.maximum(counts, 1)[None, :]
    edges = np.searchsorted(col_of_frame, np.arange(cols))
    t = (edges * hop + (counts * hop) / 2 + nperseg / 2) / sr
    return S, t, np.fft.rfftfreq(nperseg, 1 / sr)


def pitch_spectrogram(x, sr: int, top: float | None = None, max_columns: int = 1600):
    """Spectrogram with rows evenly spaced in pitch. Returns (dB [rows, columns], time edges, frequency edges).

    One window length can't suit every pitch: 2048 samples at 44.1 kHz blends neighbouring notes of a low chord, and
    a window long enough for those smears clicks. A full-scale sine reads 0 dB in every row. Each column averages
    every frame in its span, so long files have no gaps. Streams, so memory stays small."""
    top = min(top or sr / 2, sr / 2)
    low = min(LOW_HZ, top / 2)
    n_rows = max(1, int(np.ceil(np.log2(top / low) * ROWS_PER_OCTAVE)))
    f_edges = low * 2.0 ** (np.arange(n_rows + 1) / ROWS_PER_OCTAVE)
    centers = np.sqrt(f_edges[:-1] * f_edges[1:])
    window_of_row = np.minimum(np.searchsorted(WINDOWS, SEMITONE_CYCLES / centers), len(WINDOWS) - 1)

    duration = len(x) / sr
    cols = int(np.clip(np.ceil(duration / 0.005), 1, max_columns))
    column_s = duration / cols
    S = np.zeros((n_rows, cols))
    for w in np.unique(window_of_row):
        rows = np.flatnonzero(window_of_row == w)
        size = max(16, int(WINDOWS[w] * sr) // 2 * 2)
        n_fft = 2 << int(np.ceil(np.log2(size)))  # zero-padded, so bins are finer than rows at low pitches
        hop = max(1, int(min(size / 2, column_s * sr)))
        first = np.minimum(np.round(f_edges[rows] * n_fft / sr).astype(int), n_fft // 2)
        last = np.clip(np.round(f_edges[rows + 1] * n_fft / sr).astype(int), first + 1, n_fft // 2 + 1)
        padded = np.pad(np.asarray(x, dtype=np.float32), size // 2)  # frames are centred on their own time
        gain = 2.0 / np.hanning(size).sum()
        counts = np.zeros(cols)
        for i0, mag in stft_chunks(padded, size, hop, chunk=256, n_fft=n_fft):
            col = np.minimum(((i0 + np.arange(len(mag))) * hop / sr / column_s).astype(int), cols - 1)
            counts += np.bincount(col, minlength=cols)
            for row, a, b in zip(rows, first, last):
                peak = mag[:, a:b].max(axis=1).astype(np.float64) * gain
                S[row] += np.bincount(col, weights=peak * peak, minlength=cols)
        S[rows] /= np.maximum(counts, 1)
    return pow_db(S), np.linspace(0, duration, cols + 1), f_edges


def _note_ticks(low: float, top: float):
    """(frequency, label) for every C, E and A in range, such as "A4 440"."""
    ticks = []
    for midi in range(12, 140):
        hz = 440.0 * 2.0 ** ((midi - 69) / 12)
        if NOTE_NAMES[midi % 12] in ("C", "E", "A") and low <= hz <= top:
            ticks.append((hz, f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1} {hz:.0f}"))
    return ticks


def _spectrogram(ax, audio: Audio, freq_scale: str, max_freq, pitch_overlay: bool):
    sr, x = audio.sr, audio.mono
    top = min(float(max_freq) if max_freq else sr / 2, sr / 2)
    if freq_scale == "log":
        S_db, t, f = pitch_spectrogram(x, sr, top)
        vmax = float(S_db.max())
        mesh = ax.pcolormesh(
            t + audio.offset, f, S_db, shading="flat", cmap="magma", vmin=vmax - 90, vmax=vmax, rasterized=True
        )
        ax.set_yscale("log")
        ax.set_ylim(f[0], top)
        ticks = _note_ticks(f[0], top)
        ax.yaxis.set_major_locator(FixedLocator([hz for hz, _ in ticks]))
        ax.yaxis.set_major_formatter(FixedFormatter([label for _, label in ticks]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylabel("note and frequency (Hz)")
    else:
        nperseg = 2048 if sr <= 48000 else 4096
        while nperseg > 64 and nperseg > len(x):
            nperseg //= 2
        S, t, f = _column_power(x, sr, nperseg)
        S_db = pow_db(S)
        vmax = float(S_db.max())
        f, S_db = f[1:], S_db[1:]
        mesh = ax.pcolormesh(
            t + audio.offset, f, S_db, shading="auto", cmap="magma", vmin=vmax - 90, vmax=vmax, rasterized=True
        )
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(FuncFormatter(_hz_label))
        ax.set_ylabel("frequency (Hz)")
    if pitch_overlay:
        times, f0, _ = pitch_mod.track(x, sr)
        ax.plot(times + audio.offset, f0, color="cyan", lw=1.2, label="pitch (f0)")
        ax.legend(loc="upper right", fontsize=8)
    return mesh


def render(
    audio: Audio, kind: str = "both", freq_scale: str = "log", max_freq=None, pitch_overlay: bool = False
) -> bytes:
    if kind not in KINDS:
        raise AudioError(f"kind must be one of {KINDS}.")
    if kind != "waveform" and audio.frames < 256:
        raise AudioError(f"Only {audio.frames} samples: too short for a spectrogram. Use kind='waveform'.")
    if freq_scale not in ("log", "linear"):
        raise AudioError("freq_scale must be 'log' or 'linear'.")
    if kind == "both":
        # The pitch scale spans ten octaves, so it needs more height than a linear one to keep semitones apart.
        size, ratios = ((12, 10), [1, 4.5]) if freq_scale == "log" else ((12, 7), [1, 2.3])
        fig, (ax_w, ax_s) = plt.subplots(
            2, 1, figsize=size, sharex=True, gridspec_kw={"height_ratios": ratios, "hspace": 0.08, "top": 0.94}
        )
    elif kind == "waveform":
        fig, ax_w = plt.subplots(figsize=(12, 3.5))
        ax_s = None
    else:
        fig, ax_s = plt.subplots(figsize=(12, 8 if freq_scale == "log" else 5))
        ax_w = None
    try:
        if ax_w is not None:
            _waveform(ax_w, audio)
        if ax_s is not None:
            mesh = _spectrogram(ax_s, audio, freq_scale, max_freq, pitch_overlay)
            fig.colorbar(
                mesh, ax=[a for a in (ax_w, ax_s) if a is not None], pad=0.01, fraction=0.03, label="dB (relative)"
            )
        bottom = ax_s if ax_s is not None else ax_w
        bottom.set_xlabel("time (s)")
        bottom.set_xlim(audio.offset, audio.offset + audio.duration)
        name = audio.path.name if audio.path else "audio"
        peak = float(amp_db(np.max(np.abs(audio.samples))))
        fig.suptitle(
            f"{name}  |  {audio.offset:.2f}-{audio.offset + audio.duration:.2f}s  |  {audio.sr} Hz, {audio.channels} ch  |  peak {peak:+.1f} dBFS",
            fontsize=11,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        return buf.getvalue()
    finally:
        plt.close(fig)
