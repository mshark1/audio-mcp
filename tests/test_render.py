"""The pitch-scaled spectrogram against signals whose notes and timings are known."""

import numpy as np
import pytest

from audio_mcp.render import pitch_spectrogram

SR = 44100


def tone(hz, seconds, sr=SR):
    return np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr).astype(np.float32)


def level(S_db, f_edges, hz):
    """Median level over time of the row that holds `hz`."""
    row = np.searchsorted(f_edges, hz) - 1
    return float(np.median(S_db[row, S_db.shape[1] // 4 : -S_db.shape[1] // 4]))


@pytest.mark.parametrize("sr", [22050, 44100, 48000, 96000])
def test_low_chord_notes_stay_apart(sr):
    # C minor seventh from C3: 131, 156, 196 and 233 Hz. A 2048-sample window blends these at 44.1 kHz and up.
    notes = [130.81, 155.56, 196.0, 233.08]
    S, _, f = pitch_spectrogram(sum(tone(hz, 1.0, sr) for hz in notes), sr)
    levels = [level(S, f, hz) for hz in notes]
    gaps = [level(S, f, np.sqrt(a * b)) for a, b in zip(notes[:-1], notes[1:])]
    assert max(levels) - min(levels) < 2
    assert max(gaps) < min(levels) - 10


@pytest.mark.parametrize("hz", [41.2, 110.0, 440.0, 1000.0, 3520.0, 12000.0])
def test_a_tone_peaks_in_its_own_row_at_its_own_level(hz):
    S, _, f = pitch_spectrogram(0.5 * tone(hz, 1.0), SR)
    column = S[:, S.shape[1] // 2]
    row = int(np.argmax(column))
    assert f[row] * 0.985 <= hz <= f[row + 1] * 1.015
    assert column[row] == pytest.approx(20 * np.log10(0.5), abs=1.0)


def test_high_sounds_keep_sharp_timing():
    # A click at 0.5 s. Above 2.3 kHz it should fill no more than about 15 ms.
    x = np.zeros(SR, np.float32)
    x[SR // 2] = 1
    S, t, f = pitch_spectrogram(x, SR)
    high = S[(f[:-1] > 3000) & (f[1:] < 10000)].mean(axis=0)
    loud = np.flatnonzero(high > high.max() - 20)
    assert t[loud[0]] >= 0.485 and t[loud[-1] + 1] <= 0.515


def test_time_axis_covers_the_clip_and_matches_it():
    x = np.concatenate([np.zeros(SR // 2, np.float32), tone(1000, 0.5)])
    S, t, f = pitch_spectrogram(x, SR)
    assert t[0] == 0 and t[-1] == pytest.approx(1.0)
    row = S[np.searchsorted(f, 1000) - 1]
    on = t[np.flatnonzero(row > -12)[0]]
    assert on == pytest.approx(0.5, abs=0.025)


def test_long_files_skip_nothing():
    # 60 s with one 2 ms burst: it has to show up although each column covers much more time than that.
    x = np.zeros(60 * SR, np.float32)
    x[40 * SR : 40 * SR + 88] = tone(5000, 88 / SR)
    S, t, f = pitch_spectrogram(x, SR)
    assert S.shape[1] <= 1600
    row = S[np.searchsorted(f, 5000) - 1]
    assert t[int(np.argmax(row))] == pytest.approx(40, abs=0.1)
    assert row.max() > np.median(row) + 40


@pytest.mark.parametrize("n,sr", [(256, 44100), (300, 8000), (5000, 8000), (256, 96000)])
def test_tiny_clips_still_draw(n, sr):
    S, t, f = pitch_spectrogram(tone(1000, n / sr, sr)[:n], sr)
    assert S.shape == (len(f) - 1, len(t) - 1) and np.isfinite(S).all()
