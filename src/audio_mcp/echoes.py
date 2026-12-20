"""Spot events that are probably echoes (delay repeats) of earlier ones.

An echo follows every sound in the same way: same delay, same drop in level, same pitch and colour. So one delay has
to explain the repeats across the whole file, and a sound that should have an echo but doesn't counts against it.
A deliberate quieter repeat after every hit looks identical, hence "possible"."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_DELAY_S, MAX_DELAY_S = 0.05, 2.0
TIMING_S = 0.021  # event times are on a 10 ms grid, so a delay can be off by one step at each end
MIN_DROP_DB, MAX_DROP_DB = 2.0, 40.0
DROP_SPREAD_DB = 2.0  # how much each echo's level drop may vary between sounds
MAX_CANDIDATES = 30


@dataclass
class Sound:
    start: float
    peak_db: float
    midi: float | None
    colour: np.ndarray  # unit vector from `colour`


def colour(spec: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Third-octave amplitude profile as a unit vector; the dot product of two is their similarity (0 to 1)."""
    edges = 50.0 * 2.0 ** (np.arange(28) / 3)
    which = np.digitize(freqs, edges)
    bands = np.sqrt(np.bincount(which, weights=spec, minlength=len(edges) + 1))
    return bands / max(float(np.linalg.norm(bands)), 1e-30)


def _same_sound(a: Sound, b: Sound) -> bool:
    if a.midi is not None and b.midi is not None and abs(a.midi - b.midi) > 0.5:
        return False
    return float(a.colour @ b.colour) > 0.85


def _trains(sounds: list[Sound], follows: list[list[int]], delay: float) -> dict[int, list[int]]:
    """For each sound that isn't itself an echo: the fading repeats at 1, 2, 3... times the delay."""
    taken: set[int] = set()
    trains = {}
    for i, first in enumerate(sounds):
        if i in taken:
            continue
        train, level = [], first.peak_db
        while True:
            due = first.start + (len(train) + 1) * delay
            hit = [j for j in follows[i] if j not in taken and abs(sounds[j].start - due) <= TIMING_S]
            hit = [j for j in hit if j not in train and sounds[j].peak_db <= level - MIN_DROP_DB]
            if not hit:
                break
            train.append(min(hit, key=lambda j: abs(sounds[j].start - due)))
            level = sounds[train[-1]].peak_db
        taken.update(train)
        trains[i] = train
    return trains


def _explains(sounds: list[Sound], trains: dict[int, list[int]], delay: float, audible_db: float, end: float) -> bool:
    echoed = [i for i, train in trains.items() if train]
    if sum(len(trains[i]) for i in echoed) < 2:
        return False
    # Level drop of the 1st, 2nd, 3rd... repeat: the same for every sound if it's an echo.
    drops = {i: [sounds[i].peak_db - sounds[j].peak_db for j in trains[i]] for i in echoed}
    typical = [
        float(np.median([d[k] for d in drops.values() if len(d) > k])) for k in range(max(map(len, drops.values())))
    ]
    drop = typical[0]
    against = sum(any(abs(x - t) > DROP_SPREAD_DB for x, t in zip(d, typical)) for d in drops.values())
    unknown = 0
    for i, train in trains.items():
        if train:
            continue
        due, level = sounds[i].start + delay, sounds[i].peak_db - drop
        if due > end or level < audible_db + 3.0:
            continue  # its echo couldn't be seen anyway
        # Another sound at that moment may hide the echo. That proves nothing either way.
        hidden = any(abs(s.start - due) < 0.06 and s.peak_db >= level - 3.0 for s in sounds)
        unknown += hidden
        against += not hidden
    return against <= 0.34 * len(echoed) and unknown <= 0.2 * len(echoed)


def find_echoes(sounds: list[Sound], audible_db: float, end: float) -> tuple[dict[int, int], float | None]:
    """({echo index: index of the sound it repeats}, delay in seconds), or ({}, None)."""
    follows: list[list[int]] = [[] for _ in sounds]
    delays = []
    for i, a in enumerate(sounds):
        for j in range(i + 1, len(sounds)):
            b = sounds[j]
            if b.start - a.start > 4 * MAX_DELAY_S:
                break
            if MIN_DROP_DB <= a.peak_db - b.peak_db <= MAX_DROP_DB and _same_sound(a, b):
                follows[i].append(j)
                if MIN_DELAY_S <= b.start - a.start <= MAX_DELAY_S:
                    delays.append(b.start - a.start)
    if len(delays) < 2:
        return {}, None
    delays = np.array(delays)
    support = {d: int(np.sum(np.abs(delays - d) <= TIMING_S / 2)) for d in np.unique(np.round(delays, 2))}
    best, best_delay = {}, None
    for d in sorted(sorted(support, key=lambda d: -support[d])[:MAX_CANDIDATES]):
        delay = float(np.median(delays[np.abs(delays - d) <= TIMING_S / 2])) if support[d] else float(d)
        trains = _trains(sounds, follows, delay)
        labels = {j: i for i, train in trains.items() for j in train}
        if len(labels) > len(best) and _explains(sounds, trains, delay, audible_db, end):
            best, best_delay = labels, delay
    return best, best_delay
