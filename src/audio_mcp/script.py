"""Compare short voice lines without prompting the recognizer with the expected words."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from . import audio_io, transcribe
from .audio_io import AudioError

_SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["zero", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _english(n: int) -> list[str]:
    if n < 20:
        return [_SMALL[n]]
    for unit, name in ((1000, "thousand"), (100, "hundred")):
        if n >= unit:
            return _english(n // unit) + [name] + (_english(n % unit) if n % unit else [])
    return [_TENS[n // 10]] + ([_SMALL[n % 10]] if n % 10 else [])


def _words(text: str, english: bool) -> list[str]:
    words = []
    for word in re.findall(r"[^\W_]+", text.casefold().replace("’", "").replace("'", "")):
        if english and re.fullmatch(r"0|[1-9][0-9]{0,5}", word):
            words.extend(_english(int(word)))
        else:
            words.append(word)
    return words


def _compare(expected: list[str], heard: list[str]) -> dict:
    changes = {"missing": [], "extra": [], "repeated": []}
    # A repeated phrase can align with either copy. Check both neighbours of an insertion.
    for tag, i, j, a, b in SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        changes["missing"].extend(expected[i:j])
        inserted = heard[a:b]
        width = b - a
        repeated = tag == "insert" and (
            (a >= width and heard[a - width : a] == inserted) or heard[b : b + width] == inserted
        )
        changes["repeated" if repeated else "extra"].extend(inserted)
    return {
        "verdict": "review differences" if any(changes.values()) else "check by ear",
        **{k: v[:10] for k, v in changes.items()},
        "truncated": any(len(v) > 10 for v in changes.values()),
    }


def check_script(clips: dict[str, str], model: str, language: str | None) -> dict:
    if not clips or len(clips) > 50:
        raise AudioError("Provide 1 to 50 clip paths mapped to expected lines.")
    for path, text in clips.items():
        if not path.strip() or len(text) > 1000 or not _words(text, False):
            raise AudioError("Give each clip a path and a line of 1 to 1000 characters containing words.")
    rows = []
    for path, text in clips.items():
        try:
            result = transcribe.transcribe(audio_io.load(path), model, language, word_timestamps=False)
        except AudioError as exc:
            raise AudioError(f"{path}: {exc}") from exc
        english = (language or result["language"]) == "en"
        rows.append({"path": path, **_compare(_words(text, english), _words(result["text"], english))})
    return {
        "files": rows,
        "note": "Check by ear even when words match. Whisper can miss lines or hide mispronunciations.",
    }
