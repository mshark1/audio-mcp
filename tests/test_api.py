"""The public API: tool names, parameters, and the keys of their output, compared with a saved snapshot.

Agents and scripts rely on these names, so they must not change by accident. If this test fails because of a change
you meant to make, update the snapshot, commit it with your change, and describe the change in CHANGELOG.md:

    python tests/test_api.py --update
"""

import asyncio
import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_mcp import process, server

SNAPSHOT = Path(__file__).with_name("api_snapshot.json")
SR = 44100
# Needs a downloaded speech model, so only its parameters are checked. audio_view returns an image, which has no keys.
NO_OUTPUT_KEYS = {"audio_transcribe", "audio_check_script", "audio_view"}


def parameters(fn, skip=0):
    """One string per parameter, e.g. 'start: float | None = None'. From the source, not the MCP schema, whose
    details vary with the installed SDK version."""
    out = []
    for p in list(inspect.signature(fn).parameters.values())[skip:]:
        kind = "" if p.annotation is p.empty else f": {p.annotation}"
        out.append(f"{p.name}{kind}" + ("" if p.default is p.empty else f" = {p.default!r}"))
    return out


def key_paths(value, prefix=""):
    """{"a": {"b": 1}, "c": [{"d": 2}]} -> {"a", "a.b", "c", "c[].d"}

    Leaves out keys that are data (sample rates) and the contents of suggested operations, which are advice that may
    improve; their parameters are covered by `operations` in the snapshot."""
    if prefix.endswith("operations[]."):
        return set()
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if not str(k).isdigit()}
        return set().union(*({f"{prefix}{k}"} | key_paths(v, f"{prefix}{k}.") for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return set().union(*(key_paths(v, f"{prefix.removesuffix('.')}[].") for v in value))
    return set()


def example_outputs(folder: Path) -> dict[str, list[dict]]:
    """Calls that bring out the optional parts of each tool's output. All inputs are synthesized."""
    t = np.arange(SR) / SR
    gap = np.zeros(SR)

    def save(name, x):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.asarray(x, dtype=np.float32), SR, subtype="PCM_16")
        return str(path)

    def tone(hz, amp):
        return amp * np.sin(2 * np.pi * hz * t) * np.minimum(1, np.minimum(t, 1 - t) / 0.02)

    hit = tone(660, 0.6) * np.exp(-12 * t)
    takes = save("takes.wav", np.concatenate([tone(440, 0.5), gap, tone(550, 0.5), gap, tone(660, 0.5)]))
    stereo = save("stereo.wav", np.stack([tone(440, 0.5), tone(440, 0.3)], axis=1))
    clipped = save("clipped.wav", np.clip(tone(220, 3.0), -1, 1))
    echo = save("echo.wav", np.concatenate([hit, hit * 0.4, hit * 0.16, gap]))
    clicks = np.zeros(8 * SR)
    clicks[:: SR // 2] = 0.9
    rhythm = save("clicks.wav", clicks)
    silent = save("silent.wav", gap)
    save("set/loud.wav", tone(440, 0.8))
    save("set/quiet.wav", tone(440, 0.05))
    game = folder / "game"
    save("game/audio/sfx/zap.wav", tone(880, 0.5))
    save("game/audio/music/theme.wav", tone(330, 0.2))
    (game / "project.godot").write_text("config_version=5\n")

    gain = [{"op": "gain", "db": -3}]
    spec = {"layers": [{"wave": "sine", "freq": 440, "duration": 0.5}]}
    return {
        "audio_info": [server.audio_info(takes), server.audio_info(str(folder / "set"))],
        "audio_analyze": [server.audio_analyze(p) for p in (takes, stereo, clipped, rhythm, silent)],
        "audio_timeline": [server.audio_timeline(takes)],
        "audio_melody": [server.audio_melody(takes)],
        "audio_events": [server.audio_events(takes), server.audio_events(echo)],
        "audio_batch_survey": [
            server.audio_batch_survey(str(folder / "set")),
            server.audio_batch_survey(str(folder / "set"), reference="loud.wav"),
        ],
        "audio_batch_process": [server.audio_batch_process(str(folder / "set"), gain, str(folder / "out"))],
        "audio_compare": [server.audio_compare(takes, clipped), server.audio_compare(takes, takes)],
        "audio_process": [server.audio_process(takes, gain, output=str(folder / "gain.wav"))],
        "audio_split": [
            server.audio_split(takes, str(folder / "clips")),
            server.audio_split(takes, str(folder / "clips2"), segments=[{"start": 0.5, "end": 1.5}], dry_run=True),
        ],
        "audio_synthesize": [server.audio_synthesize(spec, str(folder / "synth.wav"))],
        "audio_check_delivery": [
            server.audio_check_delivery(takes, "spotify"),
            server.audio_check_delivery(clipped, "acx_audiobook"),
            server.audio_check_delivery(takes, "list"),
        ],
        "audio_check_game_project": [server.audio_check_game_project(str(game))],
    }


def current_api(folder: Path) -> dict:
    outputs = example_outputs(folder)
    tools = {}
    for name in sorted(t.name for t in asyncio.run(server.mcp.list_tools())):
        tools[name] = {"parameters": parameters(getattr(server, name))}
        if name not in NO_OUTPUT_KEYS:
            assert name in outputs, f"add an example call of {name} to example_outputs() in tests/test_api.py"
            tools[name]["output_keys"] = sorted(set().union(*map(key_paths, outputs[name])))
    return {"tools": tools, "operations": {k: parameters(v, skip=2) for k, v in sorted(process.OPS.items())}}


def flatten(api: dict) -> set[str]:
    lines = {f"operation {op}({', '.join(params)})" for op, params in api["operations"].items()}
    for name, tool in api["tools"].items():
        lines.add(f"{name}({', '.join(tool['parameters'])})")
        lines |= {f"{name} output key {k}" for k in tool.get("output_keys", [])}
    return lines


def test_public_api_matches_the_snapshot(tmp_path):
    saved, now = flatten(json.loads(SNAPSHOT.read_text(encoding="utf-8"))), flatten(current_api(tmp_path))
    changes = [f"- {line}" for line in sorted(saved - now)] + [f"+ {line}" for line in sorted(now - saved)]
    assert not changes, (
        "The public API changed (- removed, + added):\n  " + "\n  ".join(changes) + "\n"
        "If you meant to, run `python tests/test_api.py --update`, commit tests/api_snapshot.json, and describe the "
        "change in CHANGELOG.md."
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as tmp:
        text = json.dumps(current_api(Path(tmp)), indent=1, ensure_ascii=False) + "\n"
    SNAPSHOT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Updated {SNAPSHOT}")
