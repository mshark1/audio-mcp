# audio-mcp: an audio analysis MCP server for AI agents

<!-- mcp-name: io.github.mshark1/audio-mcp -->

[![PyPI](https://img.shields.io/pypi/v/audio-mcp)](https://pypi.org/project/audio-mcp/)
[![CI](https://github.com/mshark1/audio-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/mshark1/audio-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mshark1/audio-mcp/blob/main/LICENSE)
[![audio-mcp on Glama](https://glama.ai/mcp/servers/mshark1/audio-mcp/badges/score.svg)](https://glama.ai/mcp/servers/mshark1/audio-mcp)

**Let Claude, Cursor and other AI agents analyze, check and fix audio files.** Most language models can't listen to a
WAV or MP3. This [MCP](https://modelcontextprotocol.io) server gives them what they *can* reason about: loudness and
peak measurements, plain-language problem reports, spectrogram images, note lists, event timelines and transcripts.
It can also edit and synthesize audio, so an agent can **measure a sound → fix it → verify the change.**

Audio is processed on your machine. No GPU, no API keys.

## Quick start

With [uv](https://docs.astral.sh/uv/) installed, add it to **Claude Code**:

```bash
claude mcp add audio -- uvx audio-mcp
```

Or to **Claude Desktop, Cursor and other MCP clients** (JSON config):

```json
{
  "mcpServers": {
    "audio": { "command": "uvx", "args": ["audio-mcp"] }
  }
}
```

Then ask for what you need:

- *"Why does interview.wav sound bad? Clean it up for Apple Podcasts."*
- *"Check every sound effect in ./sfx for clipping, clicks and uneven loudness."*
- *"Audit the audio in my Godot project."*
- *"Design a short UI confirm sound and check that it isn't harsh."*

[Other ways to install](#other-ways-to-install), including pip and speech-to-text.

## Example: fixing a noisy voice recording

A synthetic voice with mains hum and hiss added, before and after one `audio_process` call
(high-pass, 180 Hz notch, denoise, trim, normalize to -16 LUFS):

![Spectrograms of a voice recording before and after cleanup: the bright 60 Hz and 180 Hz hum bands are greatly reduced and the speech stands out from the background](https://raw.githubusercontent.com/mshark1/audio-mcp/main/docs/voice-before-after.png)

| `audio_analyze` reports | Before | After |
|---|---|---|
| Loudness | -32.2 LUFS | -16.1 LUFS |
| True peak | -11.8 dBTP | -1.0 dBTP |
| Noise floor | -33.4 dBFS | -45.0 dBFS, even though the file is 16 dB louder |
| Mains hum | Warning: 60 and 180 Hz, with the EQ settings to fix it | Not flagged |

The agent doesn't have to guess how to remove the hum, because the report says how:

```
[warning] Mains hum at 60 Hz (peaks at 60, 180 Hz). Fix: notch each with
          {"op":"eq","hz":60,"db":-30,"q":30}, {"op":"eq","hz":180,"db":-30,"q":30};
          for voice, highpass at ~80-100 Hz also removes the fundamental.
```

It can also describe sounds and transcribe melodies:

```
> audio_events sfx.wav                 # a zap, a noise hit, another hit, a rising chirp
  0.09-0.36s | -4dB  | tonal | bright            | glide G#6->A#3 (-34st, held) | sharp attack
  0.59-0.69s | -16dB | noisy | very bright/harsh | sharp attack | held
  ...

> audio_melody melody.wav              # "Mary Had a Little Lamb", transcribed blind
  E4(0.23) D4(0.24) C4(0.23) D4(0.24) E4(0.25) E4(0.25) E4(0.5) D4(0.24) D4(0.26) D4(0.49) E4(0.25) G4(0.26) G4(0.47)
```

## What you can use it for

- **Podcasts, voice and audiobooks:** find hum, hiss and clipping, then check a file against the Apple Podcasts,
  Spotify, YouTube, EBU R 128, ATSC A/85 or ACX spec. See [Delivery checks](#delivery-checks).
- **Game audio:** even out loudness across a folder of sound effects, find clicks and bad loop seams, and audit a
  whole Godot 4 project. See [Game projects](#game-projects-godot-4).
- **Sound design:** synthesize effects from a description, look at the spectrogram and compare versions.
- **Audio code and pipelines:** let a coding agent verify the audio its code produces, including whether two files
  are identical, differ only in gain or really changed.

## Tools

| Tool | What it gives the agent |
|---|---|
| `audio_analyze` | Peak, true peak, RMS, LUFS loudness, clipping, DC offset, a loudness sparkline, silence and noise floor, stereo correlation/width/balance, band energy, brightness, tonal vs. noisy, strongest frequencies as note names, pitch, onsets, tempo, edge clicks, loop-seam quality, a rough estimate of how much is lost on a small speaker, and an **`issues`** list in plain language with suggested fixes |
| `audio_events` | Splits audio into distinct sounds and describes each one: timing, level, attack, whether it holds or fades, tonal/noisy, brightness, pitch or glide. Marks possible echoes |
| `audio_view` | PNG waveform and/or spectrogram, with an optional pitch overlay. Every column covers its full time span, so short clicks aren't skipped on long files |
| `audio_timeline` | Level and brightness over time. Streams the file, so it works on recordings of any length |
| `audio_melody` | Single-line transcription: notes, timings, cents, compact text |
| `audio_transcribe` | Speech to text with local Whisper: timed words, language, speaking rate, long pauses and **uncertain words** *(optional extra)* |
| `audio_check_script` | Compare up to 50 voice clips with expected lines using the speech extra. Pass `clips` as a map from file paths to text. Check matches by ear. |
| `audio_compare` | A/B summary, metric deltas, per-band dB changes, issues fixed or introduced, and a **null test** (identical? only a gain change? lightly changed?) |
| `audio_process` | An ordered chain of edits written to a **new** file: gain, peak/LUFS normalize, true-peak limiter, compressor, noise reduction, RMS normalize, trim, fades, crop, pad, high/low-pass, peaking EQ, shelves, DC removal, polarity, mono/stereo, resample, reverse, seamless-loop crossfade, pause shortening, tape-style speed/pitch change, mix, append |
| `audio_split` | Cuts one recording into separate, named files at quiet gaps or at exact times, with a dry run to preview the clips |
| `audio_batch_survey` | Audits a folder for consistency (loudness outliers, mixed sample rates/channels/formats, uneven leading silence) and returns ready-to-run fixes. For sets meant to differ in loudness, `reference="alarm.wav"` reports how far each file sits above or below that one instead |
| `audio_batch_process` | Applies one edit chain to many files and writes them to an output folder |
| `audio_synthesize` | Declarative synth: band-limited oscillators with phase control, noise colours (pink/brown loop seamlessly), sweeps, ADSR, vibrato, tremolo, filters, pan, note sequences, plus exact test signals (impulse, DC, silence) |
| `audio_info` | Metadata for a file, or a listing of the audio files in a folder |
| `audio_check_delivery` | **Pass/fail against a delivery spec** (Apple Podcasts, Spotify, YouTube, EBU R 128, ATSC A/85, ACX audiobooks, game SFX) with cited sources and a fix that has already been tried on your file |
| `audio_check_game_project` | **Audits a Godot 4 project's audio**: loudness consistency per category, loop settings and clicky seams, defects, and broken or unused `res://` references |

Reads WAV, FLAC, OGG/Vorbis, Opus, MP3, AIFF and CAF natively (via libsndfile). With [FFmpeg](https://ffmpeg.org)
installed it also reads M4A/AAC (phones, Zoom, voice memos), WMA and the audio of video files (MP4, MOV, WebM, MKV):
`winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Debian/Ubuntu,
or set `AUDIO_MCP_FFMPEG` to the binary. Each file is decoded once per session. Edited files are written as
WAV/FLAC/OGG/AIFF/MP3.

### Delivery checks

`audio_check_delivery` tells you whether a file meets a platform's spec and how to fix it if it doesn't. Every
criterion shows what's required, what was measured and whether it passes. The suggested fix is an ordered
`audio_process` chain (noise handling before gain, true-peak limiting last) that has already been simulated on
your file, and the tool says plainly when something can't be fixed automatically, or when heavy background noise
needs a person's judgment. Spec numbers cite their official sources and the date they were checked.

### Game projects (Godot 4)

`audio_check_game_project(project_dir)` audits every .wav/.ogg/.mp3 in a Godot 4 project. It infers categories
(UI, SFX, voice, music, ambience) from folder and file names, or takes your own mapping. It reads the `.import`
settings to find music that won't loop, sound effects that loop forever, and loop seams that click. It compares
loudness within each category (short sounds by their loudest moment, music by integrated LUFS) and reports
outliers with fixes you can run directly. It also scans scenes and scripts for broken, wrongly cased or unused
`res://` audio references. It never modifies the project.

## Other ways to install

```bash
pip install audio-mcp              # or: uv tool install audio-mcp
pip install "audio-mcp[speech]"    # adds audio_transcribe (faster-whisper; downloads a ~145 MB model on first use)
```

Then use `audio-mcp` as the command, for example `claude mcp add audio -- audio-mcp`. To get speech to text without
installing anything permanently, use `uvx --from "audio-mcp[speech]" audio-mcp`.

Needs Python 3.10 or newer. Core dependencies: numpy, scipy, soundfile, matplotlib and the MCP SDK.

To browse the tools and see the server's quality score before installing, visit its
[Glama listing](https://glama.ai/mcp/servers/mshark1/audio-mcp).

### Restricting file access

By default the server can read and write any file your user account can. To confine it, set
`AUDIO_MCP_ALLOWED_DIRS` to a list of directories (separated by `;` on Windows, `:` elsewhere):

```json
{ "command": "uvx", "args": ["audio-mcp"], "env": { "AUDIO_MCP_ALLOWED_DIRS": "/home/me/audio" } }
```

Paths are checked after resolving `..` and symlinks. Other settings: `AUDIO_MCP_MAX_SECONDS` (largest section loaded
into memory per call, default 1800), `AUDIO_MCP_WHISPER_MODEL` (default `base`), `AUDIO_MCP_ROOT` (base for
relative paths).

## How accuracy is checked

The tests mostly use **synthetic signals whose correct answer is known by construction**, so they check
correctness rather than just "no crash":

- **Loudness:** our streaming BS.1770 meter matches pyloudnorm's exact-filter mode within 0.01 LU from 8 to 96 kHz,
  and reads the EBU reference tone (997 Hz, 0 dBFS) at −3.01 LUFS.
- **Limiter:** a +15 dBTP input comes out at exactly −1.0 dBTP with no samples touched by the safety clip.
- **Pitch and melody:** sines, chirps and synthesized melodies are recovered note for note, including repeated notes;
  pitch is within 1 cent from 82 Hz to 1760 Hz.
- **Tempo, onsets, events, silence, stereo phase, hum, clipping, alignment offsets:** each is checked against a
  constructed signal.
- **A contract test** runs every tool on every content type (silence, DC, noise, full-scale square), length
  (1 sample to 3 s), format (16/24/float WAV, FLAC, Vorbis), channel count (1, 2, 6) and sample rate (8–96 kHz).
  Each call must either succeed or fail with an `AudioError` that explains itself.
- **Memory:** analysis is chunked. A 20-minute stereo 48 kHz file analyzes in about 19 s with about 1.2 GB peak
  memory, 0.7 GB of which is the audio itself.

## Design principles

- **Never destructive by default.** `audio_process` writes `<name>_processed.<ext>` next to the input by default,
  keeping the input extension when writable and using `.wav` otherwise. Overwriting needs `overwrite=true`, and
  batch output can't target the input folder.
- **Errors say what to do next.** An unknown op lists every op with its parameters; an undecodable file names the
  supported formats and how to install FFmpeg for the others. Unexpected errors are reported as bugs instead of being
  hidden.
- **Honest about uncertainty.** Chords set `polyphony_likely` instead of reporting a confident wrong pitch, weak
  tempos carry a low-confidence note, Whisper's uncertain words are listed, and LUFS is `null` for clips under
  0.4 s.
- **Compact output.** Rounded numbers, sparklines and one-line event summaries keep responses small enough for
  an agent's context.

## Limitations

- Pitch, melody and per-event pitch assume one note at a time. Chords and full mixes are flagged, not transcribed.
- Denoise is a spectral gate for *steady* noise (hiss, hum, fans, room tone). It doesn't remove clicks, music or
  other voices. Too much `sensitivity` dulls quiet consonants, so verify speech edits with `audio_transcribe`.
- `audio_split` and `shorten_pauses` find gaps by level. They can't tell a cough or a retake from a wanted take, and need
  background noise well below the sound.
- `speed` changes length and pitch together. There's no independent time-stretch or pitch-shift.
- Tempo is a classic autocorrelation estimate; half- and double-tempo errors happen on complex music.
- The tools describe sound, but they don't judge taste ("is this satisfying?").

## Reference signals

[audio-mcp-assets](https://github.com/mshark1/audio-mcp-assets) is a public-domain pack of test and calibration
audio (tones, sweeps, calibrated noise, loudness, stereo and phase tests, impulses, problem files) that an AI agent
built using only these tools. Every file is verified against known ground truth, twice, including independently of
this project.

## Contributing

Improvements from people and AI agents are welcome. See [CONTRIBUTING.md](https://github.com/mshark1/audio-mcp/blob/main/CONTRIBUTING.md); AI coding agents
should also read [AGENTS.md](https://github.com/mshark1/audio-mcp/blob/main/AGENTS.md). The bar for a feature is that it does one thing well, with a test against
known ground truth.

## License

[MIT](https://github.com/mshark1/audio-mcp/blob/main/LICENSE)
