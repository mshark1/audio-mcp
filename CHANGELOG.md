# Changelog

All notable changes to this project are documented here. Tool names, parameters and output keys are a public API
for the agents that call them, so any change to them is listed explicitly.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **`audio_analyze`**: flags possible isolated one-sample clicks and short digital dropouts (3–50 ms) in the mono mix, with up to five times per type. A smoothly joined cut may be undetectable.
- **`audio_split`**: cuts one recording into separate files, at quiet gaps (the threshold adapts to the background) or
  at exact `segments`. Clips can be named; if the number of names doesn't match, nothing is written and the error lists
  the clips found. `dry_run` previews. `cuts_into_sound` flags given times that would chop a sound.
- `audio_process` op `shorten_pauses(max_s, keep, threshold_db)`: tightens long pauses in speech by cutting the middle
  of each one with a crossfade.
- `audio_process` op `speed(factor | semitones)`: tape-style speed change, where length and pitch move together. Useful
  for variations of a sound effect.
- `audio_batch_survey` parameter `reference`: for sets that are meant to differ in loudness, names one file to compare
  the others with. Rows gain `vs_reference` (`lufs_momentary_max` and `lufs` differences), findings say which files are
  louder, quieter or level, and no loudness fix is suggested. Without it, the only change is that a loudness fix's `why`
  ends with "skip this if the files are meant to differ".
- `audio_compare` has `levels.lufs_momentary_max` in `metrics`. When both files are short (up to 10 s), or integrated
  loudness is undefined, `summary` also says how much louder B's loudest moment is. (#21)

### Changed
- `audio_view`: the log-scale spectrogram (the default) now uses long windows for low pitches and short ones for high
  sounds, instead of one 2048-sample window for everything. Notes of low chords show as separate lines, and clicks are
  sharper. Every C, E and A is labelled with its name and frequency, the picture is taller, and it now reaches both
  ends of the clip. Long files take longer to draw. `freq_scale="linear"` keeps its single window.
- `audio_compare`: when the null test's verdict is "different audio", `offset_ms`, `polarity_inverted`, `residual_db`
  and `residual_after_gain_match_db` are now null, because unrelated sounds have none. `note`
  says how far the search went. (#24)
- `audio_compare`: band lines in `summary` end "(vs X for the whole file)" instead of "(vs X overall)". X is now the
  K-weighted level change with silence included, not the change in integrated loudness. If only one file has audible
  sound in its mono mix, one line says so instead. (#22)
- `audio_view` no longer replaces an existing file at `save_to` unless the new optional parameter `overwrite` is true
  (`--overwrite` on the command line). The tool is no longer marked read-only, because `save_to` writes a file.
- `audio_batch_process` stops with an error, before writing anything, when two inputs would get the same output name or
  an output would replace another input. Before, the later file silently replaced the earlier one. (#19, by @lord7a7)
- `audio_batch_survey` and `audio_batch_process`: `pattern` can no longer contain `..` or an absolute path. Pass the
  other folder as `target` instead.
- `audio_analyze`: `silence` is now measured per channel, and a moment is silent only when every channel is. When
  the channels carry unrelated hiss, `noise_floor_dbfs` reads about 3 dB higher than before. (#20, by @lord7a7)

### Security
- With `AUDIO_MCP_ALLOWED_DIRS` set, a batch `pattern` such as `../other/*` could reveal the names (not the contents) of
  audio files outside the allowed folders.

### Fixed
- `audio_process` and `audio_batch_process` no longer erase the loop points stored in a WAV (the `smpl` chunk), which made
  music set to Godot's default "Detect From WAV" stop looping after any edit. They are kept in WAV output and follow
  edits that move the audio, such as `crop`, `pad` and `resample`. `warnings` says when an edit cut into a loop or the output
  format can't keep it. Loop points in RF64 and big-endian (RIFX) WAVs and in AIFF files are still not kept.
- `audio_analyze` no longer suggests a low-bitrate source for a clean synthesized bell with echo at 44.1 kHz. (#30)
- `audio_analyze` no longer reports stereo audio as silent when its channels cancel each other out, or when a quiet sound
  is in only one channel. (#20, by @lord7a7)
- `audio_compare` listed bands in `summary` that had only changed because of silence, or that were far too faint to
  matter. It now lists a band when its balance with the rest changed and it is within 40 dB of the total in either
  file. `band_level_change_db` is unchanged. (#22)
- `audio_compare` could align two files on an overlap with almost none of the sound in it. Alignments now need at
  least 1% of each file's energy, so a file trimmed down to less than that reads as "different audio". (#24)
- `audio_analyze` no longer counts 16-bit rounding noise in a fading tail as partials, which could make it suggest a
  low-bitrate source for a clean synthesized sound such as a bell with an echo. (#23)
- `audio_synthesize`: `saw`, `square` and `triangle` stopped at the 300th harmonic, so a 41 Hz saw had nothing above
  12.4 kHz and `audio_analyze` suggested a low-bitrate source for it. Notes from 20 Hz up now have every harmonic below
  half the sample rate.
- `audio_analyze` no longer counts empty frequency bins as content on quiet recordings. Lowering the gain
  alone could push `content_upper_limit_hz` to half the sample rate and hide the bandwidth warning. (#29)

## [0.5.0] - 2026-12-26

Fewer false reports on clean sounds, better event detection for sound effects, and an estimate of what a small speaker
loses. Thanks to @JeffreyCN282, the first outside contributor, for three of the fixes.

### Added
- **`audio_analyze` estimates small-speaker loss** in a new `small_speaker` object: `loss_db` is how much quieter the
  loudest moment gets through a 500 Hz high-pass (4th order), `lufs_momentary_max` is what remains, and `note` says
  it's an estimate. A loss of 6 dB or more adds an `info` issue. `audio_batch_survey` rows carry the same two numbers,
  with the note once per survey as `small_speaker_note`.
- `audio_events` says whether each sound holds its level. New keys per event: `decay_db` (level near the end relative
  to the peak, ignoring the final fade-out) and `level_shape` (`held`, `fades` or `swells`); both are null for sounds
  too short to have a shape. `as_text` shows it too, e.g. `fades 29dB` or `glide G#5->G6 (+11.4st, held)`. (#10)
- `audio_events` labels possible echoes: a repeat gets `echo_of` (the index of the event it repeats), and the result
  gets `without_echoes` with the event count, spacing and pitch sequence of the rest, plus `echo_delay_s`. Both appear
  only when echoes are found. `event_count`, `spacing` and `pitched_sequence` still cover every event. (#9)
- `audio_batch_survey` reports short files (up to 10 s) whose loudest moments differ by more than 5 dB, with a fix.
  `stats` gains `range_lufs_momentary_max` (loudest file minus quietest). A suggested fix that applies only to some
  files has a `target` list to pass to `audio_batch_process`. (#6)

### Changed
- `audio_batch_survey` suggests at most one loudness fix. For a set of only short files it matches the loudest
  moment instead of integrated loudness, and suggests nothing if those already match. The "consistent" message says
  which loudness measure was compared.

### Fixed
- `audio_events` split a smooth glide into several events, because a sweep crossing frequency bands looked like new
  onsets. A glide is now one event. Note changes, overlapping hits, noise and timbre changes still split. (#7)
- `audio_events` wrote "sharp attack" on events cut from the middle of a steady sound. It now needs the level to rise. A
  quiet sound right before a louder one no longer reports the louder one's attack as its own "slow attack".
- `audio_events` could call a long glide "noisy" or "mixed"; its `character` is now judged moment by moment.
- `audio_analyze` no longer reports clean low tones as clipped. `flat_top_samples` now counts only flat crests with
  steep sides, not the round crest of a low sine. This also corrects the clipping check in `audio_check_delivery`. (#8)
- `audio_analyze` no longer calls the level of a tone its noise floor. The message needs broadband noise in the
  quietest parts, and noise under a steady tone is now reported at its own level. `noise_floor_dbfs` is unchanged. (#8)
- `audio_analyze` no longer suggests a low-bitrate source for tones, chords and glides made of a few partials. (#8)
- `audio_analyze` no longer reports clipping when full-scale peaks merely alternate between channels. Runs of clipped
  samples are now found within each channel. (#4, by @JeffreyCN282)
- `audio_compare` could align two files on a stretch where one of them is silent, which spoiled the null test. Silent
  overlaps are now ignored. (#3, by @JeffreyCN282)
- `audio_analyze` skipped up to the last 10 ms when measuring silence, so a sound at the very end could be missed.
  (#5, by @JeffreyCN282)

## [0.4.0] - 2026-10-16

Batch export to any sample format, for preparing clips for retro and low-memory targets.

### Added
- **`audio_batch_process` takes `subtype`** (new optional parameter, same as `audio_process`): the sample format
  for every output file, e.g. `PCM_16` or `PCM_U8` for 8-bit WAV. With `to_mono` and `resample`, this turns a
  folder of recordings into small clips for retro or low-memory targets such as Game Boy homebrew. The subtype is
  checked against every output format before any file is written.

### Changed
- An unsupported `subtype` in `audio_process` or `audio_batch_process` now fails with the list of subtypes that
  format accepts (and a pointer to WAV for 8-bit), instead of libsndfile's "System error".

## [0.3.0] - 2026-10-14

Three capabilities chosen from research into real audio needs (podcast delivery, indie game audio, AI audio
perception), built in parallel and checked against real recordings before release.

### Added
- **`audio_check_delivery(path, spec)`**: checks a file against `apple_podcasts`, `spotify`, `youtube`,
  `ebu_r128`, `atsc_a85`, `acx_audiobook` or `game_sfx` (`spec="list"` describes them). Returns a pass / pass with
  warnings / fail verdict, a per-criterion table (required, measured, status, note), the cited sources with access
  dates, and an ordered `audio_process` fix (noise handling before gain, true-peak limiting last) that has been
  **simulated on the file** (`fix.verified`). Problems no processing can solve are listed in `fix.cannot_fix`.
  Where a platform doesn't publish how it measures (ACX), the notes say what we approximate.
- **`audio_check_game_project(project_dir)`**: audits a Godot 4 project's audio. It inventories files by
  category, reads `.import` settings (loop mode, trim, normalize, force mono), finds music that doesn't loop, SFX
  that do, and clicky loop seams, checks loudness consistency per category with ready-to-run fixes, flags
  clipping, leading silence, clicks, DC offset, mixed sample rates and stereo SFX, and checks `res://`
  references in scenes and scripts (broken paths, wrong letter case, unreferenced files). Read-only.
- **M4A/AAC, WMA and video files** (MP4, MOV, WebM, MKV, AVI, ...) are read automatically by every tool when
  FFmpeg is installed (or `AUDIO_MCP_FFMPEG` points to it): decoded once to a temporary WAV and cached for the
  session. FFmpeg runs without a shell, with file-only protocol and demuxer whitelists, after the sandbox check.
  `audio_info` reports the codec (via ffprobe when available) and `decoded_via: "ffmpeg"`. New environment
  variables: `AUDIO_MCP_FFMPEG`, `AUDIO_MCP_FFPROBE`, `AUDIO_MCP_FFMPEG_TIMEOUT` (default 300 s),
  `AUDIO_MCP_FFMPEG_CACHE_MB` (default 2048).

### Fixed
- **Saving about a minute or more of audio as OGG could crash the server on Windows** (a stack overflow inside
  libsndfile's Vorbis encoder when given the whole signal in one call; also in 0.2.0). Files are now written in
  blocks. Found by CI on the Godot tests.
- **True peak read about 1.1 dB high on audio longer than about 5.5 s** (block-boundary filter ringing was
  included in the maximum). Affected `true_peak_dbtp`, the true-peak warning, `normalize_peak(true_peak=true)` and
  `normalize_lufs` ceilings. Found by the perception benchmark in audio-mcp-assets.

### Changed
- Without FFmpeg, opening these formats fails with an error naming the format and per-OS install commands. Folder
  listings report them under `needs_ffmpeg`. Batch tools include them only when FFmpeg is available.

## [0.2.0] - 2026-10-13

Improvements found by using audio-mcp for real work: an AI agent built a public-domain reference-signal pack with
these tools only, and logged every failure. See https://github.com/mshark1/audio-mcp-assets (FRICTION.md).

### Added
- Synth waves `impulse` (one full-scale sample, or a train at `freq` per second), `dc` (constant offset) and
  `silence`. These test-signal waves skip the default fade unless an `envelope` is given.
- Oscillator `phase` (degrees). Oscillators now start exactly at that phase on the first sample (previously one
  sample in), which matters for test signals.
- `audio_process` ops `polarity` (invert all channels or one) and `normalize_rms`.
- `levels.lufs_momentary_max` in `audio_analyze` (and in process/synthesize level summaries): EBU momentary
  loudness, the loudest 400 ms window, defined for clips of any length. Integrated LUFS stays `null` under 0.4 s.
- `normalize_lufs(measure="momentary_max")` to match the loudness of short sound effects.
- `normalize_peak(true_peak=true)` to normalize to a true-peak (dBTP) target.

### Fixed
- Pitch was biased sharp at higher frequencies (+3.3 cents at 997 Hz, +10 cents at 1760 Hz). It's now within
  1 cent from 82 Hz to 1760 Hz (`audio_analyze` pitch, `audio_melody`, event pitch).
- Onsets in the last frame of a file were missed, and `audio_events` couldn't see a sound in the final few
  milliseconds.
- `audio_events` ignored sounds shorter than 30 ms (clicks, ticks). Events can now be as short as 10 ms.
- Synthesized pink and brown noise had energy down to 0 Hz (DC drift, "rumble" warnings); it now has nothing
  below 20 Hz and still loops seamlessly.
- The mains-hum warning fired for a single note on a mains harmonic (e.g. 250 Hz); it now needs the 50/60 Hz
  fundamental or its 2nd harmonic.

### Changed (output an agent may rely on)
- `spectrum.flatness` / `spectrum.character` and event `character` now use per-octave flatness. Pink and brown
  noise (and other sloped noise) report `noise-like` / `noisy` instead of `mixed` / `tonal`, and speech now
  reports `mixed tonal/noise` instead of `tonal`. Numeric flatness values differ from 0.1.x.
- `normalize_lufs`'s `ceiling_db` is now always a true-peak ceiling. Without `limit` it used to cap the sample
  peak, so true peaks could exceed it.
- `audio_batch_survey` compares sets of short one-shots by `lufs_momentary_max` (was RMS), and suggests
  `normalize_lufs` with `measure="momentary_max"` and no limiter (was a generic `normalize_peak`). Per-file rows
  include `lufs_momentary_max`.
- `stereo.width` is `phase problem (negative correlation)` only below -0.3 correlation (was: any negative
  value). Near-zero correlation now reports `wide`, and the out-of-phase issue no longer fires for wide stereo
  material. The issue message now includes the mono-sum level change.

## [0.1.1] - 2026-10-12

Packaging and discoverability only; no changes to tools or their output.

### Added
- Listed in the official MCP Registry as `io.github.mshark1/audio-mcp` (`server.json`); releases now publish there
  automatically.
- `Dockerfile` for running the server in a container (used by directories that inspect MCP servers), built and
  smoke-tested in CI.

### Changed
- `scripts/smoke_stdio.py` now fails when a call that should succeed errors, and can test any server command
  (e.g. the Docker image).

## [0.1.0] - 2026-10-12

First public release.

### Tools
- `audio_info`, `audio_analyze`, `audio_timeline`, `audio_view`, `audio_melody`, `audio_events`,
  `audio_transcribe` (optional `speech` extra), `audio_compare`, `audio_process`, `audio_batch_survey`,
  `audio_batch_process`, `audio_synthesize`.

### Highlights
- Streaming ITU-R BS.1770 loudness meter, validated against pyloudnorm (within 0.01 LU, 8-96 kHz).
- True-peak look-ahead limiter, compressor, speech-safe denoiser.
- Optional sandbox: `AUDIO_MCP_ALLOWED_DIRS`.
- Bounded memory: about 1.2 GB peak to analyze a 20-minute stereo 48 kHz file.
