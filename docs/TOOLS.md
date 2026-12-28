# MCP tools

All paths are **absolute paths on the machine running the server**. Every tool returns a JSON object with `ok`
(true/false); on failure, `error` says what went wrong in plain words.

## check_setup

No arguments. Returns versions of ffmpeg/ffprobe, whether faster-whisper and Demucs are importable by the worker
Python, the Whisper model and device, the AI-review configuration, NVIDIA GPU memory (if `nvidia-smi` exists), the
allowed folders, a `can_run` map of every check group, and `tips` for what to install.

## list_profiles

| Argument | Type | Default | |
|---|---|---|---|
| `profiles_file` | string | none | JSON file of custom profiles (see CONFIGURATION.md) |

## measure_audio

Fast (a few seconds), model-free, writes nothing (uses a temporary folder).

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | video or audio file |
| `profile` | string | `narrated` | sets the loudness target, silence threshold and loop-seam rule |
| `profiles_file` | string | none | |

Returns `status`, `findings`, and `metrics`: `integrated_lufs`, `lra_lu`, `true_peak_dbtp`, `sample_peak_dbfs`,
`clipping`, `silences`, `level_jumps`, `ending`.

## analyze_media

The full QC. Sends MCP progress notifications (10 steps) when the client asks for them. Expect roughly 1x to 2x the
media length on a CPU with Whisper medium and Demucs; much less with `whisper_model: "small"` or a CUDA GPU.

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | video or audio file |
| `profile` | string | `narrated` | `narrated`, `narrated_tl`, `music_sfx` or a custom name |
| `script_path` | string | none | the exact narration as `.txt` (best) or `.md`. In Markdown, quoted lines are used if present |
| `captions_path` | string | auto | `.srt`, `.vtt` or `.json`. Auto: `<media>.srt`, `<media>.vtt`, `<media>_captions.json` |
| `cues_path` | string | auto | SFX cue sheet. Auto: `<media>.cues.json`, `<media>_cues.json` |
| `output_dir` | string | `<media folder>/<media name>_ears` | |
| `language` | string | profile | Whisper language code override |
| `whisper_model` | string | `EARS_WHISPER_MODEL` or `medium` | `tiny`, `base`, `small`, `medium`, `large-v3`... |
| `use_whisper` | bool | true | needed for speech, script and caption checks |
| `use_demucs` | bool | true | needed for balance and voice-character checks |
| `use_ai_review` | bool | false | experimental, needs configuration |
| `profiles_file` | string | none | |

Returns a compact brief: `status`, `meaning`, `counts` per severity, up to 15 non-INFO `findings` (each with
`fixable_with` when an auto-fix exists), `skipped` checks and why, and the paths of the report files.

When a heavy dependency is missing, the run still completes and lists what was skipped. It does not fail.

### Cue sheet format

```json
{"cues": [{"t": 0.35, "name": "kick 1"}, {"t": 3.75, "name": "freeze hit"}]}
```

`t` is the time (seconds) where the picture expects a sound hit. Export it from your editor or build script.

## listen_to_media

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | video or audio file |
| `start`, `end` | number | whole file | seconds |
| `use_whisper` | bool | true | write down the words and label who speaks each line |
| `under_speech` | bool | false | take the talking out first (Demucs). Finds a few more sounds; about 20 s extra per minute on a CPU |
| `known_voices` | object | none | `{"Name": "recording.wav"}`: name who says each line, and flag lines that sound unlike the usual voice |
| `language`, `whisper_model` | string | auto | |

Returns `summary` (one plain paragraph), `all_through` (background sounds), `heard` (each with `start`, `end`, `at`,
`sure`, and other possible names in `or`), `lines` (words, `pitch_hz`, `voice`), `speakers`, `skipped` and `limits`.

`sure`: **clear** = both models agree. **likely** = weaker agreement, or one very strong score. **maybe** = one model only;
treat it as a place to listen, not as a fact.

## find_sound

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | |
| `sounds` | list of strings | required | 1 to 50 descriptions: source, action, material. "a wooden door slamming" works better than "scary door" |
| `start`, `end` | number | whole file | seconds |
| `under_speech` | bool | false | as above |

For each description: `found`, `times`, `all_through` and `best_moment` (the closest place when nothing is found).
`sounds_more_like` names sounds that fit that moment better.

## compare_voices

| Argument | Type | Default | |
|---|---|---|---|
| `recordings` | list of strings | required | one person talking alone, no music, 10 seconds or more |

`pairs`: 0.60 or more is "same", 0.50 to 0.60 "unsure", lower "different". `steadiness`: does one recording stay the same
voice throughout. It measures likeness. It does not identify people, and it is not proof of identity.

## read_report

| Argument | Type | Default | |
|---|---|---|---|
| `report_path` | string | required | `audio_qc.json` or its folder |
| `detail` | `summary` / `full` / `markdown` | `summary` | |

`summary` and `full` also return `available_fixes`.

## apply_fixes

| Argument | Type | Default | |
|---|---|---|---|
| `report_path` | string | required | `audio_qc.json` or its folder |
| `fixes` | list of strings | all listed in the report | any of `fix_silence`, `duck_music`, `retime_audio`, `smooth_ending`, `normalize_loudness`, `shift_captions`, `retime_cues` |

Writes `<report folder>/fixes/vN/` with the fixed media (`<name>_earsfix_vN.mp4`, or `.wav` for audio files),
corrected captions or cue sheet when relevant, intermediate step files and `fix_log.json`. Returns the steps run,
anything `not_applied` (with the reason) and `output_media`.

Order of operations: silence cuts (picture and sound together) first, then music ducking (from the Demucs stems,
skipped if the timeline was cut), re-timing, ending fade, then loudness normalisation (always re-run after
ducking). Captions and cue sheets are written as new files.

**Always analyze the fixed copy again and listen before it replaces the original.**
