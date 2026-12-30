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
| `start`, `end` | number | whole file | seconds. The words are the same whatever part you ask for |
| `use_whisper` | bool | true | write down the words, label who speaks each line and rate how well it can be heard |
| `under_speech` | bool | false | take the talking out first (Demucs). Finds a few more sounds, and lets EARS estimate how much the music covers each line; about 20 s extra per minute on a CPU |
| `known_voices` | object | none | `{"Name": "recording.wav"}`: name who says each line, and flag lines that sound unlike the usual voice |
| `tracks` | object | none | the separate tracks of this mix: `{"voice": "voice.wav", "music": "music.wav", "sfx": "sfx.wav"}`. The talking alone must be called `voice` (or `dialogue`, `narration`, `vocals`); give at least one more. How much each line is covered is then measured, not estimated |
| `language`, `whisper_model` | string | auto | |

Returns `summary` (one plain paragraph, hard-to-hear lines first), `warnings` (the lines that are hard to hear or buried),
`all_through` (background sounds), `heard`, `lines`, `speakers`, `skipped` and `limits`.

Each entry in `heard` has `start`, `end`, `at`, `sound`, `sure` and other possible names in `or`.
`sure`: **clear** = both models agree. **likely** = weaker agreement, or one very strong score. **maybe** = one model only;
treat it as a place to listen, not as a fact. When the second model does not confirm a name at all, `sound` is
**"unknown sound"** and `could_be` lists the names it might be: better no name than a wrong one.

Each entry in `lines` has the words (`text`), `start`, `end`, `pitch_hz`, `voice` and:

| Field | Meaning |
|---|---|
| `hearing` | **clear**, **hard to hear** or **buried** |
| `why`, `fix` | the reason in plain words, and what to do: "raise this line about 6 dB" |
| `quieter_than_others_db` | how far this line is under the other lines of the same recording. 9 dB or more is "hard to hear", 15 dB or more "buried" |
| `over_bed_db`, `covered_share`, `covered_by` | the voice against the music and effects under it, with `tracks` (measured) or `under_speech` (estimated; `cover_from` says which). Under 0 dB the bed is louder than the voice |
| `word_confidence` | how sure the speech model was of the words |
| `heard_on` | "second listen" when the line was only caught on a closer second pass: a sign that it is hard to hear |
| `voice` | child, woman, man, or **"too short to tell"** for a line under a second or under three words. With `known_voices` a short line takes the usual kind of its speaker (`voice_from`: "known voice") |

## find_sound

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | |
| `sounds` | list of strings | required | 1 to 50 descriptions: source, action, material. "a wooden door slamming" works better than "scary door" |
| `start`, `end` | number | whole file | seconds |
| `under_speech` | bool | false | as above |

For each description:

| Field | Meaning |
|---|---|
| `answer` | one plain sentence, for example "Found 2 times (clear): at 0:12.4, 0:31.0." or "Not found for sure. 1 moment sounds a little like it (at 0:31.0), but more like wind. These are in maybe_times, not in times." When a moment fits well and a look-alike fits even better, it says so: "At 0:13.6 something fits it well, but fits spraying even better: it may be your sound or a look-alike, so listen there." |
| `found` | true only when `times` is not empty or the sound runs `all_through` |
| `times` | the moments EARS stands behind ("clear" or "likely"), each with `start`, `end`, `at`, `peak`, `sure`, `lead` |
| `maybe_times` | weak guesses: places to listen, not findings. They never make `found` true |
| `sounds_more_like` | other sounds that fit that moment better. The same sound in other words is never listed here |
| `lead` | how far the sound you asked for is ahead of every other name at that moment. Under 0, something else fits better |
| `best_moment` | the closest place when nothing is found |

## find_recording

You give the sound files you put into the video; EARS finds each exact recording in the finished video and says whether
it comes through. Nothing is guessed: the video is compared with the recording wave by wave, so a short effect under
talking or music can be found where `find_sound` cannot name it. Use it when you have the files; use `find_sound` when you
only have a description. No model and no graphics card are needed.

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | video or audio file, up to 30 minutes in one call |
| `recordings` | list | required | 1 to 60 recordings. Each is a path, or `{"recording": "hen.wav", "pitch": -2, "at": [10.6, 27.1], "name": "hen"}`. `pitch` is how many semitones the recording was shifted in the video (0 when left out; a list of up to 8 tries each). `at` is optional: the whole file is searched either way. `part` is for a file of which only a piece went in: `{"recording": "walk.wav", "part": [0.8, 1.1]}` looks for the piece from 0.8 to 1.1 seconds of the file |
| `start`, `end` | number | whole file | seconds |
| `tracks` | object | none | the separate tracks of this mix, as for `listen_to_media`. The recording is then also looked for in every track: more is found, and what covers it is measured and named |

For each recording:

| Field | Meaning |
|---|---|
| `answer` | one plain sentence: `"hen" is there twice, at 0:10.6, 0:27.2, and it comes through each time.` |
| `found`, `times` | true when it was found at least once, and the times |
| `moments` | each find: `at`, `until`, `pitch`, `likeness` (0 to 1), `matched` (the share of the recording that was found: under 1 when it was cut short or partly covered), `status`, `why`, `fix`, `over_db`, `by`, `measured_from` ("film" or "tracks"), and with tracks `in_track` and `film_status` |
| `not_found_at` | the times you gave where it was not found |
| `look_alike` | true when the recording looks like other sounds in the video (a short click or a low thump does). EARS then asks for more proof, and can miss one that is there |
| `same_pitch` | times where a sound of the recording's pitch plays that EARS does not call a find. A steady note or hum looks like any other sound of its pitch, so EARS cannot tell whether it is your recording. Empty for most sounds |
| `part` | the piece of the file that was looked for, when you gave one |

The status of a find:

| Status | Meaning |
|---|---|
| **there, loud enough** | it comes through. With tracks: its track stands 6 dB or more over everything else there. From the video alone: it is the main thing that sounds there in its own pitch range |
| **there** | video alone only: it is in the video, and other sounds are about as loud. The video alone cannot show how well it comes through. Give the tracks |
| **there but covered** | something else is louder there. With tracks this is measured and the fix names what to lower. From the video alone it is an estimate, and says so |

What it cannot do:

- **"Not found" does not prove a sound is missing.** Even in clean tracks about one placement in eight is missed.
- The pitch must be given. A recording that went in at another pitch or speed than you say, backwards, stretched, or under
  heavy echo is not found.
- Say which piece went in. When you used one footstep out of a long walk, or the last of three knocks, give that piece
  with `part`. From the whole file a small piece is often not found: in one test film that used such pieces, 4 placements
  in 10 were found from the whole files and 7 in 10 from the pieces.
- Low thumps and short clicks look like each other, and very quiet layers disappear under louder ones: these are the usual misses.
- A steady note or hum (one piano note, a held tone) cannot be proven. A real find is sharp in time: moved by a few
  hundredths of a second it stops matching. A held note still matches, and it matches any other instrument playing that
  note just as well. EARS then lists the place in `same_pitch` and says it cannot tell.
- Two cuts of the same take can match each other.
- A sound made in code (a synth hit, a generated tone) has no recording to look for.

```bash
ears match video.mp4 hen.wav camera_click.wav
ears match video.mp4 hen.wav --pitch=-2 --at 10.6 --at 27.1 --track voice=voice.wav --track music=music.wav --track sfx=sfx.wav
ears match video.mp4 knocks.wav --part 0.7 1.0
ears match video.mp4 --recordings recordings.json --json
```

## checklist_check

You say what the video needs; EARS says for each one whether it can be heard.

| Argument | Type | Default | |
|---|---|---|---|
| `media_path` | string | required | video or audio file |
| `needs` | list | required | `{"sound": "a door creak", "at": 12.5}`, `{"sound": "a click", "at": [3, 8.5]}`, `{"sound": "footsteps", "at": 30, "until": 32}`, `{"line": "Please close the door", "at": 20, "until": 22}`. A sound with the file you put in: `{"sound": "a hen clucks", "recording": "hen.wav", "pitch": -2, "at": 13.6}` (`sound` and `pitch` may be left out; add `"part": [0.8, 1.1]` when only that piece of the file went in). Times are optional but help a lot. Up to 200 needs, with at most 50 different sounds and 60 different recordings |
| `tracks` | object | none | the separate tracks of this mix, as for `listen_to_media`. Only they can prove that something is covered or missing |
| `language`, `whisper_model` | string | auto | |

Each item comes back with a `status`, the reason (`why`), a plain `fix` and the measured `numbers`:

| Status | Meaning |
|---|---|
| **heard clearly** | EARS hears it in the finished mix |
| **there, loud enough** | sounds only. With tracks: EARS recognises it in its own track and it stands well over the rest. EARS's finder just cannot pick it out of the full mix. Not a fault in your mix. Also: your own recording was found and it comes through |
| **there** | your own recording is in the video, but the video alone cannot show how well it comes through. Not a problem by itself: give the tracks for the firm answer |
| **there but covered** | it is there, and something else is louder at that moment. The fix says what to raise or lower, and by about how much |
| **there but quiet** | a spoken line much quieter than the other lines |
| **there but unclear** | something is there, but EARS cannot make out those words, or cannot tell if it is that sound: it does not recognise it, or a look-alike fits even better. Check it by ear |
| **missing** | with tracks: the effects track is silent there, or nobody says the line. A recording that is merely not found is never called missing for that reason alone |
| **not heard** | EARS does not hear it and cannot tell missing from covered. Give the tracks, or the time |

Also returned: `summary`, `counts`, `tracks_used`, `skipped`, and per item `recognised` ("in the film", "alone", "your
recording" or "no"), `covered`, `heard_at`, `heard_as` (the words as heard) and, when tracks were used, `in_film` (what the
mix alone would have said). Tracks that do not belong to the file are refused and named in `skipped`.

A need with a `recording` is looked for as that exact file first (see `find_recording`): that is measured, and it finds
short sounds under talking that listening cannot name. When the file is found at another time than you gave, the answer
says where. When it is not found and the need has a `sound` name, EARS still listens for that sound the usual way, and
says that the file itself was not found.

A sound asked for without a time is only looked for in the finished mix, and only counts when it is clearly ahead of
every other name. Give the time whenever you know it.

```bash
ears checklist video.mp4 --track voice=voice.wav --track music=music.wav --track sfx=sfx.wav \
    --sound "a door creak@12.5" --sound "a click@3,8.5" --line "Please close the door@20-22"
ears checklist video.mp4 --needs needs.json
ears checklist video.mp4 --recording "hen.wav@13.6" --recording "camera_click.wav@3,8.5"
```

## before_after_check

Two versions of one video, for example before and after a new mix.

| Argument | Type | Default | |
|---|---|---|---|
| `before_path`, `after_path` | string | required | the two versions |
| `needs` | list | none | as for `checklist_check`: each need is then checked in both versions |
| `tracks_before`, `tracks_after` | object | none | separate tracks of each version |
| `language`, `whisper_model` | string | auto | |

Returns `verdict` (**better**, **worse**, **mixed** or **same**), `summary`, and the lists `better`, `worse`,
`still_a_problem` and `changed` in plain sentences ("... was hard to hear, now clear"). Also `needs` (each need with its
status `before` and `after`), `words_only_before`, `words_only_after` and `loudness` (LUFS and true peak of both).

Both versions are judged the same way. When only one of them comes with tracks, better and worse are decided from the
two finished mixes alone, and what the tracks add is listed apart in `tracks_say`, so that knowing more about one version
is never counted as an improvement.

```bash
ears compare old_mix.mp4 new_mix.mp4 --line "Please close the door@20-22" --track-after voice=voice.wav --track-after music=music.wav
```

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
