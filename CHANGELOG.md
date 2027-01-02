# Changelog

## Unreleased

Fixed

- `apply_fixes` now stops with the reason when ffmpeg cannot cut a silence or set the loudness, instead of
  carrying on with a file that was never written.
- Fewer false alarms on spoken lines when the separate tracks are given. A line marked "hard to hear" or "there but
  unclear" although it is loud enough over the music and effects is now transcribed again from the voice track alone.
  If the voice track on its own reads the same way, the doubt comes from the transcriber (an unusual word or name), not
  from the mix, and the line is no longer flagged. `checklist_check` and `listen_to_media` both do this.

## 0.3.0 (2026-12-29)

EARS now says how well each thing can be heard, and admits what it does not know.

New

- `find_recording` (`ears match`): give the sound files you put into a video, and EARS finds each exact recording in the
  finished video, to a few thousandths of a second, and says whether it comes through or is covered. It compares the
  waves, so no model guesses what a sound is, and it finds short effects under talking or music that `find_sound` cannot
  name. With the separate tracks more is found, and what covers a sound is measured and named. A find must clearly beat
  three decoys made from the recording itself, and it must be sharp in time, so "not found" is the answer when EARS is
  not sure. A held note or hum fits any sound of its pitch: EARS lists that place in `same_pitch` and says it cannot
  tell whether it is your recording.
- `find_recording` and the checklist take `part`: the piece of a file that went into the video, in seconds of the file
  (one footstep out of a walk, the last of three knocks). A small piece is often not found from the whole file.
- `checklist_check`: a need can carry its `recording` (and `pitch`). It is then looked for as that exact file first.
  New status "there": the recording is in the video, but the video alone cannot show how well it comes through.
- `checklist_check` (`ears checklist`): you list the sounds and spoken lines a video needs, with times if you know them.
  Each one comes back as heard clearly, there but covered, there but quiet, there but unclear, missing or not heard, with
  the reason and a plain fix. With the separate tracks of the mix it can tell covered from missing.
- `before_after_check` (`ears compare`): two versions of one video: what got better, what got worse, what is still a
  problem.
- `listen_to_media` rates every spoken line: `hearing` (clear, hard to hear, buried), `why`, `fix`,
  `quieter_than_others_db` and, with `tracks` or `under_speech`, how much the music and effects cover it. The lines that
  need attention are repeated in `warnings` and lead the `summary`.
- `listen_to_media` takes `tracks` (`ears listen --track voice=voice.wav --track music=music.wav`).

Fixed

- The words no longer change with the part asked for. A recording is cut into the same pieces at the same quiet moments
  every time. Before, listening from another start could lose a line.
- A quiet line the speech model missed is looked for again, on a closer second listen of the stretches without words.
  What that second listen adds must be convincing: well heard, as long as speech takes, and not one of the phrases a
  speech model invents over music.
- `find_sound`: the same sound in other words no longer counts against a match ("a camera shutter" against "a camera
  shutter click").
- `find_sound`: `found: false` no longer comes with `times`. Weak guesses moved to `maybe_times`, and `answer` says it in
  one sentence. A moment that fits well but fits a look-alike even better (running tap water and "spraying") is named
  as such, not called a weak match.
- A sound name the second model does not confirm is now "unknown sound" with `could_be`, instead of a wrong name.
- A line too short to judge says "too short to tell" instead of guessing child, woman or man. With `known_voices` it
  takes the usual kind of its speaker. Voice pitch is read from the clean voice when `tracks` or `under_speech` is given.
- A long stretch of fast talk without full stops is cut into lines at its longest pauses.
- How far a sound stands over the rest of the mix (`over_the_rest_db`, with tracks) is counted in a fairer way. Before,
  one very loud moment in one pitch band could drag the whole number down, and a short sharp sound that the finished mix
  plainly shows came out as "covered". Now every part of the sound counts once, by how much of it stays free. With this
  count, a sound EARS does not recognise is "not heard" when it lies more than 6 dB under everything else in its own
  pitch range.

Changed (read this if you parse the output)

- `checklist_check`: `status` can also be "there", and `recognised` can be "your recording".
- `find_sound`: `times` now holds only "clear" and "likely" moments. "maybe" moments are in `maybe_times`. Before, they
  were in `times` even when `found` was false.
- `listen_to_media`: `heard[].sound` can be "unknown sound", and `lines[].voice` can be "too short to tell".
- Everything else is added, nothing removed: `answer`, `maybe_times`, `lead`, `warnings`, `could_be` and the per-line
  fields above.

## 0.2.0 (2026-12-28)

EARS can now listen, not only measure.

- `listen_to_media`: names sounds with times, writes down the words, and labels each line as a child, a woman or a man.
- `find_sound`: finds when any sound described in plain words happens.
- `compare_voices`: is it the same voice across recordings, and does a voice drift inside one recording.
- Command line: `ears listen`, `ears find`, `ears same-voice`.
- New optional extra `[listen]`. Existing tools and results are unchanged.

## 0.1.0 (2026-12-19)

First public release: the EARS 1.1 audio QC engine, packaged as a standalone MCP server and CLI.

- MCP server (stdio) with six tools: `check_setup`, `list_profiles`, `measure_audio`, `analyze_media`,
  `read_report`, `apply_fixes`. Works with MCP Python SDK v1 (1.10+) and v2.
- `analyze_media` sends progress notifications and runs heavy work off the event loop.
- Generic profiles (`narrated`, `narrated_tl`, `music_sfx`) plus custom JSON profiles, replacing the original
  channel-specific rules.
- No hard-coded paths. Whisper and Demucs are optional extras run in a worker process
  (`EARS_WORKER_PYTHON` can reuse another venv). The audio-LLM review is optional and works with any
  OpenAI-compatible endpoint that accepts audio.
- Path restriction with `EARS_ALLOWED_DIRS`.
- Audio-only inputs (wav, mp3, m4a...) are supported, including fixes.
- Word normalisation keeps non-Latin scripts instead of erasing them.
- `narrated_tl` sends missing script words to HUMAN_REVIEW instead of HOLD, as the validation recommended.
- Fixes report anything they could not apply (`not_applied`) instead of skipping it silently. After ducking,
  loudness is re-normalised to the profile's target instead of a fixed -14 LUFS.
- Test suite on generated audio and video (no media files in the repo); CI on Linux, Windows and macOS.
