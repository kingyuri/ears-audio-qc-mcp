# Changelog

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
