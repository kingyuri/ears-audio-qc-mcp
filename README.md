# EARS: audio QC for short-form video, as an MCP server

**EARS** listens to your video before your audience does. It checks the audio of a Short, Reel or TikTok (or any
video or audio file) and gives you one verdict, **PASS, AUTO_FIX, HUMAN_REVIEW or HOLD**, with a timestamped list
of what is wrong and how sure it is.

It runs **100% locally and free**: ffmpeg and numpy for measurements, optionally
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech and
[Demucs](https://github.com/facebookresearch/demucs) for voice/music separation. No API keys, no uploads, no
accounts. It works with any MCP client: Claude Code, Claude Desktop, Cursor and others. It also has a plain
command line.

> Built by a solo creator to QC his own channels' Shorts after every render. Released free and open source in case
> it helps yours.

## It listens

Six skills that answer everyday questions. They run on your computer, free, with no uploads.

| Ask your AI | Tool | What you get |
|---|---|---|
| "What do you hear in this video?" | `listen_to_media` | Sounds with times (knock, door, rain, thunder, dishes, laughter...), every spoken line, whether a child, a woman or a man says it, and how well each line can be heard: **clear, hard to hear or buried** |
| "Can you hear a spoon stirring a cup? When?" | `find_sound` | The times of **any** sound you describe in plain words, with a one-sentence answer |
| "Is my own sound effect in the video? Where?" | `find_recording` | You give the sound file you used. EARS finds that exact recording in the finished video, to a few thousandths of a second, and says whether it comes through or is covered. **Measured, not guessed** |
| "Is everything this video needs really there?" | `checklist_check` | For each sound and line you list: **heard clearly, there but covered, or missing**, with a plain fix such as "raise this line about 6 dB" |
| "Did the new mix get better?" | `before_after_check` | Two versions of one video: what got better, what got worse, what is still a problem |
| "Is my narrator still the same voice?" | `compare_voices` | "same / unsure / different" between videos, and whether an AI voice drifts from line to line |

```bash
ears listen video.mp4
ears find video.mp4 "a knock on a wooden door" "a dog barking"
ears match video.mp4 hen.wav camera_click.wav --track voice=voice.wav --track sfx=sfx.wav
ears checklist video.mp4 --line "Please close the door@20-22" --sound "a door creak@12.5"
ears compare old_mix.mp4 new_mix.mp4
ears same-voice episode1_voice.wav episode2_voice.wav
```

### New in 0.3.0: honest answers

- **A quiet line gets a warning.** A speech-to-text model can write a line down perfectly while the line is far too quiet
  for a viewer. EARS now measures every line against the other lines, and against the music and effects under it, and says
  so: "hard to hear: about 12 dB quieter than the other lines. Raise this line about 6 dB."
- **The same words whatever part you ask for.** A recording is always cut at the same quiet moments, so listening from
  0:00 or from 0:46 gives the same lines.
- **Covered, missing, or just not recognised.** Give the separate tracks of your mix (`voice`, `music`, `sfx`...) and EARS
  can tell a sound that is missing from one that is covered by the music, and from one that is loud enough but that it
  cannot recognise. Without the tracks it says "not heard" and does not pretend to know why.
- **Far fewer wrong names.** When its two models disagree, EARS says "unknown sound" and lists what it could be. A line too short
  to judge says "too short to tell" instead of guessing child, woman or man.
- **`found` means found.** `find_sound` keeps weak guesses apart in `maybe_times`, and the same sound in other words
  ("a camera shutter" for "a camera shutter click") no longer counts against a match.
- **Your own sound files are found by measuring.** A short effect under talking or music is the hardest thing to name by
  listening. So when you have the file you put in, give it: `find_recording` (or `"recording"` in the checklist) compares
  the video with that recording wave by wave. No model guesses what the sound "is". If you used only a piece of the
  file, say which piece (`part`).

How it works: one model (Meta's PE-A-Frame) matches words to every 40 ms of sound. A second one (MIT's AST) has to agree
before EARS says "clear". Rival sounds are checked too, so a child talking is not reported as a baby crying. How well a
line can be heard is plain measuring: its level in the speech range (300 to 3400 Hz) next to the other lines, and next to
the music and effects at that moment. Finding your own recording is plain measuring too: the video and the recording are
compared in small tiles of time and pitch, and a find has to clearly beat three decoys made from the recording itself
(played backwards, and at two wrong pitches). It also has to be sharp in time: a held note that fits any note of its
pitch is not called a find. Tested results and misses:
[docs/VALIDATION.md](docs/VALIDATION.md#listening-030).

EARS recognises sounds and measures levels. It cannot tell you whether a voice is good, a scare is scary or a voice is
right for a character. Use your ears.

## What it checks

Every finding is labelled **MEASURED** (from ffmpeg, numpy or Whisper word timings) or **AI_INFERRED** (from an
optional local audio LLM), with a confidence score and start/end times.

| Check | How | Needs | Verdict when found |
|---|---|---|---|
| Loudness (integrated LUFS) and true peak | ffmpeg EBU R128 | ffmpeg | AUTO_FIX (2-pass loudnorm) |
| Clipping | runs of full-scale samples | ffmpeg | HOLD (can't be undone) |
| Accidental silence gaps | ffmpeg silencedetect | ffmpeg | AUTO_FIX (cuts picture and sound together) |
| Sudden level jumps | 300 ms RMS windows | ffmpeg | HUMAN_REVIEW (big) / INFO |
| Abrupt ending vs intended loop seam | last 50/500 ms energy | ffmpeg | AUTO_FIX (fade) / INFO |
| No narration where narration is expected | Whisper | `[whisper]` | HOLD |
| Unclear speech | Whisper word confidence | `[whisper]` | HUMAN_REVIEW |
| Missing, extra or wrong words vs your script | Whisper vs script alignment | `[whisper]` + script | HOLD / HUMAN_REVIEW |
| Caption timing shift or drift | captions vs spoken word times | `[whisper]` + captions | AUTO_FIX (shift) / HUMAN_REVIEW |
| Music drowning the voice | Demucs stems, voice-over-music dB | `[full]` | AUTO_FIX (duck) / HUMAN_REVIEW |
| Robotic, monotone or distorted voice | pitch stability, crest factor, flatness | `[full]` | HUMAN_REVIEW |
| SFX out of sync with your cue sheet | audio onsets vs cue times | ffmpeg + cue sheet | AUTO_FIX (retime) / HUMAN_REVIEW |
| Audio hits vs visual cuts | scene cuts vs onsets | ffmpeg | AUTO_FIX (retime) |
| Too few / too many SFX, weak payoff | onset density, loudness arc | ffmpeg (`music_sfx`) | HUMAN_REVIEW |

**Statuses:** PASS = nothing blocking. AUTO_FIX = only fixable issues. HUMAN_REVIEW = needs a human ear.
HOLD = a measured defect EARS will not fix (clipping, missing script words, no speech, no audio).

**Auto-fixes** always write a new numbered copy (`fixes/v1/`, `v2/`...). They never overwrite your original or an
earlier fix, and they never regenerate narration. They only re-mix, re-time, trim silence or fade.

## How reliable is it?

EARS was tested blind on 50 deliberately damaged samples of real posted Shorts (English narration, Tagalog/Taglish
narration, and SFX-driven Shorts with no narration). The answer keys were kept separate from the tool. On the
held-out round:

- **Reliable enough to automate:** clipping (4/4 found, 0 false alarms in 46 chances), inserted silences (4/4, 0
  false alarms), loudness and true peak (exact), SFX offsets against a cue sheet (2/2, 0 false alarms), caption
  shifts (4/4 found).
- **Treat as "please listen":** music balance, missing words in Tagalog (spelling variants cause false alarms),
  robotic voices (caught the ones it was tuned on, missed new types), loop seam vs bad cut.
- **Not useful yet:** the optional AI listening review gave zero usable findings in all 50 runs. It is off by
  default and can never raise HOLD.

Full numbers and method: [docs/VALIDATION.md](docs/VALIDATION.md). EARS supports your ears; it doesn't replace them.

## Install

You need **Python 3.10+** and **ffmpeg** (with ffprobe) on your PATH.

```bash
# ffmpeg: Windows: winget install Gyan.FFmpeg | macOS: brew install ffmpeg | Ubuntu: sudo apt install ffmpeg

# Measurements only (fast, small install). Finding your own sound files (find_recording) needs no more than this
pip install "git+https://github.com/kingyuri/ears-audio-qc-mcp"

# + speech, script and caption checks (faster-whisper)
pip install "ears-audio-qc-mcp[whisper] @ git+https://github.com/kingyuri/ears-audio-qc-mcp"

# + music balance and voice-character checks (Demucs; pulls in PyTorch, about 2 GB)
pip install "ears-audio-qc-mcp[full] @ git+https://github.com/kingyuri/ears-audio-qc-mcp"
```

```bash
# + listening: name sounds, find any sound, compare voices (PyTorch; models download on first use, about 2.1 GB)
pip install "ears-audio-qc-mcp[listen] @ git+https://github.com/kingyuri/ears-audio-qc-mcp"
```

Use a virtual environment (`python -m venv .venv`). The first Whisper run downloads the model you pick (medium is
about 1.5 GB). Then check what can run:

```bash
ears check
```

## Connect it to your MCP client

The server command is `ears-audio-qc-mcp` (stdio). If your client can't find it, use the full path of the command
inside your virtual environment (for example `C:\\tools\\ears\\.venv\\Scripts\\ears-audio-qc-mcp.exe` on Windows).

**Claude Code**

```bash
claude mcp add ears -- ears-audio-qc-mcp
```

**Claude Desktop**: add this to `claude_desktop_config.json` (Settings > Developer > Edit Config), then restart:

```json
{
  "mcpServers": {
    "ears": {
      "command": "ears-audio-qc-mcp",
      "env": { "EARS_WHISPER_MODEL": "medium" }
    }
  }
}
```

**Cursor**: the same block in `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global).

More examples, including Windows paths and limiting EARS to certain folders: [examples/](examples/).

Then just ask, for example:

> Check the audio of `D:\Shorts\ep12\final.mp4` against `script.txt` and `final.srt`. If only fixable issues come
> up, fix them on a copy and check again.

## Tools

| Tool | What it does | Writes files? |
|---|---|---|
| `check_setup` | What can run on this machine, and what to install for the rest | no |
| `list_profiles` | Built-in and custom QC profiles with their settings | no |
| `measure_audio` | Fast model-free check: loudness, true peak, clipping, silences, jumps, ending | no |
| `analyze_media` | Full QC with progress updates; writes the report package | report folder only |
| `listen_to_media` | What is heard and when, the words, who is talking, and how well each line can be heard | no |
| `find_sound` | When any sound you describe happens | no |
| `find_recording` | Where your own sound file is in the video, and whether it comes through there | no |
| `checklist_check` | Is every sound and line the video needs heard clearly, covered or missing, with a fix | no |
| `before_after_check` | Two versions of one video: what got better, what got worse | no |
| `compare_voices` | Is it the same voice, and does it stay steady | no |
| `read_report` | Summary, full JSON or Markdown of an earlier report, plus available fixes | no |
| `apply_fixes` | Applies the report's auto-fixes to a new versioned copy | new copies only |

Details and arguments: [docs/TOOLS.md](docs/TOOLS.md).

## Profiles

| Profile | For | Notes |
|---|---|---|
| `narrated` (default) | Voice-over / narration over music | English Whisper; missing script words can HOLD |
| `narrated_tl` | Tagalog / Taglish narration | Whisper forced to Tagalog, Filipino function words ignored, missing words go to review |
| `music_sfx` | No narration: music, action, SFX | Never penalises missing speech; SFX density, payoff, loop seams allowed |

Add your own (podcast clips at -16 LUFS, Spanish narration, stricter captions...) with a small JSON file:
[docs/CONFIGURATION.md](docs/CONFIGURATION.md#custom-profiles).

## What a run writes

By default next to your file, in `<name>_ears/`:

```
audio_qc.json          every finding, measurement and setting (machine-readable)
audio_qc_report.md     the full timestamped report
review_summary.md      one-page verdict
transcript.json        Whisper words with timings (when Whisper ran)
audio_metrics.json     raw measurements
status.txt             one word: PASS / AUTO_FIX / HUMAN_REVIEW / HOLD
ears_log.txt           what ran and how long it took
work/                  extracted original audio, model-ready copies, segments, stems
fixes/vN/              only after apply_fixes: fixed copy + fix_log.json
```

## Command line

```bash
ears measure final.mp4
ears analyze final.mp4 --profile narrated --script script.txt --captions final.srt
ears analyze sfx_short.mp4 --profile music_sfx --cues final.cues.json
ears fix final_ears/audio_qc.json --only normalize_loudness,shift_captions
```

Exit codes make it easy to drop into a render pipeline: 0 = PASS or AUTO_FIX, 2 = HUMAN_REVIEW, 3 = HOLD, 1 = error.

## Safety and privacy

- Everything runs on your machine. Your audio is never uploaded by the local checks and listening (model files
  are downloaded once on first use).
- It never publishes, uploads or deletes anything, and never modifies your input files.
- Set `EARS_ALLOWED_DIRS` to restrict which folders the server may read and write.
- MCP clients see tool annotations: the read-only tools are marked read-only, and `apply_fixes` is marked as
  writing (non-destructive).

## Configuration

All optional, via environment variables: `EARS_WHISPER_MODEL`, `EARS_WHISPER_DEVICE`, `EARS_WORKER_PYTHON` (reuse
another venv's Whisper/Demucs), `EARS_ALLOWED_DIRS`, `EARS_PROFILES_FILE`, `EARS_FFMPEG`, and the AI-review settings.
See [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Support EARS

EARS is free and always will be. If it saves you a re-upload or catches a bad mix before your audience does, you can
support its development through [GitHub Sponsors](https://github.com/sponsors/kingyuri). It helps me keep improving it.

## Contributing

Issues and pull requests are welcome, especially new validated profiles and better voice-quality detection. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

EARS stands on [FFmpeg](https://ffmpeg.org), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) /
OpenAI Whisper, [Demucs](https://github.com/facebookresearch/demucs) (htdemucs),
[PE-A-Frame](https://huggingface.co/facebook/pe-a-frame-small) by Meta (Apache-2.0), the
[Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) by MIT (BSD-3-Clause),
[WeSpeaker ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) voice prints (CC-BY-4.0),
[llama.cpp](https://github.com/ggml-org/llama.cpp) for the optional AI review, and the
[Model Context Protocol Python SDK](https://github.com/modelcontextprotocol/python-sdk). Their licences apply to
those components.

## License

[MIT](LICENSE) © 2026 Yves Penesa
