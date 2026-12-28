# Configuration

Everything is optional. Set these as environment variables in your shell or in the `env` block of your MCP client
configuration.

## General

| Variable | Default | |
|---|---|---|
| `EARS_ALLOWED_DIRS` | unset (any path) | Folders the server may read and write, separated by `;` on Windows and `:` elsewhere. Recommended for MCP use. |
| `EARS_PROFILES_FILE` | unset | JSON file of custom profiles, loaded by every tool. |
| `EARS_FFMPEG` / `EARS_FFPROBE` | `ffmpeg` / `ffprobe` | Full paths if they are not on PATH. |

## Whisper and Demucs

| Variable | Default | |
|---|---|---|
| `EARS_WHISPER_MODEL` | `medium` | `small` is about 3x faster with slightly lower accuracy. EARS was validated with `medium`. |
| `EARS_WHISPER_DEVICE` | `cpu` | `cuda` for an NVIDIA GPU (needs the CUDA/cuDNN libraries faster-whisper expects). |
| `EARS_WHISPER_COMPUTE_TYPE` | `int8` | e.g. `float16` on GPU. |
| `EARS_WORKER_PYTHON` | the server's Python | Python used for Whisper and Demucs jobs. Point it at another virtual environment that already has `faster-whisper` and/or `demucs` (and their cached models) to avoid installing them twice. |

Whisper and Demucs run in a separate process for each job, so their memory is released after every run.

## Listening

| Variable | Default | |
|---|---|---|
| `EARS_LISTEN_PYTHON` | `EARS_WORKER_PYTHON` | Python with `torch` and `transformers` 5.21 or newer |
| `EARS_LISTEN_DEVICE` | `auto` | `cuda` or `cpu`. With an NVIDIA GPU it needs about 3 GB. |
| `EARS_SOUND_MODEL` | `facebook/pe-a-frame-small` | Model name or a folder on disk. 1.8 GB, Apache-2.0. |
| `EARS_SPEAKER_MODEL` | downloads WeSpeaker ResNet34 | Path to the `.onnx` file. 27 MB, CC-BY-4.0. |

The sound tagger is `MIT/ast-finetuned-audioset-10-10-0.4593` (about 330 MB). Models are downloaded from Hugging Face the
first time and used offline after that. Your audio never leaves the computer.

## Experimental AI listening review

Off unless configured and requested (`use_ai_review: true` / `--ai-review`). Any OpenAI-compatible chat endpoint
that accepts `input_audio` content works. It was validated with llama.cpp's `llama-server`, Gemma 4 E4B (Q4_0 GGUF)
and its BF16 `mmproj` projector, which used about 4.6 GB of VRAM.

| Variable | |
|---|---|
| `EARS_AI_URL` | URL of an already-running server, e.g. `http://127.0.0.1:8080` |
| `EARS_LLAMA_SERVER` | Path to `llama-server` (EARS starts it per run and stops it afterwards) |
| `EARS_AI_MODEL` / `EARS_AI_MMPROJ` | Paths to the GGUF model and its audio projector |
| `EARS_AI_PORT` | Port for the spawned server (default 8737) |
| `EARS_AI_MODEL_NAME` | Optional `model` field for servers that need one |
| `EARS_AI_MIN_FREE_VRAM_MB` | Skip the review if less GPU memory is free (default 8192; NVIDIA only) |
| `EARS_AI_VRAM_WAIT_S` | Seconds to wait for free GPU memory before skipping (default 0) |

AI_INFERRED findings can never raise HOLD. In validation the review added no usable findings, so treat it as an
experiment.

## Custom profiles

Create a JSON file and point `EARS_PROFILES_FILE` (or the `profiles_file` argument) at it. Each profile can start
from a built-in `base` and override any setting:

```json
{
  "podcast_clip": {
    "base": "narrated",
    "description": "Podcast clips for Shorts",
    "lufs_target": -16.0,
    "caption_tolerance_s": 0.25
  },
  "narrated_es": {
    "base": "narrated",
    "description": "Spanish narration",
    "language": "es",
    "stopwords": ["el", "la", "los", "las", "de", "y", "que", "en", "un", "una", "a"],
    "missing_words_can_hold": false
  }
}
```

| Setting | Default | |
|---|---|---|
| `expects_narration` | true | false = no-speech content, never penalised |
| `language` | none (auto) | Whisper language code |
| `lufs_target` / `lufs_tol` | -14.0 / 2.0 | integrated loudness target and tolerance |
| `true_peak_max_dbtp` | -1.0 | |
| `silence_db` / `silence_min_s` | -50 / 0.7 | what counts as a silence gap |
| `caption_tolerance_s` | 0.2 | median caption offset that triggers a shift. Some caption styles run 0.2 s early on purpose; 0.25 may suit them (untested on held-out data) |
| `voice_over_music_min_db` | 8.0 | wanted voice level over the music bed |
| `missing_words_can_hold` | true | false = missing script words raise HUMAN_REVIEW instead of HOLD |
| `stopwords` | English function words | words ignored when judging missing/extra words |
| `sfx_checks` | false | SFX density and buildup/payoff checks |
| `allow_loop_seam` | true | treat a loud ending at the start level as an intended loop |
| `ai_focus` | narration focus | what the AI review is told to listen for |
