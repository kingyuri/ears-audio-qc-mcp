# Contributing

Thanks for helping. EARS is maintained by one person in spare time, so small, focused pull requests are easiest to
review.

## Set up

```bash
git clone https://github.com/kingyuri/ears-audio-qc-mcp
cd ears-audio-qc-mcp
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

You need ffmpeg on PATH. The tests generate their own audio and video, so they need no media files and no models.

## Ground rules

- **Measured beats inferred.** A new check should be measurable (ffmpeg, numpy, alignment). Anything from a model
  is labelled AI_INFERRED and must never raise HOLD.
- **Never touch the input.** Fixes write new versioned copies only and never regenerate speech.
- **Show the numbers.** If you change a threshold or add a check, say what it was tested on: how many samples,
  found / false alarms. Please don't commit copyrighted media; describe it or share a script that generates it.
- **Stdout belongs to MCP.** Server code must log to stderr, never print to stdout.

## Good first contributions

- Validated profiles for other languages (stop words, caption tolerance).
- Better robotic-voice detection (the current pitch check misses new robot types).
- Faster onset detection (vectorised spectral flux).
- Short demo GIFs or videos for the README.

## Reporting a bug

Include `ears check` output, the command or tool call, and the `ears_log.txt` from the report folder. Remove any
private paths you don't want to share.
