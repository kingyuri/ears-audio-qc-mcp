# Security

EARS runs locally. It reads the media, script, caption and cue files you point it at, runs ffmpeg and (optionally)
Whisper, Demucs and a local LLM server, and writes reports and fixed copies next to your files. It never uploads,
publishes or deletes anything.

When you expose it to an AI assistant through MCP, the assistant can ask it to read any file your user account can
read and to write report folders. To limit that, set `EARS_ALLOWED_DIRS` to the folders that hold your media.

If you find a security problem, please open a GitHub issue without exploit details and ask for a private contact,
or use GitHub's private vulnerability reporting if it is enabled for the repository.
