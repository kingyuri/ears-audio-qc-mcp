# Examples

| File | What it is |
|---|---|
| `claude_desktop_config.windows.json` | Claude Desktop on Windows with full paths and folder limits |
| `claude_desktop_config.macos.json` | Claude Desktop on macOS |
| `cursor_mcp.json` | Cursor (`.cursor/mcp.json`) |
| `profiles.json` | Custom profiles: podcast clips, Spanish narration, music-only loops |
| `episode.cues.json` | SFX cue sheet format (put it beside the video as `<name>.cues.json`) |
| `needs.json` | What a video needs, for the checklist check: `ears checklist video.mp4 --needs needs.json`. The last three entries come with the sound file that was put into the video (paths are read from where you run the command); the very last one says which piece of its file went in (`part`) |
| `render_hook.py` | Running EARS after every render and acting on the status |

Claude Desktop config file locations: Windows `%APPDATA%\Claude\claude_desktop_config.json`,
macOS `~/Library/Application Support/Claude/claude_desktop_config.json`. Restart Claude Desktop after editing.
