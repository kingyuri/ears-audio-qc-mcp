"""EARS MCP server (stdio). Run with ``ears-audio-qc-mcp`` or ``python -m ears_audio_qc``.

Nothing is printed to stdout except MCP protocol messages; logs go to stderr and to the report folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal, Optional

import anyio
import anyio.from_thread
import anyio.to_thread

try:  # MCP Python SDK v2
    from mcp.server import MCPServer as _Server
    from mcp.server.mcpserver import Context
except ImportError:  # MCP Python SDK v1
    from mcp.server.fastmcp import Context
    from mcp.server.fastmcp import FastMCP as _Server
from mcp.types import ToolAnnotations

from . import __version__, autofix, pipeline, profiles, setup_check

INSTRUCTIONS = """EARS checks the audio of a video or audio file and reports PASS, AUTO_FIX, HUMAN_REVIEW or HOLD.
Every finding is labelled MEASURED (ffmpeg/numpy/Whisper alignment) or AI_INFERRED, with a confidence and timestamps.
Workflow: check_setup once; measure_audio for a fast loudness/clipping/silence check; analyze_media for the full QC
(add script_path, captions_path or cues_path when available); apply_fixes only after the user agrees, and only when
the status is AUTO_FIX or fixable items exist; then run analyze_media on the fixed copy. Fixes always write new
versioned copies and never touch the original. Report HOLD and HUMAN_REVIEW items to the user plainly; EARS never
publishes or deletes anything. Paths must be absolute paths on the machine running this server."""

mcp = _Server("ears-audio-qc", instructions=INSTRUCTIONS)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITES_REPORT = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITES_COPIES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def _err(e: Exception) -> dict[str, Any]:
    return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@mcp.tool(title="Check EARS setup", annotations=READ_ONLY)
async def check_setup() -> dict[str, Any]:
    """Show which EARS checks can run on this machine (ffmpeg, Whisper, Demucs, optional AI review) and what to
    install for the missing ones. Call this first if a check is skipped or fails."""
    return await anyio.to_thread.run_sync(setup_check.check)


@mcp.tool(title="List QC profiles", annotations=READ_ONLY)
async def list_profiles(profiles_file: Optional[str] = None) -> dict[str, Any]:
    """List the QC profiles (built-in: narrated, narrated_tl, music_sfx) and their settings: loudness target,
    whether narration is expected, language, caption tolerance and so on.

    Args:
        profiles_file: optional absolute path to a JSON file of custom profiles.
    """
    try:
        return {"ok": True, "profiles": profiles.list_all(profiles_file)}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Quick audio measurement", annotations=READ_ONLY)
async def measure_audio(media_path: str, profile: str = "narrated",
                        profiles_file: Optional[str] = None) -> dict[str, Any]:
    """Fast, model-free check of a video or audio file (seconds): integrated loudness (LUFS), true peak,
    clipping, silences, sudden level jumps and abrupt endings, judged against the profile. Writes nothing.

    Args:
        media_path: absolute path to a video (mp4, mov, mkv...) or audio file (wav, mp3, m4a...).
        profile: QC profile name (see list_profiles). Default "narrated".
        profiles_file: optional absolute path to a JSON file of custom profiles.
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(pipeline.measure_only, media_path, profile, profiles_file)}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Full audio QC", annotations=WRITES_REPORT)
async def analyze_media(
    media_path: str,
    ctx: Context,
    profile: str = "narrated",
    script_path: Optional[str] = None,
    captions_path: Optional[str] = None,
    cues_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    language: Optional[str] = None,
    whisper_model: Optional[str] = None,
    use_whisper: bool = True,
    use_demucs: bool = True,
    use_ai_review: bool = False,
    profiles_file: Optional[str] = None,
) -> dict[str, Any]:
    """Run the full EARS audio QC on a video or audio file and write a report package. Takes about 1x to 2x the
    media length on a CPU (Whisper and Demucs are the slow parts).

    Checks: loudness and true peak, clipping, silences, level jumps, abrupt ending, speech presence and Whisper
    confidence, script vs spoken words (missing/extra/wrong), caption timing vs spoken words, voice-over-music
    balance and robotic/distorted voice (Demucs stems), SFX timing vs a cue sheet, audio hits vs visual cuts.

    Args:
        media_path: absolute path to the video or audio file.
        profile: "narrated" (default), "narrated_tl" (Tagalog/Taglish), "music_sfx" (no narration), or custom.
        script_path: optional script (.txt or .md) of the exact narration, to find missing or wrong words.
        captions_path: optional captions (.srt, .vtt or .json). Found automatically if <media>.srt sits beside it.
        cues_path: optional SFX cue sheet JSON {"cues": [{"t": 1.25, "name": "hit"}]}. Auto: <media>.cues.json.
        output_dir: where to write the report. Default: "<media folder>/<media name>_ears/".
        language: Whisper language code override, e.g. "en", "tl", "es".
        whisper_model: e.g. "small" (faster) or "medium" (default, validated).
        use_whisper: run Whisper (needed for speech, script and caption checks).
        use_demucs: run Demucs voice/music separation (needed for balance and voice-character checks).
        use_ai_review: experimental local audio-LLM review; needs EARS_AI_URL or EARS_LLAMA_SERVER configured.
        profiles_file: optional absolute path to a JSON file of custom profiles.
    """
    def relay(step, total, message):
        try:
            anyio.from_thread.run(lambda: ctx.report_progress(step, total, message=message))
        except Exception:
            pass

    def log(line):
        print(line, file=sys.stderr, flush=True)

    try:
        rep = await anyio.to_thread.run_sync(lambda: pipeline.analyze(
            media_path, profile=profile, script=script_path, captions=captions_path, cues=cues_path,
            output_dir=output_dir, language=language, whisper_model=whisper_model, use_whisper=use_whisper,
            use_demucs=use_demucs, use_ai_review=use_ai_review, profiles_file=profiles_file,
            log=log, progress=relay))
        return {"ok": True, **pipeline.brief(rep)}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Read an EARS report", annotations=READ_ONLY)
async def read_report(report_path: str, detail: Literal["summary", "full", "markdown"] = "summary") -> dict[str, Any]:
    """Read a report written by analyze_media.

    Args:
        report_path: absolute path to audio_qc.json, or to the report folder.
        detail: "summary" (status and main findings), "full" (all JSON, transcript excluded) or "markdown"
            (the human-readable report text).
    """
    from . import config
    try:
        p = config.safe_path(report_path, kind="any")
        if p.is_dir():
            p = p / "audio_qc.json"
        rep = json.loads(Path(p).read_text(encoding="utf-8"))
        if detail == "markdown":
            md = p.parent / "audio_qc_report.md"
            return {"ok": True, "markdown": md.read_text(encoding="utf-8") if md.exists() else ""}
        if detail == "full":
            return {"ok": True, "report": rep, "available_fixes": autofix.available_fixes(rep)}
        return {"ok": True, **pipeline.brief(rep, max_findings=40), "available_fixes": autofix.available_fixes(rep)}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Apply safe auto-fixes to a copy", annotations=WRITES_COPIES)
async def apply_fixes(report_path: str, fixes: Optional[list[str]] = None) -> dict[str, Any]:
    """Apply the report's auto-fixes to a NEW copy in <report folder>/fixes/vN/ (never overwrites the original or
    an earlier version; never regenerates narration). Ask the user before calling this.

    Args:
        report_path: absolute path to audio_qc.json, or to the report folder.
        fixes: optional subset of fix names to apply: fix_silence, duck_music, retime_audio, smooth_ending,
            normalize_loudness, shift_captions, retime_cues. Default: every fix the report lists.
    """
    try:
        log = await anyio.to_thread.run_sync(lambda: autofix.apply(report_path, set(fixes) if fixes else None))
        return {"ok": True, **log}
    except Exception as e:
        return _err(e)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--version", "-V"):
        print(__version__)
        return
    mcp.run()


if __name__ == "__main__":
    main()
