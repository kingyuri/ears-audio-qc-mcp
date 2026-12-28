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

from . import __version__, autofix, listen, pipeline, profiles, setup_check, voices

INSTRUCTIONS = """EARS checks the audio of a video or audio file and reports PASS, AUTO_FIX, HUMAN_REVIEW or HOLD.
Every finding is labelled MEASURED (ffmpeg/numpy/Whisper alignment) or AI_INFERRED, with a confidence and timestamps.
listen_to_media answers "what do you hear": it names the sounds, when they happen, the words and who says them.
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


def _relay(ctx: Context):
    def relay(step, total, message):
        try:
            anyio.from_thread.run(lambda: ctx.report_progress(step, total, message=message))
        except Exception:
            pass
    return relay


@mcp.tool(title="Listen: what is heard, and when", annotations=READ_ONLY)
async def listen_to_media(
    media_path: str,
    ctx: Context,
    start: Optional[float] = None,
    end: Optional[float] = None,
    use_whisper: bool = True,
    under_speech: bool = False,
    known_voices: Optional[dict[str, str]] = None,
    language: Optional[str] = None,
    whisper_model: Optional[str] = None,
) -> dict[str, Any]:
    """Listen to a video or audio file and tell what is heard and when: knocks, doors, footsteps, rain, thunder,
    dishes, animals, music, laughter and so on, plus every spoken line with its words, its pitch and whether a child,
    a woman or a man says it. Start from "summary". Writes nothing.

    Every sound is AI_INFERRED: "clear", "likely" or "maybe", with other names it could be in "or". Say how sure it is
    when you report. A missing name does not prove a sound is absent. It cannot judge whether a voice is good, spooky
    or right for a character: leave that to the user.

    Args:
        media_path: absolute path to the video or audio file.
        start: optional second to start from.
        end: optional second to stop at.
        use_whisper: also write down the words and label who speaks each line.
        under_speech: take the talking out first (Demucs) to hear sounds hidden under it. Finds a few more, but adds about
            20 seconds per minute of video. Try it when a sound you expect is missing.
        known_voices: optional {"Name": "absolute path of a clean recording of that voice"} to name who says each line
            and to flag lines that do not sound like the usual voice.
        language: Whisper language code, e.g. "en" or "tl".
        whisper_model: e.g. "small" (faster) or "medium" (default).
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: listen.listen(
            media_path, start=start, end=end, use_whisper=use_whisper, under_speech=under_speech, language=language,
            whisper_model=whisper_model, known_voices=known_voices, progress=_relay(ctx)))}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Find any sound you describe", annotations=READ_ONLY)
async def find_sound(media_path: str, sounds: list[str], start: Optional[float] = None, end: Optional[float] = None,
                     under_speech: bool = False) -> dict[str, Any]:
    """Find when any sound described in plain words happens in a video or audio file. Not limited to a list: "a spoon
    stirring a cup", "a dog barking far away", "someone zipping a bag". Use it to check that a sound effect is really
    audible, to find a moment for a cut, or to place a missing effect. Writes nothing.

    Every hit is AI_INFERRED: "clear", "likely" or "maybe". When nothing is found, "best_moment" is the closest place.

    Args:
        media_path: absolute path to the video or audio file.
        sounds: 1 to 50 short English descriptions of a sound (source, action, material).
        start: optional second to start from.
        end: optional second to stop at.
        under_speech: take the talking out first (Demucs) to hear sounds hidden under it. Finds more, but is slower.
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: listen.find_sound(
            media_path, sounds, start=start, end=end, under_speech=under_speech))}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Is it the same voice?", annotations=READ_ONLY)
async def compare_voices(recordings: list[str]) -> dict[str, Any]:
    """Check that a voice stays the same. For each recording: is it steady, or does it drift from line to line (common
    with AI voices)? For every pair: "same", "unsure" or "different". Use it to keep a narrator or a character
    consistent inside a video and from video to video. Give recordings of one person talking alone, 10 seconds or more,
    without music. It measures likeness only: it does not identify a person or judge the voice. Writes nothing.

    Args:
        recordings: absolute paths of 1 or more audio or video files.
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(voices.compare, recordings), "label": "AI_INFERRED"}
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
