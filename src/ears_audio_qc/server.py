"""EARS MCP server (stdio). Run with ``ears-audio-qc-mcp`` or ``python -m ears_audio_qc``.

Nothing is printed to stdout except MCP protocol messages; logs go to stderr and to the report folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal, Optional, Union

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

from . import __version__, autofix, checklist, listen, match, pipeline, profiles, setup_check, voices

INSTRUCTIONS = """EARS checks the audio of a video or audio file and reports PASS, AUTO_FIX, HUMAN_REVIEW or HOLD.
Every finding is labelled MEASURED (ffmpeg/numpy/Whisper alignment) or AI_INFERRED, with a confidence and timestamps.
listen_to_media answers "what do you hear": it names the sounds, when they happen, the words and who says them, and
rates every spoken line "clear", "hard to hear" or "buried" (read "warnings" first).
checklist_check answers "is everything this video needs really audible": for each sound and line you list it says
heard clearly, there but covered, missing and so on, with a plain fix. before_after_check compares two versions.
find_recording answers "is this sound file of mine in the video, and when": it looks for the exact recording, so
it finds short sounds under talking or music that listening cannot name. When the user has the sound files they
used, prefer it (or a "recording" in checklist_check) over find_sound.
Give the separate tracks (voice, music, sfx) to those tools when the user has them: only tracks can prove that
something is covered or missing.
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
    tracks: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Listen to a video or audio file and tell what is heard and when: knocks, doors, footsteps, rain, thunder,
    dishes, animals, music, laughter and so on, plus every spoken line with its words, its pitch and whether a child,
    a woman or a man says it. Start from "summary", then "warnings". Writes nothing.

    Every spoken line is rated in "hearing": "clear", "hard to hear" or "buried", with "why" (how much quieter it is
    than the other lines, and how much music or effects cover it) and a plain "fix". "warnings" lists the lines that
    are not clear: report them even when the words were written down correctly. The words are the same whatever part
    of the file you ask for.

    Every sound is AI_INFERRED: "clear", "likely" or "maybe", with other names it could be in "or". A sound EARS
    cannot name with confidence is called "unknown sound" (its guesses are in "could_be") instead of a wrong name. A
    line too short to tell a child from a woman or a man says "too short to tell" unless known_voices settles it. Say
    how sure it is when you report. A missing name does not prove a sound is absent. It cannot judge whether a voice
    is good, spooky or right for a character: leave that to the user.

    Args:
        media_path: absolute path to the video or audio file.
        start: optional second to start from.
        end: optional second to stop at.
        use_whisper: also write down the words and label who speaks each line.
        under_speech: take the talking out first (Demucs) to hear sounds hidden under it, to estimate how much covers
            each line, and to read each voice's pitch without the music. Adds about 20 seconds per minute of video.
        known_voices: optional {"Name": "absolute path of a clean recording of that voice"} to name who says each line,
            to settle child, woman or man for short lines, and to flag lines that do not sound like the usual voice.
        language: Whisper language code, e.g. "en" or "tl".
        whisper_model: e.g. "small" (faster) or "medium" (default).
        tracks: optional separate tracks of this same file, {"voice": path, "music": path, "sfx": path, ...}. "voice"
            is the talking alone. With them, how much covers each line is measured exactly instead of estimated.
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: listen.listen(
            media_path, start=start, end=end, use_whisper=use_whisper, under_speech=under_speech, language=language,
            whisper_model=whisper_model, known_voices=known_voices, tracks=tracks, progress=_relay(ctx)))}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Find any sound you describe", annotations=READ_ONLY)
async def find_sound(media_path: str, sounds: list[str], start: Optional[float] = None, end: Optional[float] = None,
                     under_speech: bool = False) -> dict[str, Any]:
    """Find when any sound described in plain words happens in a video or audio file. Not limited to a list: "a spoon
    stirring a cup", "a dog barking far away", "someone zipping a bag". Use it to check that a sound effect is really
    audible, to find a moment for a cut, or to place a missing effect. Writes nothing.

    Read "answer" first: one plain sentence per sound. "found" is true only when "times" has a moment that is "clear"
    or "likely". Weak or doubtful moments are in "maybe_times", with the sounds they fit better in "sounds_more_like"
    (another wording of the same sound is never held against a match). When nothing is found, "best_moment" is the
    closest place. Every hit is AI_INFERRED. To learn whether a sound that is not found is covered or missing, use
    checklist_check with the separate tracks.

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


@mcp.tool(title="Find your own recording in a video", annotations=READ_ONLY)
async def find_recording(
    media_path: str,
    recordings: list[Union[str, dict[str, Any]]],
    ctx: Context,
    start: Optional[float] = None,
    end: Optional[float] = None,
    tracks: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Look for the user's own sound files in a finished video: the exact recording of a click, a cluck or a door that
    was put into it. For each one EARS says where it is, to a few thousandths of a second, and whether it comes
    through there or is covered. Read each result's "answer" first. Writes nothing.

    This is MEASURED, not a model's guess: the video is compared with the recording wave by wave, so a short sound
    under talking or music is found where find_sound cannot name it. Use it when the user has the sound files they
    used; use find_sound when they only have a description.

    Each result has "found", "times" and "moments": "at", "until", "pitch", "likeness" (0 to 1), "matched" (the share
    of the recording that was found), "status", "why" and "fix". The statuses: "there, loud enough" / "there" (it is
    in the video, but the video alone cannot show how well it comes through: pass the tracks) / "there but covered".
    Judged from the video alone, "there but covered" is an estimate.

    "Not found" does not prove a sound is missing. A recording that went in at another pitch or speed than given,
    backwards, stretched, or under heavy echo is not found. When only a piece of a longer file went into the video
    (one footstep out of a walk), give that piece as "part": a small piece is often not found from the whole file.
    Short clicks and low thumps look like other sounds, so
    EARS asks more proof for them ("look_alike": true) and can miss one that is there. A steady note or hum looks
    like any other sound of its pitch: EARS does not call that a find, and lists the place in "same_pitch".

    Args:
        media_path: absolute path to the video or audio file.
        recordings: 1 to 60 recordings. Each is an absolute path, or {"recording": path, "pitch": the semitones the
            recording was shifted by in the video (a number, or a list of up to 8 to try; 0 when left out), "at": the
            second or seconds it should be at (optional: the whole file is searched either way, and "not_found_at"
            lists the times with no find), "part": [from, to] in seconds of the file when only that piece of it went
            into the video, "name": what to call it}.
        start: optional second to start from.
        end: optional second to stop at.
        tracks: optional separate tracks of this same file, {"voice": path, "music": path, "sfx": path, ...}. With them
            the recording is also looked for in every track, more is found, and "covered" is measured and names what
            covers it.
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: match.find(
            media_path, recordings, start=start, end=end, tracks=tracks, progress=_relay(ctx)))}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Checklist: is everything the video needs audible?", annotations=READ_ONLY)
async def checklist_check(
    media_path: str,
    needs: list[dict[str, Any]],
    ctx: Context,
    tracks: Optional[dict[str, str]] = None,
    language: Optional[str] = None,
    whisper_model: Optional[str] = None,
) -> dict[str, Any]:
    """Check that every sound and spoken line a video needs can really be heard. You list what it needs, with the
    times if you know them; for each one EARS answers with a "status", the reason in "why" and a plain "fix"
    ("raise this line about 6 dB", "lower the music here", "use a clearer recording"). Start from "summary". Writes
    nothing.

    The statuses: "heard clearly" (EARS hears it in the film) / "there, loud enough" (measured: the tracks show it
    stands over the rest, or the user's own recording stands clear in the film) / "there" (the user's recording is in
    the film, but the film alone cannot show how well it comes through) / "there but covered" (music, effects or
    talking are louder there) / "there but quiet" (a line much quieter than the other lines) / "there but unclear"
    (something is there, but EARS cannot make out the words or tell if it is that sound) / "missing" (the tracks show
    nothing sounds there, or nobody says the line) / "not heard" (EARS did not hear it and cannot tell missing from
    covered).

    Only the separate tracks can prove "covered" or "missing", so pass them when the user has them. A sound that is
    asked with a time is checked much more reliably than one without. When the user has the sound file they put into
    the video, add it as "recording": EARS then looks for that exact file (measured, and it finds short sounds under
    talking that listening cannot name). EARS cannot tell if a sound or a line is good.

    Args:
        media_path: absolute path to the video or audio file.
        needs: what the video needs, at most 200 entries. A sound: {"sound": "a door creak", "at": 12.5} ("at" may be
            a list of times; "until" may give the end). A sound with its own file: {"sound": "a hen clucks",
            "recording": absolute path, "pitch": semitones it was shifted in the video (0 when left out), "part":
            [from, to] in seconds of the file when only that piece of it went in, "at": 13.6}; "sound" may be left
            out then. A spoken line: {"line": "Please close the door", "at": 20, "until": 22}.
            "at" and "until" are seconds and may be left out.
        tracks: optional separate tracks of this same file, {"voice": path, "music": path, "sfx": path, ...}. "voice"
            is the talking alone; give at least one more.
        language: Whisper language code, e.g. "en" or "tl".
        whisper_model: e.g. "small" (faster) or "medium" (default).
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: checklist.check(
            media_path, needs, tracks=tracks, language=language, whisper_model=whisper_model, progress=_relay(ctx)))}
    except Exception as e:
        return _err(e)


@mcp.tool(title="Before and after: what got better, what got worse", annotations=READ_ONLY)
async def before_after_check(
    before_path: str,
    after_path: str,
    ctx: Context,
    needs: Optional[list[dict[str, Any]]] = None,
    tracks_before: Optional[dict[str, str]] = None,
    tracks_after: Optional[dict[str, str]] = None,
    language: Optional[str] = None,
    whisper_model: Optional[str] = None,
) -> dict[str, Any]:
    """Compare two versions of one video by ear: which spoken lines and needed sounds got "better", which got "worse",
    and what is "still_a_problem". Also lists words heard in only one version, sounds EARS newly hears or no longer
    hears, and a change in overall loudness. Start from "summary" and "verdict". Writes nothing.

    Both versions are judged the same way. When only one comes with separate tracks, better and worse are judged from
    the two films alone and what the tracks add is listed apart in "tracks_say". It compares what can be heard, not
    whether the new version is nicer.

    Args:
        before_path: absolute path to the earlier version.
        after_path: absolute path to the later version.
        needs: optional list of needed sounds and lines, as in checklist_check: each one is checked in both versions.
        tracks_before: optional separate tracks of the earlier version, {"voice": path, "music": path, ...}.
        tracks_after: optional separate tracks of the later version.
        language: Whisper language code, e.g. "en" or "tl".
        whisper_model: e.g. "small" (faster) or "medium" (default).
    """
    try:
        return {"ok": True, **await anyio.to_thread.run_sync(lambda: checklist.compare(
            before_path, after_path, needs=needs, tracks_before=tracks_before, tracks_after=tracks_after,
            language=language, whisper_model=whisper_model, progress=_relay(ctx)))}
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
