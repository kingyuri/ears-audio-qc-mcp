"""Command line: ``ears check | profiles | measure | listen | find | same-voice | analyze | fix``.

    ears analyze video.mp4 --profile narrated --script script.txt --captions video.srt
    ears measure video.mp4
    ears fix video_ears/audio_qc.json [--only normalize_loudness,shift_captions]

Exit codes: 0 = PASS or AUTO_FIX, 2 = HUMAN_REVIEW, 3 = HOLD, 1 = error. Use --exit-zero to always return 0.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, autofix, listen, pipeline, profiles, setup_check, voices

EXIT = {"PASS": 0, "AUTO_FIX": 0, "HUMAN_REVIEW": 2, "HOLD": 3}


def _print(obj):
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ears", description="EARS local audio QC for short-form video.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="show what can run on this machine")
    p = sub.add_parser("profiles", help="list QC profiles")
    p.add_argument("--profiles-file")

    p = sub.add_parser("measure", help="fast model-free measurement")
    p.add_argument("media")
    p.add_argument("--profile", default="narrated")
    p.add_argument("--profiles-file")
    p.add_argument("--exit-zero", action="store_true")

    p = sub.add_parser("listen", help="what is heard and when, the words, and who is talking")
    p.add_argument("media")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--under-speech", action="store_true", help="take the talking out first (slower)")
    p.add_argument("--voice", action="append", default=[], metavar="NAME=FILE", help="a voice you know; repeat for more")
    p.add_argument("--lang")
    p.add_argument("--whisper-model")
    p.add_argument("--no-whisper", action="store_true")
    p.add_argument("--json", action="store_true", help="print everything instead of the short answer")

    p = sub.add_parser("find", help='when does a sound happen: ears find video.mp4 "a knock on a door" "a dog barking"')
    p.add_argument("media")
    p.add_argument("sounds", nargs="+")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--under-speech", action="store_true", help="take the talking out first")

    p = sub.add_parser("same-voice", help="are these recordings the same voice")
    p.add_argument("recordings", nargs="+")

    p = sub.add_parser("analyze", help="full QC with report package")
    p.add_argument("media")
    p.add_argument("--profile", default="narrated")
    p.add_argument("--script")
    p.add_argument("--captions")
    p.add_argument("--cues")
    p.add_argument("--out")
    p.add_argument("--lang")
    p.add_argument("--whisper-model")
    p.add_argument("--no-whisper", action="store_true")
    p.add_argument("--no-demucs", action="store_true")
    p.add_argument("--ai-review", action="store_true", help="experimental; needs EARS_AI_URL or EARS_LLAMA_SERVER")
    p.add_argument("--profiles-file")
    p.add_argument("--json", action="store_true", help="print the brief JSON instead of the summary")
    p.add_argument("--exit-zero", action="store_true")

    p = sub.add_parser("fix", help="apply auto-fixes to a new versioned copy")
    p.add_argument("report", help="audio_qc.json or its folder")
    p.add_argument("--only", help="comma-separated fix names")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            _print(setup_check.check())
            return 0
        if a.cmd == "profiles":
            _print(profiles.list_all(a.profiles_file))
            return 0
        if a.cmd == "measure":
            r = pipeline.measure_only(a.media, a.profile, a.profiles_file)
            _print(r)
            return 0 if a.exit_zero else EXIT[r["status"]]
        if a.cmd == "listen":
            r = listen.listen(a.media, start=a.start, end=a.end, use_whisper=not a.no_whisper, language=a.lang,
                              under_speech=a.under_speech, whisper_model=a.whisper_model,
                              known_voices=dict(v.split("=", 1) for v in a.voice) or None)
            if a.json:
                _print(r)
                return 0
            print(r["summary"])
            rows = [(e["start"], f"[{e['sure']}] {e['sound']}" + (f" (or {', '.join(e['or'])})" if e["or"] else ""))
                    for e in r["heard"]]
            rows += [(k["start"], f"{k.get('speaker') or k.get('voice', '?')}: {k['text']}") for k in r["lines"]]
            for at, text in sorted(rows):
                print(f"{int(at // 60):3d}:{at % 60:04.1f}  {text}")
            for note in r["skipped"]:
                print("Skipped:", note)
            return 0
        if a.cmd == "find":
            _print(listen.find_sound(a.media, a.sounds, start=a.start, end=a.end, under_speech=a.under_speech))
            return 0
        if a.cmd == "same-voice":
            _print(voices.compare(a.recordings))
            return 0
        if a.cmd == "analyze":
            r = pipeline.analyze(a.media, profile=a.profile, script=a.script, captions=a.captions, cues=a.cues,
                                 output_dir=a.out, language=a.lang, whisper_model=a.whisper_model,
                                 use_whisper=not a.no_whisper, use_demucs=not a.no_demucs,
                                 use_ai_review=a.ai_review, profiles_file=a.profiles_file)
            b = pipeline.brief(r)
            if a.json:
                _print(b)
            else:
                from pathlib import Path
                summary = Path(b["summary_md"])
                print(summary.read_text(encoding="utf-8") if summary.exists() else b)
                print(f"Report: {b['report_md']}")
            return 0 if a.exit_zero else EXIT[r["status"]]
        if a.cmd == "fix":
            _print(autofix.apply(a.report, set(a.only.split(",")) if a.only else None))
            return 0
    except Exception as e:
        print(f"ears: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
