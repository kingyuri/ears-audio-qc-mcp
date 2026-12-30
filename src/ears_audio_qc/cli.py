"""Command line: ``ears check | profiles | measure | listen | find | match | checklist | compare | same-voice | analyze
| fix``.

    ears analyze video.mp4 --profile narrated --script script.txt --captions video.srt
    ears measure video.mp4
    ears checklist video.mp4 --sound "a door creak@12.5" --line "Please close the door@20-22" --track voice=voice.wav
    ears match video.mp4 hen.wav click.wav --at 13.6 --track voice=voice.wav --track sfx=sfx.wav
    ears compare old.mp4 new.mp4
    ears fix video_ears/audio_qc.json [--only normalize_loudness,shift_captions]

Exit codes: 0 = PASS or AUTO_FIX, 2 = HUMAN_REVIEW, 3 = HOLD, 1 = error. Use --exit-zero to always return 0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import __version__, autofix, checklist, config, listen, match, pipeline, profiles, setup_check, voices

EXIT = {"PASS": 0, "AUTO_FIX": 0, "HUMAN_REVIEW": 2, "HOLD": 3}


def _print(obj):
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def _pairs(rows) -> dict | None:
    """["voice=a.wav", "music=b.wav"] -> {"voice": "a.wav", "music": "b.wav"}."""
    bad = [r for r in rows if "=" not in r]
    if bad:
        raise ValueError(f"write it as NAME=FILE, not {bad[0]!r}")
    return dict(r.split("=", 1) for r in rows) or None


def _json_list(path, key: str) -> list:
    got = json.loads(Path(config.safe_path(path, kind="any")).read_text(encoding="utf-8-sig"))
    return got[key] if isinstance(got, dict) else got


def needs_from(a) -> list:
    """--needs FILE.json, --sound "a door creak@12.5" (several times: "@3,8.5"; a stretch: "@30-32"),
    --line "Please close the door@20-22" and --recording "hen.wav@13.6" -> the list of needs for the checklist."""
    out = []
    if a.needs:
        out += _json_list(a.needs, "needs")
    for kind, rows in (("sound", a.sound), ("line", a.line), ("recording", getattr(a, "recording", []))):
        for row in rows:
            text, _, when = row.rpartition("@")
            if not text.strip() or not re.fullmatch(r"\s*\d[\d.,\s-]*", when):
                out.append({kind: row})
            elif "-" in when:
                start, _, stop = when.partition("-")
                out.append({kind: text.strip(), "at": float(start), "until": float(stop)})
            else:
                out.append({kind: text.strip(), "at": [float(v) for v in when.split(",") if v.strip()]})
    return out


def _needs_args(p):
    p.add_argument("--sound", action="append", default=[], metavar='"TEXT@SECONDS"',
                   help='a sound the video needs, with its time if you know it: "a door creak@12.5"; repeat for more')
    p.add_argument("--line", action="append", default=[], metavar='"WORDS@START-END"',
                   help='a spoken line the video needs: "Please close the door@20-22"; repeat for more')
    p.add_argument("--recording", action="append", default=[], metavar='"FILE@SECONDS"',
                   help='a sound file you put into the video, looked for as that exact recording: "hen.wav@13.6"; repeat '
                        'for more (for one that went in at another pitch, or only a piece of it, use --needs with '
                        '"pitch" or "part")')
    p.add_argument("--needs", metavar="FILE.json",
                   help='a JSON list: [{"sound": "...", "at": 12.5}, {"line": "..."}, {"recording": "hen.wav", "pitch": -2}]')
    p.add_argument("--lang")
    p.add_argument("--whisper-model")
    p.add_argument("--json", action="store_true", help="print everything instead of the short answer")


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
    p.add_argument("--track", action="append", default=[], metavar="NAME=FILE",
                   help="a separate track of this file: voice=..., music=..., sfx=...; repeat for more")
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

    p = sub.add_parser("match", help="find your own sound files in a video: ears match video.mp4 hen.wav click.wav")
    p.add_argument("media")
    p.add_argument("recordings", nargs="*", help="the sound files you put into the video")
    p.add_argument("--pitch", action="append", type=float, default=[], metavar="SEMITONES",
                   help="the recordings went in this much higher (or lower: --pitch=-2); repeat to try more than one")
    p.add_argument("--at", action="append", type=float, default=[], metavar="SECONDS",
                   help="a time a recording should be at; repeat for more. The whole video is searched either way")
    p.add_argument("--part", nargs=2, type=float, metavar=("FROM", "TO"),
                   help="only this piece of the file went into the video, in seconds of the file: --part 0.7 1.0")
    p.add_argument("--recordings", dest="recordings_file", metavar="FILE.json",
                   help='a JSON list, each with its own pitch and times: [{"recording": "hen.wav", "pitch": -2, "at": 13.6}]')
    p.add_argument("--track", action="append", default=[], metavar="NAME=FILE",
                   help="a separate track of the same video (voice=, music=, sfx=...): finds more, and measures what covers it")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--json", action="store_true", help="print everything instead of the short answer")

    p = sub.add_parser("checklist", help="is every sound and line the video needs really audible")
    p.add_argument("media")
    p.add_argument("--track", action="append", default=[], metavar="NAME=FILE",
                   help="a separate track of this file: voice=..., music=..., sfx=...; repeat for more")
    _needs_args(p)

    p = sub.add_parser("compare", help="two versions of one video: what got better, what got worse")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--track-before", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--track-after", action="append", default=[], metavar="NAME=FILE")
    _needs_args(p)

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
                              known_voices=_pairs(a.voice), tracks=_pairs(a.track))
            if a.json:
                _print(r)
                return 0
            print(r["summary"])
            rows = [(e["start"], f"[{e['sure']}] {e['sound']}" + (f" (or {', '.join(e['or'])})" if e["or"] else ""))
                    for e in r["heard"]]
            rows += [(k["start"], f"{k.get('speaker') or k.get('voice', '?')}: {k['text']}"
                      + (f"   <-- {k['hearing'].upper()}" if k.get("hearing", "clear") != "clear" else ""))
                     for k in r["lines"]]
            for at, text in sorted(rows):
                print(f"{int(at // 60):3d}:{at % 60:04.1f}  {text}")
            for note in r["skipped"]:
                print("Skipped:", note)
            return 0
        if a.cmd == "find":
            _print(listen.find_sound(a.media, a.sounds, start=a.start, end=a.end, under_speech=a.under_speech))
            return 0
        if a.cmd == "match":
            asked = _json_list(a.recordings_file, "recordings") if a.recordings_file else []
            asked += [{"recording": f, **({"pitch": a.pitch} if a.pitch else {}), **({"at": a.at} if a.at else {}),
                       **({"part": a.part} if a.part else {})} for f in a.recordings]
            r = match.find(a.media, asked, start=a.start, end=a.end, tracks=_pairs(a.track))
            if a.json:
                _print(r)
                return 0
            for row in r["results"]:
                print(row["answer"])
            for note in r["skipped"]:
                print("Skipped:", note)
            return 0
        if a.cmd == "checklist":
            r = checklist.check(a.media, needs_from(a), tracks=_pairs(a.track), language=a.lang,
                                whisper_model=a.whisper_model)
            if a.json:
                _print(r)
                return 0
            print(r["summary"])
            for i in r["items"]:
                at = "" if i["at"] is None else f" at {listen.clock(i['at'])}"
                print(f"[{i['status']}] \"{i['what']}\"{at}" + (f": {i['why']}" if i.get("why") else "")
                      + (f"\n      fix: {i['fix']}" if i.get("fix") else ""))
            for note in r["skipped"]:
                print("Skipped:", note)
            return 0
        if a.cmd == "compare":
            r = checklist.compare(a.before, a.after, needs=needs_from(a) or None, tracks_before=_pairs(a.track_before),
                                  tracks_after=_pairs(a.track_after), language=a.lang, whisper_model=a.whisper_model)
            if a.json:
                _print(r)
                return 0
            print({"better": "The after version is better.", "worse": "The after version is worse.",
                   "mixed": "Some things got better and some got worse.",
                   "same": "Nothing that EARS can hear got better or worse."}[r["verdict"]])
            for title, key in (("Better", "better"), ("Worse", "worse"), ("Still a problem", "still_a_problem"),
                               ("Also changed", "changed"), ("What the separate tracks add", "tracks_say")):
                if r[key]:
                    print(f"{title}:")
                    for row in r[key]:
                        print("  -", row)
            for note in r["skipped"]:
                print("Skipped:", note)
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
