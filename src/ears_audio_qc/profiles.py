"""QC profiles: what a piece of content is expected to sound like, and how strict each check is.

Three built-in profiles cover the content EARS was validated on:

- ``narrated``    spoken narration (English by default; set ``language`` for others) over music/SFX.
- ``narrated_tl`` Tagalog / Taglish narration: Whisper forced to Tagalog, Filipino function words ignored when
                  comparing to the script, and missing script words raise review instead of HOLD (Tagalog
                  spelling differences cause false alarms).
- ``music_sfx``   no narration expected (never penalised): SFX density, cue-sheet sync, buildup and payoff,
                  loop seams allowed.

Custom profiles: a JSON file mapping names to settings. Each entry may set ``"base"`` (a built-in name) and
override any key below. Load with EARS_PROFILES_FILE or the ``profiles_file`` tool argument.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import config

EN_STOP = ("a an the and or but of to in on at for is are was were be it its it's that this so as by with from "
           "uh um oh ah he him his she her they them you i we").split()
TL_STOP = ("ang ng sa na at ay si ni mga ko mo po ba kaya may pa din rin lang naman nga kasi pag kung yung yan "
           "iyan ito niya nila ako ikaw siya tayo kami kayo sila e o").split()

DEFAULTS = {
    "description": "",
    "expects_narration": True,
    "language": None,               # Whisper language code ("en", "tl", ...); None = auto-detect
    "lufs_target": -14.0,           # YouTube / Shorts / Reels playback reference
    "lufs_tol": 2.0,
    "true_peak_max_dbtp": -1.0,
    "silence_db": -50.0,
    "silence_min_s": 0.7,
    "caption_tolerance_s": 0.2,
    "voice_over_music_min_db": 8.0,
    "missing_words_can_hold": True,
    "stopwords": EN_STOP,
    "sfx_checks": False,            # SFX density + buildup/payoff (for music/SFX-driven content)
    "allow_loop_seam": True,
    "ai_focus": "natural narration, clear pronunciation, consistent voice, and dialogue clearly above the music",
}

BUILTIN = {
    "narrated": {
        "description": "Spoken narration over music/SFX (validated on English history Shorts).",
        "language": "en",
    },
    "narrated_tl": {
        "description": "Tagalog / Taglish narration (validated on Filipino explainer Shorts).",
        "language": "tl",
        "stopwords": EN_STOP + TL_STOP,
        "missing_words_can_hold": False,
        "ai_focus": "natural Tagalog and Taglish, correct Filipino pronunciation, conversational delivery, and "
                    "dialogue clearly above the music",
    },
    "music_sfx": {
        "description": "No narration expected: music, action and sound effects (validated on SFX-driven Shorts).",
        "expects_narration": False,
        "sfx_checks": True,
        "ai_focus": "no narration is expected (never a problem); music and action sync, impacts, sound effects, "
                    "buildup and payoff, missing or excessive sound effects",
    },
}


def _resolve(name: str, table: dict) -> dict:
    out = copy.deepcopy(DEFAULTS)
    entry = table[name]
    base = entry.get("base")
    if base:
        if base not in BUILTIN:
            raise ValueError(f"Profile {name!r}: unknown base {base!r}. Built-ins: {', '.join(BUILTIN)}")
        out.update(copy.deepcopy(BUILTIN[base]))
    out.update({k: v for k, v in entry.items() if k != "base"})
    unknown = set(out) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Profile {name!r}: unknown keys {sorted(unknown)}")
    out["name"] = name
    out["stopwords"] = sorted(set(out["stopwords"]))
    return out


def load_table(profiles_file: str | None = None) -> dict:
    table = {k: dict(v) for k, v in BUILTIN.items()}
    path = profiles_file or config.env("EARS_PROFILES_FILE")
    if path:
        p = config.safe_path(path)
        custom = json.loads(Path(p).read_text(encoding="utf-8"))
        if not isinstance(custom, dict):
            raise ValueError("A profiles file must be a JSON object mapping profile names to settings.")
        table.update(custom)
    return table


def get(name: str = "narrated", profiles_file: str | None = None, **overrides) -> dict:
    table = load_table(profiles_file)
    if name not in table:
        raise ValueError(f"Unknown profile {name!r}. Available: {', '.join(table)}")
    prof = _resolve(name, table)
    for k, v in overrides.items():
        if v is not None:
            prof[k] = v
    return prof


def list_all(profiles_file: str | None = None) -> list[dict]:
    table = load_table(profiles_file)
    return [{k: v for k, v in _resolve(n, table).items() if k != "stopwords"} for n in table]
