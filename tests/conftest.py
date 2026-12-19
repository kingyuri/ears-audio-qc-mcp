"""Synthetic test media: every file is generated here, so the repo ships no audio or video."""
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

SR = 48000

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not on PATH")


def music_bed(dur=8.0, level=0.12, seed=0):
    """A busy, music-like bed: chords + soft noise + gentle tremolo (so loudness is stable, no silences)."""
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * t) for f in (220, 277.18, 329.63, 440)) / 4
    x = x * (0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t))
    x += 0.05 * np.random.default_rng(seed).standard_normal(len(t))
    x = x / np.max(np.abs(x)) * level
    fade = int(0.4 * SR)
    x[-fade:] *= np.linspace(1, 0, fade) ** 2  # natural ending
    return np.stack([x, x], axis=1).astype(np.float32)


def write(path, x):
    sf.write(path, x, SR, subtype="FLOAT")
    return str(path)


def set_lufs(path_in, path_out, lufs):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path_in, "-af",
                    f"loudnorm=I={lufs}:TP=-2:LRA=11", "-ar", str(SR), "-c:a", "pcm_f32le", path_out], check=True)
    return str(path_out)


def to_video(wav, mp4):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=180x320:r=25",
                    "-i", wav, "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", mp4], check=True)
    return str(mp4)


@pytest.fixture
def clean_wav(tmp_path):
    raw = write(tmp_path / "raw.wav", music_bed())
    return set_lufs(raw, tmp_path / "clean.wav", -14)


@pytest.fixture
def quiet_wav(tmp_path):
    raw = write(tmp_path / "raw.wav", music_bed())
    return set_lufs(raw, tmp_path / "quiet.wav", -24)


@pytest.fixture
def gap_wav(tmp_path):
    x = music_bed(10)
    x[int(4 * SR):int(5.5 * SR)] = 0.0  # 1.5 s accidental silence
    raw = write(tmp_path / "raw.wav", x)
    return set_lufs(raw, tmp_path / "gap.wav", -14)


@pytest.fixture
def clipped_wav(tmp_path):
    x = music_bed() * 12.0
    x = np.clip(x, -1.0, 1.0)
    return write(tmp_path / "clipped.wav", x)


@pytest.fixture
def abrupt_wav(tmp_path):
    x = music_bed(6)
    x = np.concatenate([x[: int(5.2 * SR)], x[int(2 * SR):int(2.5 * SR)]])  # cut mid-sound, no fade
    raw = write(tmp_path / "raw.wav", x)
    return set_lufs(raw, tmp_path / "abrupt.wav", -14)
