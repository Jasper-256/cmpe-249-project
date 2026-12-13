"""Optional rebuild of the bundled English voice. Needs Kokoro, soundfile and FFmpeg."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

ROOT = Path(__file__).parent / "src"
RATE = 24000
SECONDS = 118


def create_voice():
    torch.set_num_threads(5)
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
    track = np.zeros(SECONDS * RATE)
    last = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (start, line) in enumerate(json.loads((ROOT / "narration.json").read_text())):
            raw = np.concatenate(
                [r.audio.numpy() for r in pipe(line, voice="af_heart", speed=0.975)]
            )
            audible = np.flatnonzero(abs(raw) > 0.002)
            x = raw[max(0, audible[0] - 1600) : audible[-1] + 3300].copy()
            clip = Path(tmp) / "clip.wav"
            sf.write(clip, x, RATE, subtype="FLOAT")
            stats = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostats",
                    "-i",
                    str(clip),
                    "-af",
                    "ebur128",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stderr
            loudness = float(re.findall(r"I:\s*([-\d.]+) LUFS", stats)[-1])
            x *= 10 ** ((-17.0 - loudness) / 20)
            fade = np.linspace(0, 1, 240)
            x[:240] *= fade
            x[-240:] *= fade[::-1]
            a = round(start * RATE)
            b = a + len(x)
            if a - last < 0.18 * RATE or b > len(track) - 0.3 * RATE:
                raise ValueError(
                    f"Adjust timing for cue {i + 1}: {a / RATE:.2f} to {b / RATE:.2f} seconds"
                )
            print(f"{i + 1:02d}  {start:.2f} to {b / RATE:.2f}", flush=True)
            track[a:b] = x
            last = b
        sf.write(clip, track, RATE, subtype="FLOAT")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(clip),
                "-af",
                "highpass=f=65,alimiter=limit=0.79:attack=5:release=75:level=0:latency=1",
                "-ar",
                str(RATE),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "96k",
                str(ROOT / "tour.mp3"),
            ],
            check=True,
        )


if __name__ == "__main__":
    create_voice()
