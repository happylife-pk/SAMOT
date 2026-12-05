"""Decode the first video and audio streams using their presentation timestamps."""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image


def command(name):
    executable = shutil.which(name)
    if not executable:
        raise RuntimeError(f"Install FFmpeg and put {name} on PATH.")
    return executable


def decode(video, directory, features=None, audio_weights=None):
    from .audio import encode_audio

    source = str(Path(video).resolve(strict=True))
    probe = [command("ffprobe"), "-v", "error", "-show_streams", "-of", "json", source]
    streams = json.loads(subprocess.check_output(probe))["streams"]
    visual = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if visual is None:
        raise ValueError("No video stream was found.")
    ffmpeg = [command("ffmpeg"), "-nostdin", "-v", "error", "-i", source]
    subprocess.run(
        ffmpeg
        + [
            "-map",
            f"0:{visual['index']}",
            "-vf",
            "setpts=PTS-STARTPTS,fps=1:start_time=0:round=up",
            "-threads",
            "1",
            str(directory / "%09d.png"),
        ],
        check=True,
    )
    files = sorted(directory.glob("*.png"))
    if not files:
        raise ValueError("The video contains no decodable frames.")
    with Image.open(files[0]) as frame:
        width, height = frame.size
    if features is not None:
        audio = np.load(features, allow_pickle=False)
    else:
        stream = next((s for s in streams if s["codec_type"] == "audio"), None)
        # AVIS training audio was 44.1 kHz stereo PCM_24. scipy.io.wavfile
        # left-aligns its 24 bits in int32; the original extractor divides by 32768.
        rate = 44100
        if stream:
            data = subprocess.check_output(
                ffmpeg
                + [
                    "-map",
                    f"0:{stream['index']}",
                    "-ac",
                    "2",
                    "-ar",
                    str(rate),
                    "-f",
                    "s32le",
                    "pipe:1",
                ]
            )
            stereo = np.frombuffer(data, dtype="<i4").reshape(-1, 2)
            wave = (stereo & np.int32(-256)).mean(axis=1) / 32768.0
            offset = round(
                (float(stream.get("start_time", 0)) - float(visual.get("start_time", 0))) * rate
            )
            wave = np.pad(wave, (offset, 0)) if offset > 0 else wave[-offset:]
        else:
            wave = np.zeros(0, dtype=np.float64)
        audio = encode_audio(wave, rate, len(files), audio_weights)
    if audio.shape != (len(files), 128) or not np.isfinite(audio).all():
        raise ValueError(
            f"Expected {len(files)} finite 128-dimensional audio features, got {audio.shape}."
        )
    return dict(
        video_id=1,
        length=len(files),
        file_names=[str(p) for p in files],
        audio=audio,
        height=height,
        width=width,
    )
