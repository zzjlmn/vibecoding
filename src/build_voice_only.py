#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只保留克隆人声：按时间轴拼旁白，不加任何氛围/音乐"""
import json, os, wave
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
FF = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"

T = json.load(open(os.path.join(ROOT, "work/timings.json")))
n = int((T["total"] + 1.0) * SR)
out = np.zeros(n, np.float32)
for ln in T["lines"]:
    p = os.path.join(ROOT, "work/clone48_%02d.wav" % ln["i"])
    with wave.open(p) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    s = int(ln["start"] * SR)
    out[s:s + len(x)] += x[: n - s]

# 首尾极轻的淡入淡出，避免爆音
a = int(0.02 * SR); b = int(1.2 * SR)
out[:a] *= np.linspace(0, 1, a) ** 1.5
out[-b:] *= np.linspace(1, 0, b) ** 1.5
out = np.clip(out, -0.98, 0.98)
path = os.path.join(ROOT, "out/voice_only_raw.wav")
with wave.open(path, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((out * 32767).astype(np.int16).tobytes())

os.system(f'"{FF}" -y -hide_banner -loglevel error -i "{path}" '
          f'-af "loudnorm=I=-16:TP=-1.5:LRA=7" -ar {SR} '
          f'"{os.path.join(ROOT, "out/audio_voice_only.wav")}"')
print("voice-only track:", round(len(out) / SR, 2), "s")
