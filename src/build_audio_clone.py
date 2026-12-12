#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""雾 · 声音设计 v2：旁白全部换成参考音色的本地克隆（F5-TTS），氛围床仍取自参考音频"""
import json, os, subprocess, wave
import numpy as np

import build_audio as B

SR = B.SR
ROOT = B.ROOT
OUT = B.OUT
WORK = B.WORK
FF = B.FF

INTRO = 1.30
GAPS = [1.05, 1.35, 0.95, 1.05, 0.95, 1.05, 1.25]
OUTRO = 4.8


def load_line(i):
    p = os.path.join(WORK, "clone", "line%02d.wav" % i)
    dst = os.path.join(WORK, "clone48_%02d.wav" % i)
    tmp = os.path.join(WORK, "clone_tmp_%02d.wav" % i)
    B.run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i", p,
           "-ac", "1", "-ar", str(SR), tmp])
    raw = B.read_wav(tmp)
    # 按参考音色的语速（约 4.6 字/秒）放慢，最多放慢到 0.78 倍
    chars = len([c for c in B.LINES[i - 1] if c not in "，。、；：—— "])
    target = max(chars / 5.2, 0.6)
    factor = min(1.0, max(0.78, len(raw) / SR / target))
    af = "atempo=%.4f" % factor if abs(factor - 1.0) > 0.01 else "anull"
    B.run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i", tmp,
           "-af", af, "-ac", "1", "-ar", str(SR), dst])
    print("line %d atempo %.3f" % (i, factor))
    x = B.read_wav(dst)
    x = B.trim_silence(x, SR, thresh_db=-44, pad=0.06)
    # 轻度去低频 + 轻微去齿音
    x = x - np.convolve(x, np.ones(9) / 9, mode="same") * 0.0  # 占位，保持数组可写
    hp = np.convolve(x, np.array([1, -0.985], np.float32), mode="same")
    x = x - hp * 0.35
    x = B.fade(x, SR, fi=0.02, fo=0.10)
    rms = np.sqrt((x ** 2).mean()) + 1e-9
    x = x / rms * 0.10  # 统一到 -20 dBFS
    x = np.clip(x, -0.98, 0.98)
    B.write_wav(dst, x, SR)
    return x


def main():
    B.run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i",
           os.path.join(ROOT, "音频资源/银河小浣熊_音频.mp3"),
           "-ac", "1", "-ar", str(SR), os.path.join(WORK, "ref48k.wav")])

    voices, durs = [], []
    for i in range(1, 9):
        x = load_line(i)
        voices.append(x)
        durs.append(len(x) / SR)

    starts, t = [], INTRO
    for i, d in enumerate(durs):
        starts.append(round(t, 3))
        t += d + (GAPS[i] if i < len(GAPS) else 0)
    total = round(t + OUTRO, 3)

    timing = {"total": total, "fps": 30, "lines": [
        {"i": i + 1, "text": B.LINES[i], "start": starts[i],
         "end": round(starts[i] + durs[i], 3), "dur": round(durs[i], 3)}
        for i in range(8)]}
    with open(os.path.join(WORK, "timings.json"), "w") as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)
    print(json.dumps(timing, ensure_ascii=False, indent=1))

    n = int(total * SR) + SR // 2
    voice = np.zeros(n, np.float32)
    for i, x in enumerate(voices):
        s = int(starts[i] * SR)
        voice[s:s + len(x)] += x
    voice = B.reverb(voice, wet=0.12, decay=0.48)

    t = np.arange(n) / SR
    pad = np.zeros(n, np.float32)
    src = B.pad_from_reference(total + 3)
    pad[:len(src)] += src[:n]

    drone = (0.20 * np.sin(2 * np.pi * 36.71 * t)
             + 0.12 * np.sin(2 * np.pi * 73.42 * t + 0.4)
             + 0.07 * np.sin(2 * np.pi * 110.0 * t + 1.1)
             + 0.05 * np.sin(2 * np.pi * 146.83 * t + 2.0))
    drone *= 0.55 + 0.45 * np.sin(2 * np.pi * t / total * 0.8)
    air = B.pink_noise(n) * 0.035
    air *= np.clip(np.sin(np.pi * t / total), 0, 1) ** 0.7

    drops = np.zeros(n, np.float32)
    rng = np.random.default_rng(21)
    for k in range(26):
        tt = rng.uniform(1.0, total - 2.0)
        s = int(tt * SR)
        L = int(rng.uniform(0.18, 0.5) * SR)
        if s + L >= n:
            continue
        ss = np.arange(L) / SR
        f0 = rng.choice([1174.7, 1568.0, 1760.0, 2349.3, 2637.0]) * rng.uniform(0.99, 1.01)
        env = np.exp(-ss / rng.uniform(0.05, 0.12))
        tone = np.sin(2 * np.pi * f0 * ss * (1 + 0.02 * np.exp(-ss * 30))) * env
        drops[s:s + L] += 0.05 * tone.astype(np.float32)

    bed = pad * 0.55 + drone.astype(np.float32) * 0.5 + air + drops
    env_len = int(0.04 * SR)
    vpow = np.sqrt(np.convolve(voice ** 2, np.ones(env_len, np.float32) / env_len, "same"))
    duck = 1.0 - 0.55 * np.clip(vpow / (vpow.max() + 1e-9) * 3.2, 0, 1)
    k = int(0.25 * SR)
    duck = np.convolve(duck, np.ones(k, np.float32) / k, "same")
    bed *= duck

    mix = voice * 1.12 + bed * 0.50
    fo = int(2.4 * SR)
    mix[-fo:] *= np.linspace(1, 0, fo) ** 1.6
    mix = np.tanh(mix * 1.02) * 0.92
    mix /= max(1e-9, np.abs(mix).max()) / 0.95
    B.write_wav(os.path.join(OUT, "audio_mix_v2_raw.wav"), mix)
    B.run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i",
           os.path.join(OUT, "audio_mix_v2_raw.wav"),
           "-af", "loudnorm=I=-14:TP=-1.2:LRA=9", "-ar", str(SR),
           os.path.join(OUT, "audio_mix_v2.wav")])
    print("audio v2 done", total)


if __name__ == "__main__":
    main()
