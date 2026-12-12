#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯人声轨（可调语速/音高/亮度）
用法:
  python3 src/build_voice.py --rate 1.2 --pitch 1.03 --bright 2.5
以 v2 人声（work/clone48_*.wav）为基准，rate=1.0 即 v2 语速。
"""
import argparse, json, os, subprocess, wave
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
FF = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
WORK = os.path.join(ROOT, "work")
OUT = os.path.join(ROOT, "out")

INTRO = 1.30
GAPS = [1.05, 1.35, 0.95, 1.05, 0.95, 1.05, 1.25]
OUTRO = 5.6

LINES = [
    "雾，是贴在地面上的云。",
    "空气里，其实一直藏着看不见的水汽。",
    "入夜后，地面先冷下来，贴地的那层空气也跟着降温。",
    "冷到露点，水汽就凝成一颗颗微小的水滴。",
    "空中的浮尘，给了它们落脚的地方。",
    "亿万颗小水滴悬在半空，把大地轻轻裹住。",
    "当能见度低于一公里，我们才叫它——雾。",
    "所以雾并不神秘，它只是一朵，暂时落下来的云。",
]


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-1500:])
    return p.stdout


def read_wav(p):
    with wave.open(p) as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


def write_wav(p, x, sr=SR):
    x = np.clip(x, -1, 1)
    with wave.open(p, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def trim(x, sr, thresh_db=-44.0, pad=0.05):
    fl = int(0.01 * sr)
    n = len(x) // fl
    e = np.sqrt((x[: n * fl].reshape(n, fl) ** 2).mean(1))
    db = 20 * np.log10(e + 1e-9)
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return x
    a = max(0, int(idx[0] * fl - pad * sr))
    b = min(len(x), int((idx[-1] + 1) * fl + pad * sr))
    return x[a:b]


def process(i, rate, pitch, bright):
    src = os.path.join(WORK, "clone48_%02d.wav" % i)
    dst = os.path.join(WORK, "voice_v3_%02d.wav" % i)
    tempo = rate / pitch
    af = (f"highpass=f=90,"
          f"asetrate={SR}*{pitch:.4f},aresample={SR},atempo={tempo:.5f},"
          f"equalizer=f=300:t=q:w=1.0:g=-1.0,"
          f"equalizer=f=3200:t=q:w=1.0:g={bright:.2f},"
          f"highshelf=f=8200:g={bright * 0.55:.2f},"
          f"alimiter=limit=0.97")
    run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-af", af,
         "-ac", "1", "-ar", str(SR), dst])
    x, sr = read_wav(dst)
    x = trim(x, sr)
    x = x - np.convolve(x, np.ones(9) / 9, mode="same") * 0.0
    a, b = int(0.02 * sr), int(0.10 * sr)
    x[:a] *= np.linspace(0, 1, a) ** 1.5
    x[-b:] *= np.linspace(1, 0, b) ** 1.5
    x = x / (np.sqrt((x ** 2).mean()) + 1e-9) * 0.10
    x = np.clip(x, -0.98, 0.98)
    write_wav(dst, x, sr)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=1.2, help="相对 v2 语速的倍率，1.2 = 快 20%%")
    ap.add_argument("--pitch", type=float, default=1.03, help="音高倍率，1.03 ≈ 高半个半音")
    ap.add_argument("--bright", type=float, default=2.5, help="3.2kHz 提亮 dB")
    ap.add_argument("--tag", default="v3")
    args = ap.parse_args()

    voices, durs = [], []
    for i in range(1, 9):
        x = process(i, args.rate, args.pitch, args.bright)
        voices.append(x)
        durs.append(len(x) / SR)

    starts, t = [], INTRO
    for i, d in enumerate(durs):
        starts.append(round(t, 3))
        t += d + (GAPS[i] if i < len(GAPS) else 0)
    total = round(t + OUTRO, 3)

    timing = {"total": total, "fps": 30, "rate": args.rate, "pitch": args.pitch,
              "lines": [{"i": i + 1, "text": LINES[i], "start": starts[i],
                         "end": round(starts[i] + durs[i], 3), "dur": round(durs[i], 3)}
                        for i in range(8)]}
    with open(os.path.join(WORK, "timings.json"), "w") as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)

    n = int((total + 1.0) * SR)
    out = np.zeros(n, np.float32)
    for i, x in enumerate(voices):
        s = int(starts[i] * SR)
        out[s:s + len(x)] += x[: n - s]
    fo = int(1.2 * SR)
    out[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    out = np.clip(out, -0.98, 0.98)
    raw = os.path.join(OUT, "voice_only_%s_raw.wav" % args.tag)
    final = os.path.join(OUT, "audio_voice_%s.wav" % args.tag)
    write_wav(raw, out)
    run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i", raw,
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=7", "-ar", str(SR), final])

    print("rate %.2fx pitch %.3f bright %.1fdB  total %.2fs" %
          (args.rate, args.pitch, args.bright, total))
    print("durs", [round(d, 2) for d in durs])
    print(json.dumps(timing, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
