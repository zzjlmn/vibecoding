#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16:9 横屏版渲染：暗色电影感信息可视化 + 双语字幕（音频沿用 v3 纯人声）"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wide_utils import (ROOT, W, H, LW, LH, Ctx, compose, tracked, tracked_reveal)
import scenes_wide as S

FF = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
OUT = os.path.join(ROOT, "out")
WORK = os.path.join(ROOT, "work")

with open(os.path.join(WORK, "timings.json")) as f:
    TIMING = json.load(f)
FPS = TIMING["fps"]
TOTAL = TIMING["total"]
LINES = TIMING["lines"]

EN = [
    "Fog is a cloud that has settled on the ground.",
    "The air has always held invisible water vapor.",
    "After dusk the ground cools, and the air above it follows.",
    "Cooled to the dew point, vapor condenses into tiny droplets.",
    "Airborne dust gives them a place to settle.",
    "Billions of droplets hang in the air and softly wrap the land.",
    "Below one kilometer of visibility, we call it fog.",
    "Fog is no mystery — just a cloud that has come down for a while.",
]

BOUNDARIES = []


class Subtitle:
    def __init__(self, ctx):
        self.ctx = ctx

    def draw(self, pil, t):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        drawn = False
        for i, ln in enumerate(LINES):
            a = float(np.clip((t - ln["start"] + 0.12) / 0.30, 0, 1)) * \
                float(np.clip((ln["end"] + 0.42 - t) / 0.40, 0, 1))
            if a <= 0.01:
                continue
            drawn = True
            dy = (1 - a) * 6
            tracked_reveal(d, (150, 966 + dy), ln["text"], self.ctx.fonts["sans_m"],
                           (234, 240, 236), 1.5, "l", t, ln["start"] - 0.12, a,
                           per=0.028, fade=0.20, rise=4.0)
            d.text((150, 1006 + dy), EN[i], font=self.ctx.fonts["italic"],
                   fill=(146, 168, 170, int(210 * a)))
            # 左侧细线 + 序号
            d.line([(120, 940), (120, 1014)], fill=(120, 200, 205, int(60 * a)), width=1)
            d.text((126, 1004), "%02d" % (i + 1), font=self.ctx.fonts["mono_xs"],
                   fill=(110, 150, 154, int(90 * a)))
        if not drawn:
            return pil
        arr = np.array(pil, np.float32) / 255.0
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        scrim = np.clip((y - 0.80) / 0.20, 0, 1) ** 1.8 * 0.55
        arr = arr * (1 - scrim)
        return compose(arr, layer)


def post(img, ctx, t):
    img = np.clip(img, 0, 1)
    img = cv2.GaussianBlur(img, (0, 0), 0.4)
    b = np.clip(img - 0.55, 0, None)
    img = np.clip(img + cv2.GaussianBlur(b, (0, 0), 12) * 0.6, 0, 1)
    # 转场光扫
    for bnd in BOUNDARIES:
        if abs(t - bnd) < 1.1:
            p = (t - (bnd - 1.1)) / 2.2
            img = S.light_sweep(img, p, 62, 0.16, np.array([0.75, 0.9, 0.92], np.float32), 0.045)
    big = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big * 1.22 + 0.004, 0, 1)
    big = 1 - (1 - big) ** 1.10
    g = ctx.grain[int(t * FPS) % len(ctx.grain)]
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    big = big + g[..., None] * 0.012
    v = cv2.resize(ctx.vig[..., 0], (W, H), interpolation=cv2.INTER_LINEAR)
    big = big * v[..., None]
    lum = big @ np.array([0.299, 0.587, 0.114], np.float32)
    big = big + (lum[..., None] - big) * 0.02
    return np.clip(big, 0, 1)


def scene_weight(sc, t):
    if t < sc.start or t > sc.end:
        return 0.0
    fin = np.clip((t - sc.start) / 0.7, 0, 1)
    fout = np.clip((sc.end - t) / 0.7, 0, 1)
    return float(np.minimum(fin, fout) ** 0.9)


class Film:
    def __init__(self):
        self.ctx = Ctx()
        self.scenes = [S.S1(), S.S2(self.ctx), S.S3(self.ctx), S.S4(self.ctx), S.S5(self.ctx),
                       S.S6(self.ctx), S.S7(self.ctx), S.S8(self.ctx)]
        L = LINES
        for k, sc in enumerate(self.scenes):
            sc.start = 0.0 if k == 0 else max(0.0, L[k]["start"] - 0.45)
            sc.end = (L[k + 1]["start"] + 0.30) if k < len(self.scenes) - 1 else TOTAL + 2.0
        self.scenes[-1].card_at = (L[-1]["end"] + 0.90) - self.scenes[-1].start
        BOUNDARIES[:] = [sc.end - 0.35 for sc in self.scenes[:-1]]
        self.sub = Subtitle(self.ctx)

    def frame(self, t):
        ws = []
        for sc in self.scenes:
            w = scene_weight(sc, t)
            if w > 0:
                ws.append((sc, w))
        tot = sum(w for _, w in ws) or 1.0
        acc = np.zeros((LH, LW, 3), np.float32)
        for sc, w in ws:
            acc += sc.render(self.ctx, t, t - sc.start) * (w / tot)
        z = 1.0 + 0.030 * (t / TOTAL)
        M = np.array([[z, 0, LW / 2 * (1 - z)], [0, z, LH / 2 * (1 - z)]], np.float32)
        acc = cv2.warpAffine(acc, M, (LW, LH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = post(acc, self.ctx, t)
        pil = Image.fromarray((img * 255).astype(np.uint8))
        for sc, w in ws:
            if w > 0.02:
                base = np.array(pil, np.float32) / 255.0
                out = sc.text(base, self.ctx, t, t - sc.start, alpha=w / tot)
                if isinstance(out, np.ndarray):
                    out = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
                pil = out
        pil = self.sub.draw(pil, t)
        arr = np.array(pil, np.float32)
        fade = min(1.0, t / 0.8) * min(1.0, max(0.0, (TOTAL - t) / 1.6))
        return (arr * fade).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--audio", default=os.path.join(OUT, "audio_voice_v3.wav"))
    args = ap.parse_args()
    film = Film()
    if args.stills:
        for ts in args.stills.split(","):
            t = float(ts)
            t0 = time.time()
            fr = film.frame(t)
            p = os.path.join(WORK, "wide_%05.2f.png" % t)
            Image.fromarray(fr).save(p)
            print("still", p, "%.0f ms" % ((time.time() - t0) * 1000), flush=True)
    if args.video:
        n = int(TOTAL * FPS)
        cmd = [FF, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-",
               "-i", args.audio,
               "-c:v", "libx264", "-preset", "slow", "-crf", "18",
               "-pix_fmt", "yuv420p", "-profile:v", "high",
               "-c:a", "aac", "-b:a", "192k", "-shortest",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(n):
            proc.stdin.write(film.frame(i / FPS).tobytes())
            if i % 30 == 0:
                el = time.time() - t0
                print(f"frame {i}/{n}  {el:.1f}s  eta {el / max(1, i) * (n - i):.0f}s", flush=True)
        proc.stdin.close()
        proc.wait()
        print("done", args.video)


if __name__ == "__main__":
    main()
