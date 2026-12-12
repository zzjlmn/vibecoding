#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""渲染：场景编排 + 后期 + 字幕 + ffmpeg 编码"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fogviz import (ROOT, W, H, LW, LH, Ctx, overlay_rgba, draw_tracked,
                    FONT_SANS, FONT_SERIF, TEXT_COL)
import scenes as S

FF = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
OUT = os.path.join(ROOT, "out")
WORK = os.path.join(ROOT, "work")

with open(os.path.join(WORK, "timings.json")) as f:
    TIMING = json.load(f)
FPS = TIMING["fps"]
TOTAL = TIMING["total"]
LINES = TIMING["lines"]


def wrap_cn(text, max_chars):
    # 按标点优先断行，保持整句平衡
    if len(text) <= max_chars:
        return [text]
    best = None
    for i in range(6, len(text) - 3):
        cut = text[:i]
        if cut[-1] in "，。、；：——":
            score = abs(i - len(text) / 2)
            if best is None or score < best[0]:
                best = (score, i)
    i = best[1] if best else len(text) // 2
    return [text[:i], text[i:]]


class Subtitle:
    def __init__(self, ctx):
        self.items = []
        self.font = ctx.fonts["sans_m"]
        for ln in LINES:
            parts = wrap_cn(ln["text"], 19)
            self.items.append({**ln, "parts": parts})

    def draw(self, img_pil, t):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        drawn = False
        for it in self.items:
            a = float(np.clip((t - it["start"] + 0.10) / 0.35, 0, 1)) * \
                float(np.clip((it["end"] + 0.30 - t) / 0.45, 0, 1))
            if a <= 0.01:
                continue
            drawn = True
            dy = (1 - a) * 10
            n = len(it["parts"])
            base_y = 1602 if n == 1 else 1552
            for k, part in enumerate(it["parts"]):
                draw_tracked(d, (W / 2, base_y + k * 66 + dy), part, self.font,
                             (233, 241, 237, int(238 * a)), 4.0, "ms")
        if not drawn:
            return img_pil
        # 底部渐变，保证可读
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        scrim = np.clip((y - 0.68) / 0.32, 0, 1) ** 1.6 * 0.42
        arr = np.array(img_pil, np.float32) / 255.0 * (1 - scrim)
        out = overlay_rgba(arr, layer, 1.0)
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def post(img, ctx, t):
    img = np.clip(img, 0, 1)
    # 全局柔光
    b = np.clip(img - 0.58, 0, None)
    img = np.clip(img + cv2.GaussianBlur(b, (0, 0), 13) * 0.5, 0, 1)
    big = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    # 曝光与柔和肩部
    big = np.clip(big * 1.42 + 0.004, 0, 1)
    big = 1 - (1 - big) ** 1.18
    # 胶片颗粒（低分辨率噪声放大，更像胶片）
    g = ctx.grain[int(t * FPS) % len(ctx.grain)][..., 0]
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    big = big + g[..., None] * 0.014
    v = cv2.resize(ctx.vignette[..., 0], (W, H), interpolation=cv2.INTER_LINEAR)
    big = big * v[..., None]
    # 冷暗部、暖高光
    lum = big @ np.array([0.299, 0.587, 0.114], np.float32)
    big = big + (lum[..., None] - big) * 0.03
    return np.clip(big, 0, 1)


def scene_weight(sc, t):
    if t < sc.start or t > sc.end:
        return 0.0
    fin = np.clip((t - sc.start) / 0.75, 0, 1)
    fout = np.clip((sc.end - t) / 0.75, 0, 1)
    return float(np.minimum(fin, fout) ** 0.9)


class Film:
    def __init__(self):
        self.ctx = Ctx()
        self.scenes = [S.S1(), S.S2(self.ctx), S.S3(), S.S4(self.ctx), S.S5(self.ctx),
                       S.S6(self.ctx), S.S7(self.ctx), S.S8(self.ctx)]
        # 场景窗口跟随新的旁白时间轴
        lines = LINES
        for k, sc in enumerate(self.scenes):
            sc.start = 0.0 if k == 0 else max(0.0, lines[k]["start"] - 0.45)
            sc.end = (lines[k + 1]["start"] + 0.30) if k < len(self.scenes) - 1 else TOTAL + 2.0
        self.scenes[-1].card_at = (lines[-1]["end"] + 0.65) - self.scenes[-1].start
        self.sub = Subtitle(self.ctx)

    def frame(self, t):
        acc = np.zeros((LH, LW, 3), np.float32)
        ws = []
        for sc in self.scenes:
            w = scene_weight(sc, t)
            if w > 0:
                ws.append((sc, w))
        tot = sum(w for _, w in ws) or 1.0
        for sc, w in ws:
            acc += sc.render(self.ctx, t, t - sc.start) * (w / tot)
        # 缓慢推近，给画面一点呼吸
        z = 1.0 + 0.045 * (t / TOTAL)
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
        # 整体淡入淡出
        fade = min(1.0, t / 0.8) * min(1.0, max(0.0, (TOTAL - t) / 1.6))
        return (arr * fade).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--range", default="")
    ap.add_argument("--audio", default=os.path.join(OUT, "audio_mix.wav"))
    args = ap.parse_args()
    film = Film()

    if args.stills:
        for ts in args.stills.split(","):
            t = float(ts)
            t0 = time.time()
            fr = film.frame(t)
            p = os.path.join(WORK, "still_%05.2f.png" % t)
            Image.fromarray(fr).save(p)
            print("still", p, "%.0f ms" % ((time.time() - t0) * 1000))

    if args.video:
        out = args.video
        n = int(TOTAL * FPS)
        cmd = [FF, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-",
               "-i", args.audio,
               "-c:v", "libx264", "-preset", "slow", "-crf", "18",
               "-pix_fmt", "yuv420p", "-profile:v", "high",
               "-c:a", "aac", "-b:a", "192k",
               "-shortest", "-movflags", "+faststart", out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(n):
            fr = film.frame(i / FPS)
            proc.stdin.write(fr.tobytes())
            if i % 60 == 0:
                el = time.time() - t0
                print(f"frame {i}/{n}  {el:.1f}s  eta {el / max(1, i) * (n - i):.0f}s", flush=True)
        proc.stdin.close()
        proc.wait()
        print("done", out)


if __name__ == "__main__":
    main()
