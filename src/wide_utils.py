#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16:9 暗色电影感信息可视化 —— 底层绘制工具"""
import math
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1920, 1080
LW, LH = 960, 540

F_SERIF = "/System/Library/Fonts/Supplemental/Songti.ttc"
F_SANS = "/System/Library/Fonts/Hiragino Sans GB.ttc"
F_MONO = "/System/Library/Fonts/Menlo.ttc"
F_MATH = "/System/Library/Fonts/Supplemental/STIXTwoText.ttf"
F_ITAL = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"

# 近黑深蓝 + 青蓝细线 + 暖金辉光 + 米白
BG0 = np.array([0.012, 0.017, 0.030], np.float32)
BG1 = np.array([0.020, 0.032, 0.052], np.float32)
CYAN = np.array([0.44, 0.82, 0.92], np.float32)
CYAN_D = np.array([0.20, 0.42, 0.50], np.float32)
GOLD = np.array([0.95, 0.75, 0.47], np.float32)
WHITE = np.array([0.93, 0.94, 0.91], np.float32)
MUTED = np.array([0.52, 0.60, 0.61], np.float32)

TXT_CN = (234, 240, 236)
TXT_EN = (150, 170, 172)
TXT_DIM = (120, 138, 140)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def ease(x):
    x = np.clip(x, 0, 1)
    return 1 - (1 - x) ** 3


def mix(c1, c2, t):
    t = np.asarray(t, np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return c1 * (1 - t) + c2 * t


def tileable_noise(size=512, beta=1.6, seed=0):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((size, size))
    F = np.fft.fft2(white)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    F = F / (f ** beta)
    F[0, 0] = 0
    n = np.real(np.fft.ifft2(F))
    n -= n.min()
    n /= n.max() + 1e-9
    return n.astype(np.float32)


def sample(tex, size, scale=1.0, rot=0.0, tx=0.0, ty=0.0):
    h, w = size
    th, tw = tex.shape
    M = cv2.getRotationMatrix2D((tw / 2, th / 2), rot, scale)
    M[0, 2] += tx + (w - tw) / 2
    M[1, 2] += ty + (h - th) / 2
    return cv2.warpAffine(tex, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_WRAP)


def vgrad(stops, size=None):
    h, w = size or (H, W)
    t = np.linspace(0, 1, h, dtype=np.float32)
    out = np.zeros((h, 3), np.float32)
    for c in range(3):
        ys = [np.float32(col[c]) for _, col in stops]
        out[:, c] = np.interp(t, [p for p, _ in stops], ys)
    return np.ascontiguousarray(np.broadcast_to(out[:, None, :], (h, w, 3)))


def radial_glow(img, cx, cy, r, color, power=2.0):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
    if x0 >= x1 or y0 >= y1:
        return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    g = np.clip(1 - d, 0, 1) ** power
    img[y0:y1, x0:x1] += g[..., None] * color
    return img


def blur(img, k):
    if k <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), k)


def bloom(img, thresh=0.55, strength=0.55, k=13):
    b = np.clip(img - thresh, 0, None)
    return np.clip(img + blur(b, k) * strength, 0, 1)


def splat(xs, ys, amps, sigma=1.2, size=None):
    h, w = size or (LH, LW)
    layer = np.zeros((h, w), np.float32)
    R = max(1, int(round(3 * sigma)))
    xi = np.floor(xs).astype(np.int32)
    yi = np.floor(ys).astype(np.int32)
    fx = xs - xi
    fy = ys - yi
    for oy in range(-R, R + 1):
        for ox in range(-R, R + 1):
            wt = np.exp(-(((ox - fx) ** 2 + (oy - fy) ** 2) / (2 * sigma * sigma))).astype(np.float32)
            X = np.clip(xi + ox, 0, w - 1)
            Y = np.clip(yi + oy, 0, h - 1)
            np.add.at(layer, (Y, X), amps * wt)
    return layer


def polyline_glow(size, pts, color, glow=6, thick=2, alpha=1.0):
    """返回一张 float 图层（尺寸 size），线 + 辉光"""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    arr = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(m, [arr], False, 255, thick, cv2.LINE_AA)
    line = m.astype(np.float32) / 255.0 * alpha
    g = cv2.GaussianBlur(line, (0, 0), glow) * 0.8
    layer = (line * 0.9 + g)[..., None] * color
    return layer


def rich_text(d, xy, parts, font, fill, tracking=0.0, anchor="l"):
    """parts: [(text, scale, dy)]，支持下标/上标。
    scale 为字号倍率，dy 为相对基线偏移（像素）。"""
    widths = []
    for s, sc, dy in parts:
        wsum = sum(d.textlength(ch, font=font) for ch in s) * sc
        widths.append(wsum)
    total = sum(widths) + tracking * max(0, len(parts) - 1)
    x, y = xy
    if anchor == "m":
        x -= total / 2
    elif anchor == "r":
        x -= total
    for (s, sc, dy), wsum in zip(parts, widths):
        if abs(sc - 1.0) < 1e-3:
            d.text((x, y + dy), s, font=font, fill=fill, anchor="ls")
        else:
            fsmall = font.font_variant(size=max(8, int(font.size * sc)))
            d.text((x, y + dy), s, font=fsmall, fill=fill, anchor="ls")
        x += wsum + tracking
    return total


def tracked(d, xy, s, font, fill, tracking=0.0, anchor="l"):
    widths = [d.textlength(ch, font=font) for ch in s]
    total = sum(widths) + tracking * (len(s) - 1)
    x, y = xy
    if anchor == "m":
        x -= total / 2
    elif anchor == "r":
        x -= total
    for ch, w in zip(s, widths):
        d.text((x, y), ch, font=font, fill=fill, anchor="ls")
        x += w + tracking
    return total


def tracked_reveal(d, xy, s, font, fill_rgb, tracking, anchor, t, t0, alpha=1.0,
                   per=0.045, fade=0.22, rise=6.0):
    """逐字浮现：每个字按时间差淡入并轻微上移"""
    widths = [d.textlength(ch, font=font) for ch in s]
    total = sum(widths) + tracking * (len(s) - 1)
    x, y = xy
    if anchor == "m":
        x -= total / 2
    elif anchor == "r":
        x -= total
    for i, (ch, w) in enumerate(zip(s, widths)):
        a = float(np.clip((t - t0 - i * per) / fade, 0, 1)) * alpha
        if a > 0.01:
            dy = (1 - a) * rise
            d.text((x, y + dy), ch, font=font, fill=fill_rgb + (int(255 * a),), anchor="ls")
        x += w + tracking
    return total


def text_width(d, s, font, tracking=0.0):
    return sum(d.textlength(ch, font=font) for ch in s) + tracking * max(0, len(s) - 1)


def compose(base, layer):
    a = np.array(layer.getchannel("A"), np.float32)[..., None] / 255.0
    rgb = np.array(layer.convert("RGB"), np.float32) / 255.0
    out = base * (1 - a) + rgb * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


class Ctx:
    def __init__(self):
        self.tex = [tileable_noise(512, 1.55, 0), tileable_noise(512, 1.75, 1),
                    tileable_noise(512, 1.40, 2)]
        rng = np.random.default_rng(5)
        self.stars = {
            "x": rng.uniform(0, W, 240), "y": rng.uniform(0, H * 0.75, 240),
            "b": rng.uniform(0.15, 1.0, 240) ** 1.7, "p": rng.uniform(0, 6.28, 240),
            "s": rng.uniform(0.6, 2.0, 240),
        }
        self.grain = [rng.standard_normal((LH, LW)).astype(np.float32) for _ in range(8)]
        self.vig = self._vignette()
        self.fonts = {
            "serif_xl": ImageFont.truetype(F_SERIF, 250, index=3),
            "serif_l": ImageFont.truetype(F_SERIF, 96, index=3),
            "serif_m": ImageFont.truetype(F_SERIF, 72, index=3),
            "serif_s": ImageFont.truetype(F_SERIF, 48, index=3),
            "sans_m": ImageFont.truetype(F_SANS, 30, index=0),
            "sans_s": ImageFont.truetype(F_SANS, 24, index=0),
            "sans_xs": ImageFont.truetype(F_SANS, 18, index=0),
            "mono_s": ImageFont.truetype(F_MONO, 15, index=0),
            "mono_xs": ImageFont.truetype(F_MONO, 12, index=0),
            "math_m": ImageFont.truetype(F_MATH, 42),
            "math_s": ImageFont.truetype(F_MATH, 30),
            "math_xs": ImageFont.truetype(F_MATH, 22),
            "italic": ImageFont.truetype(F_ITAL, 21),
        }
        self.strips = [self._strip(seed) for seed in (1, 2, 3)]

    def _vignette(self):
        y, x = np.mgrid[0:LH, 0:LW].astype(np.float32)
        cx, cy = LW / 2, LH / 2
        r = np.sqrt(((x - cx) / (LW * 0.75)) ** 2 + ((y - cy) / (LH * 0.85)) ** 2)
        v = 1 - np.clip((r - 0.55) / 0.9, 0, 1) ** 1.6 * 0.55
        return v[..., None]

    def _strip(self, seed):
        rng = np.random.default_rng(seed)
        img = Image.new("RGBA", (2400, 26), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x = 0
        font = self.fonts["mono_xs"]
        while x < 2380:
            ch = "1" if rng.random() > 0.45 else "0"
            a = int(18 + 34 * rng.random())
            d.text((x, 16), ch, font=font, fill=(120, 200, 210, a))
            x += rng.integers(16, 26)
        return img


def add_stars(img, ctx, t, strength=1.0, ymax=0.9):
    s = ctx.stars
    xs = s["x"]
    ys = s["y"] * ymax
    tw = 0.55 + 0.45 * np.sin(t * 1.1 + s["p"]) ** 2
    b = (s["b"] * tw * strength).astype(np.float32)
    layer = splat(xs, ys, b * 0.8, sigma=1.0, size=(H, W))
    return img + layer[..., None] * np.array([0.82, 0.90, 1.0], np.float32) * 0.55


def add_grid(img, alpha=0.03, step=120):
    h, w = img.shape[:2]
    g = np.zeros((h, w), np.float32)
    g[:, ::step] = 1.0
    g[::step, :] = 1.0
    g = cv2.GaussianBlur(g, (0, 0), 0.6)
    return img + g[..., None] * CYAN_D * alpha


def light_sweep(img, p, angle=55, width=0.10, color=WHITE, strength=0.06):
    """p: 0..1 沿画面扫过"""
    yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
    d = (xx / LW) * math.cos(math.radians(angle)) + (yy / LH) * math.sin(math.radians(angle))
    pos = -0.2 + 1.4 * p
    band = np.exp(-((d - pos) / width) ** 2)
    return img + band[..., None] * color * strength


def strip_layer(ctx, y, x, idx=0, alpha=1.0):
    s = ctx.strips[idx % len(ctx.strips)]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    off = int(x) % 2400
    for k in (-1, 0, 1):
        px = off + k * 2400
        if px > W or px + 2400 < 0:
            continue
        layer.alpha_composite(s, (px, y))
    if alpha < 1.0:
        a = layer.getchannel("A").point(lambda v: int(v * alpha))
        layer.putalpha(a)
    return layer


def contour_map(ctx, t, size=(LH, LW), scale=1.6, seed=0, levels=5, drift=8.0):
    """噪声等值线：干净的等高线，而不是边缘噪点"""
    f = sample(ctx.tex[seed % 3], size, scale, 0, t * drift, t * drift * 0.2)
    f = cv2.GaussianBlur(f, (0, 0), 4.0)
    h, w = size
    line = np.zeros((h, w), np.uint8)
    for lv in np.linspace(0.22, 0.86, levels):
        mask = (f > lv).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(line, cnts, -1, 255, 1)
    soft = cv2.GaussianBlur(line.astype(np.float32) / 255.0, (0, 0), 0.6)
    return soft
