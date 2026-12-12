#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""雾 · 程序化视觉引擎（全部画面由 numpy / OpenCV 生成，无任何素材图片）"""
import json, math, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1080, 1920
LW, LH = 540, 960  # 低分辨率场

FONT_SERIF = "/System/Library/Fonts/Supplemental/Songti.ttc"
FONT_SANS = "/System/Library/Fonts/Hiragino Sans GB.ttc"

# ---------------- 调色板（承自参考音色：轻、亮、微暖） ----------------
DEEP = np.array([0.018, 0.028, 0.035], np.float32)
NIGHT = np.array([0.035, 0.062, 0.076], np.float32)
FOG_DARK = np.array([0.235, 0.325, 0.335], np.float32)
FOG = np.array([0.505, 0.655, 0.640], np.float32)
FOG_LIGHT = np.array([0.815, 0.885, 0.860], np.float32)
WARM = np.array([0.960, 0.760, 0.480], np.float32)
MINT = np.array([0.560, 0.830, 0.730], np.float32)
TEXT_COL = (238, 245, 242)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def ease_out(x):
    return 1 - (1 - np.clip(x, 0, 1)) ** 3


def mix(c1, c2, t):
    t = np.asarray(t, np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return c1 * (1 - t) + c2 * t


def tileable_noise(size=512, beta=1.35, seed=0):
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


class Ctx:
    def __init__(self):
        self.tex = [tileable_noise(512, 1.62, 0), tileable_noise(512, 1.80, 1),
                    tileable_noise(512, 1.45, 2)]
        self.vignette = self._vignette()
        rng = np.random.default_rng(7)
        self.grain = [rng.standard_normal((LH, LW, 1)).astype(np.float32) for _ in range(8)]
        self.stars = self._stars()
        self.fonts = {
            "serif_l": ImageFont.truetype(FONT_SERIF, 250, index=3),
            "serif_m": ImageFont.truetype(FONT_SERIF, 92, index=3),
            "serif_s": ImageFont.truetype(FONT_SERIF, 54, index=3),
            "sans_l": ImageFont.truetype(FONT_SANS, 96, index=0),
            "sans_m": ImageFont.truetype(FONT_SANS, 44, index=0),
            "sans_s": ImageFont.truetype(FONT_SANS, 30, index=0),
            "sans_xs": ImageFont.truetype(FONT_SANS, 24, index=0),
            "sans_b": ImageFont.truetype(FONT_SANS, 46, index=2),
        }

    def _vignette(self):
        y, x = np.mgrid[0:LH, 0:LW].astype(np.float32)
        cx, cy = LW / 2, LH / 2
        r = np.sqrt(((x - cx) / (LW * 0.66)) ** 2 + ((y - cy) / (LH * 0.78)) ** 2)
        v = 1 - np.clip((r - 0.45) / 0.85, 0, 1) ** 1.7 * 0.62
        return v[..., None]

    def _stars(self):
        rng = np.random.default_rng(3)
        n = 260
        return {
            "x": rng.uniform(0, 1, n), "y": rng.uniform(0, 0.75, n),
            "b": rng.uniform(0.15, 1.0, n) ** 1.6, "p": rng.uniform(0, 6.28, n),
            "s": rng.uniform(0.6, 1.9, n),
        }


# ---------------- 通用图元 ----------------
def vgrad(stops, size=None):
    """stops: [(pos, color)] 竖向渐变"""
    h, w = size or (LH, LW)
    t = np.linspace(0, 1, h, dtype=np.float32)
    xs = [p for p, _ in stops]
    out = np.zeros((h, 3), np.float32)
    for c in range(3):
        ys = [np.float32(col[c]) for _, col in stops]
        out[:, c] = np.interp(t, xs, ys)
    return np.ascontiguousarray(np.broadcast_to(out[:, None, :], (h, w, 3)))


def radial_glow(cx, cy, r, color, power=2.0, size=None):
    h, w = size or (LH, LW)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / r
    g = np.clip(1 - d, 0, 1) ** power
    return g[..., None] * color


def glow_at(img, cx, cy, r, color, power=2.0):
    """局部光晕（只计算必要的区域，快很多）"""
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


def splat(xs, ys, amps, sigma=1.2, size=None):
    """把点状光斑按高斯核撒进图层，得到柔和的颗粒/星点。"""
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


def blur(img, k):
    if k <= 1:
        return img
    return cv2.GaussianBlur(img, (0, 0), k)


def bloom(img, thresh=0.62, strength=0.7, k=17):
    b = np.clip(img - thresh, 0, None) / max(1e-6, 1 - thresh)
    b = blur(b, k)
    return np.clip(img + b * strength, 0, 1)


def fog_field(ctx, t, scale=1.0, vx=0.0, vy=0.0, rot=0.0, spin=0.0, idx=0, ox=0.0, oy=0.0):
    """多层可平铺噪声平流：返回 0..1 的云场。vx/vy 为纹理像素/秒。"""
    tex = ctx.tex[idx % len(ctx.tex)]
    f = sample(tex, (LH, LW), scale, rot + spin * t, ox + vx * t, oy + vy * t)
    return f


def fog_density(f, lo=0.42, hi=0.82, soft=1.0):
    d = ss(lo, hi, f) ** soft
    return d


def add_fog(img, dens, color, strength=1.0):
    a = np.clip(dens * strength, 0, 1)[..., None]
    return img * (1 - a) + color * a


def soft_ellipse(img, cx, cy, rx, ry, color, alpha=1.0):
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    a = np.clip(1 - d, 0, 1) ** 2 * alpha
    return img * (1 - a[..., None]) + color * a[..., None]


# ---------------- 文本 ----------------
def text_layer(size, drawer):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    drawer(ImageDraw.Draw(img))
    return img


def draw_tracked(d, xy, s, font, fill, tracking=0.0, anchor="ls"):
    """带字距的中文排版。anchor 支持 l/m/r 起始。"""
    widths = [d.textlength(ch, font=font) for ch in s]
    total = sum(widths) + tracking * (len(s) - 1)
    x, y = xy
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for ch, w in zip(s, widths):
        d.text((x, y), ch, font=font, fill=fill, anchor="l" + anchor[1])
        x += w + tracking


def overlay_rgba(base, layer, alpha=1.0):
    if alpha <= 0.001:
        return base
    if alpha < 0.999:
        a = np.array(layer.getchannel("A"), np.float32) / 255.0 * alpha
        rgb = np.array(layer.convert("RGB"), np.float32) / 255.0
        return base * (1 - a[..., None]) + rgb * a[..., None]
    a = np.array(layer.getchannel("A"), np.float32)[..., None] / 255.0
    rgb = np.array(layer.convert("RGB"), np.float32) / 255.0
    return base * (1 - a) + rgb * a
