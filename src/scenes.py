#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""八个程序化场景：雾的形成（画面全部由代码生成）"""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw

from fogviz import (
    LH, LW, DEEP, NIGHT, FOG_DARK, FOG, FOG_LIGHT, WARM, MINT, TEXT_COL,
    ss, ease_out, mix, fog_field, fog_density, add_fog, vgrad, radial_glow,
    blur, bloom, draw_tracked, overlay_rgba, splat, glow_at,
)

TXT = np.array(TEXT_COL, np.float32) / 255.0


def yprof(power=1.5, top=0.0):
    y = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
    return np.clip((y - top) / (1 - top), 0, 1) ** power


def add_stars(img, ctx, t, strength=1.0, ymax=0.8, blur_k=0.9):
    s = ctx.stars
    xs = s["x"] * LW
    ys = s["y"] * LH * ymax
    tw = 0.55 + 0.45 * np.sin(t * 1.1 + s["p"]) ** 2
    b = (s["b"] * tw * strength).astype(np.float32)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    layer = np.zeros((LH, LW), np.float32)
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = np.clip(x0 + dx, 0, LW - 1)
        yi = np.clip(y0 + dy, 0, LH - 1)
        np.add.at(layer, (yi, xi), b * wgt)
    layer = blur(layer, blur_k)
    return img + layer[..., None] * np.array([0.82, 0.90, 1.0], np.float32)


def beam(img, x0, y0, x1, y1, width, color, strength, taper=True):
    y, x = np.mgrid[0:LH, 0:LW].astype(np.float32)
    vx, vy = x1 - x0, y1 - y0
    L2 = vx * vx + vy * vy + 1e-6
    p = np.clip(((x - x0) * vx + (y - y0) * vy) / L2, 0, 1)
    d = np.abs((x - x0) * vy - (y - y0) * vx) / math.sqrt(L2)
    w = width * (1 - p * 0.6) if taper else width
    a = np.exp(-(d / w) ** 2) * (1 - p) ** 0.4
    return img + color * (a * strength)[..., None]


# ------------------------------------------------------------------ 水滴贴图
_SPR_CACHE = {}


def droplet_sprite(radius, tint=(0.55, 0.70, 0.72), stretch=1.0):
    """程序化水滴（贴在玻璃上）：暗透镜体 + 下缘亮弧 + 左上高光"""
    radius = max(2, int(round(radius)))
    key = (int(radius), tint, round(stretch, 2))
    if key in _SPR_CACHE:
        return _SPR_CACHE[key]
    size = int(radius * 2 + 6)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2
    nx = (x - c) / radius
    ny = (y - c) / (radius * stretch)
    r = np.sqrt(nx ** 2 + ny ** 2)
    inside = np.clip((1.02 - r) * radius * 0.7, 0, 1)
    nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1))
    # 暗透镜体：中心更透，边缘略暗
    body = 0.16 + 0.34 * (1 - nz) ** 1.6
    rgb = np.stack([body * tint[0], body * tint[1], body * tint[2]], -1)
    # 下缘亮弧（背后的光被折射）
    rim = np.exp(-((r - 0.905) ** 2) / 0.0018)
    side = np.clip((nx * 0.55 + ny * 0.85 + 0.25), 0, 1) ** 1.6
    rgb += (rim * side * 0.95)[..., None] * np.array([0.85, 1.0, 0.98])
    # 左上高光
    hx, hy = nx + 0.36, ny + 0.38
    hl = np.exp(-(hx ** 2 + hy ** 2) / 0.022) * 0.95
    rgb += hl[..., None] * np.array([1.0, 1.0, 1.0])
    # 右下水滴内的聚光
    cx_, cy_ = nx - 0.28, ny - 0.48
    caustic = np.exp(-(cx_ ** 2 + cy_ ** 2) / 0.05) * 0.35
    rgb += caustic[..., None] * np.array([1.0, 0.92, 0.78])
    # 边缘细微暗线
    rgb -= (np.exp(-((r - 1.0) ** 2) / 0.0012) * 0.12)[..., None]
    rgb = np.clip(rgb, 0, 1)
    a = inside * (0.62 + 0.38 * rim + 0.5 * hl)
    _SPR_CACHE[key] = (rgb, a)
    return rgb, a


def blit(img, spr, a, cx, cy, alpha=1.0):
    h, w = spr.shape[:2]
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = w - max(0, x1 - LW), h - max(0, y1 - LH)
    if sx1 <= sx0 or sy1 <= sy0:
        return img
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = x0c + (sx1 - sx0), y0c + (sy1 - sy0)
    aa = a[sy0:sy1, sx0:sx1, None] * alpha
    region = img[y0c:y1c, x0c:x1c]
    img[y0c:y1c, x0c:x1c] = region * (1 - aa) + spr[sy0:sy1, sx0:sx1] * aa
    return img


def rgba_text(base, layer):
    base = np.asarray(base, np.float32)
    if base.max() > 1.5:
        base = base / 255.0
    out = overlay_rgba(base, layer, 1.0)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def hud_label(img_pil, text, xy, font, alpha=1.0, color=(196, 216, 210), tracking=5.0, anchor="ls"):
    layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_tracked(d, xy, text, font, color + (int(255 * alpha),), tracking, anchor)
    base = np.array(img_pil, np.float32) / 255.0
    return rgba_text(base, layer)


class Base:
    start = 0.0
    end = 1.0

    def render(self, ctx, t, lt):
        return np.zeros((LH, LW, 3), np.float32)

    def text(self, base, ctx, t, lt, alpha=1.0):
        return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))


# ============================================================ 01 标题
class S1(Base):
    start, end = 0.0, 5.7

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, DEEP * 0.9), (0.40, NIGHT * 0.95), (1.0, DEEP * 0.8)])
        img += radial_glow(LW * 0.68, LH * 0.30, LW * 1.15, FOG * 0.26, 2.0)
        f1 = fog_field(ctx, t, 1.55, vx=6.0, vy=-1.6, spin=0.05, idx=0)
        f2 = fog_field(ctx, t, 0.82, vx=-10.0, vy=1.0, rot=26, spin=-0.03, idx=1)
        field = f1 * 0.62 + f2 * 0.38
        dens = fog_density(field, 0.36, 0.86) * (0.35 + 0.9 * yprof(1.2, -0.05))
        lit = mix(FOG_DARK * 0.85, FOG_LIGHT * 0.85, np.clip((f1 - 0.30) * 1.5, 0, 1))
        img = add_fog(img, dens * 0.55, lit)
        # 一缕斜光
        img = beam(img, LW * 0.78, -100, LW * 0.38, LH * 0.9, LW * 0.16, FOG_LIGHT * 0.75, 0.045)
        img = bloom(img, 0.5, 0.5, 10)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        a_title = float(ss(0.25, 1.5, t)) * alpha
        a_sub = float(ss(1.2, 2.3, t)) * alpha
        a_lab = float(ss(0.6, 1.6, t)) * alpha
        dy = (1 - ease_out(ss(0.25, 1.6, t))) * 28
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        draw_tracked(d, (90, 142), "VIBE 知识大赏", ctx.fonts["sans_xs"],
                     (198, 216, 210, int(190 * a_lab)), 6, "ls")
        d.line([(90, 166), (156, 166)], fill=(150, 200, 190, int(110 * a_lab)), width=1)
        draw_tracked(d, (990, 142), "01", ctx.fonts["sans_xs"],
                     (198, 216, 210, int(140 * a_lab)), 2, "rs")
        d.text((540, 700 + dy), "雾", font=ctx.fonts["serif_l"],
               fill=(240, 246, 243, int(255 * a_title)), anchor="mm")
        ly = 846 + dy
        lwid = int(92 * a_sub)
        if lwid > 3:
            d.line([(540 - lwid, ly), (540 + lwid, ly)], fill=(206, 230, 222, int(110 * a_sub)), width=1)
        draw_tracked(d, (540, 912 + dy * 0.5), "它是怎么形成的", ctx.fonts["sans_m"],
                     (228, 239, 234, int(240 * a_sub)), 11, "ms")
        return rgba_text(base, layer)


# ============================================================ 02 水汽
class S2(Base):
    start, end = 5.2, 10.4

    def __init__(self, ctx):
        rng = np.random.default_rng(12)
        n = 90
        self.p = {
            "x": rng.uniform(0, LW, n), "y": rng.uniform(0, LH, n),
            "v": rng.uniform(3, 14, n), "ph": rng.uniform(0, 6.28, n),
            "s": rng.uniform(0.3, 1.1, n),
        }
        self.bk = [(rng.uniform(0, LW), rng.uniform(0.1, 0.8) * LH, rng.uniform(30, 90),
                    rng.uniform(0, 6.28)) for _ in range(4)]

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, DEEP * 0.9), (0.5, DEEP * 1.25), (1.0, DEEP * 0.7)])
        # 背景的一点光，像清晨的窗口
        img += radial_glow(LW * 0.58, LH * 0.46, LW * 0.55, FOG * 0.16, 2.4)
        for bx, by, r, ph in self.bk:
            img += radial_glow(bx + 8 * math.sin(t * 0.2 + ph), by, r, FOG * 0.10, 2.8)

        # 一口"呼吸"：被光微微照亮的雾气
        f = fog_field(ctx, t, 1.35, vx=6.0, vy=-9.0, spin=0.03, idx=2)
        f2 = fog_field(ctx, t, 2.6, vx=-3.0, vy=-4.0, idx=1)
        yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
        cx, cy = LW * 0.52, LH * 0.52
        d = np.sqrt(((xx - cx) / (LW * 0.42)) ** 2 + ((yy - cy) / (LH * 0.34)) ** 2)
        plume = np.exp(-d ** 2.2)
        field = f * 0.6 + f2 * 0.4
        dens = fog_density(field * 0.8 + 0.2, 0.40, 0.92) * plume
        col = mix(FOG * 0.55, FOG_LIGHT * 0.85, np.clip(field * 1.2 - 0.15, 0, 1))
        img = add_fog(img, dens * 0.55, col)

        # 少量微尘
        p = self.p
        ph = p["ph"]
        xx2 = (p["x"] + 10 * np.sin(t * 0.4 + ph)) % LW
        yy2 = (p["y"] - p["v"] * t) % LH
        lit = np.exp(-(((xx2 - cx) / (LW * 0.4)) ** 2 + ((yy2 - cy) / (LH * 0.3)) ** 2))
        layer = splat(xx2, yy2, p["s"] * lit * 0.5, sigma=0.9)
        img = img + layer[..., None] * np.array([0.55, 0.76, 0.72], np.float32)
        img = bloom(img, 0.52, 0.55, 10)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a = float(ss(0.4, 1.6, lt)) * alpha
        draw_tracked(d, (90, 214), "水汽 · 看不见，却无处不在", ctx.fonts["sans_xs"],
                     (206, 224, 218, int(145 * a)), 4, "ls")
        d.line([(90, 238), (164, 238)], fill=(150, 200, 190, int(90 * a)), width=1)
        return rgba_text(base, layer)


# ============================================================ 03 降温
class S3(Base):
    start, end = 10.0, 17.7
    X0, X1 = 192.0, 892.0
    Y0, Y1 = 700.0, 1240.0

    def temp_u(self, u):
        return 0.18 + 0.72 * (u ** 1.5)

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, NIGHT * 0.50), (0.32, NIGHT * 0.85), (0.70, NIGHT * 0.50), (1.0, DEEP * 0.55)])
        img = add_stars(img, ctx, t, 0.7, 0.52)
        img += radial_glow(LW * 0.80, LH * 0.10, LW * 0.8, FOG * 0.13, 2.4)

        # 山脊与地面
        xs = np.arange(LW)
        ridge = 0.795 + 0.010 * np.sin(xs / 42.0) + 0.007 * np.sin(xs / 15.0 + 1.2)
        ground = np.clip((np.linspace(0, 1, LH)[:, None] - ridge[None, :]) * 70, 0, 1)
        img = img * (1 - ground[..., None] * 0.9) + DEEP * 0.4 * ground[..., None]

        # 贴地雾（随时间变浓）
        f = fog_field(ctx, t, 1.25, vx=5.0, vy=0.4, spin=0.02, idx=1)
        band = np.exp(-((np.linspace(0, 1, LH)[:, None] - 0.80) ** 2) / 0.004)
        dens = fog_density(f, 0.32, 0.88) * band * (0.45 + 0.25 * ss(0, 6, lt))
        img = add_fog(img, dens * 0.6, mix(FOG_DARK * 0.8, FOG * 0.7, f))
        img = bloom(img, 0.62, 0.45, 9)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        W, H = 1080, 1920
        prog = float(np.clip((lt - 1.1) / 3.6, 0, 1))
        prog = ease_out(prog)
        a_in = float(ss(0.3, 1.2, lt)) * alpha

        # --- 曲线（全分辨率，清晰） ---
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        line = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(line)
        n = 240
        us = np.linspace(0, prog, n)
        pts = [(self.X0 + (self.X1 - self.X0) * u, self.Y0 + (self.Y1 - self.Y0) * self.temp_u(u)) for u in us]
        dew_y = self.Y0 + (self.Y1 - self.Y0) * 0.72
        if prog > 0.03:
            gd.line(pts, fill=(255, 196, 120, int(70 * alpha)), width=10)
            gd.line([(self.X0, dew_y), (self.X0 + (self.X1 - self.X0) * prog, dew_y)],
                    fill=(120, 220, 190, int(55 * alpha)), width=8)
        if len(pts) > 1:
            ld.line(pts, fill=(255, 214, 150, int(235 * alpha)), width=3, joint="curve")
            ld.line([(self.X0, dew_y), (self.X0 + (self.X1 - self.X0) * prog, dew_y)],
                    fill=(168, 235, 210, int(210 * alpha)), width=2)
        out = overlay_rgba(np.array(img, np.float32) / 255.0, glow, 1.0)
        out = overlay_rgba(out, line, 1.0)
        img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))

        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        # 图例
        d.line([(self.X0, 640), (self.X0 + 34, 640)], fill=(255, 214, 150, int(220 * a_in)), width=2)
        draw_tracked(d, (self.X0 + 46, 648), "气温", ctx.fonts["sans_xs"], (226, 214, 196, int(230 * a_in)), 3, "ls")
        d.line([(self.X0, 700), (self.X0 + 34, 700)], fill=(168, 235, 210, int(210 * a_in)), width=2)
        draw_tracked(d, (self.X0 + 46, 708), "露点", ctx.fonts["sans_xs"], (200, 226, 218, int(220 * a_in)), 3, "ls")
        draw_tracked(d, (self.X1, 648), "12° → 4°", ctx.fonts["sans_xs"], (206, 212, 204, int(150 * a_in)), 1, "rs")
        draw_tracked(d, (self.X1, 708), "5°", ctx.fonts["sans_xs"], (188, 214, 206, int(150 * a_in)), 1, "rs")

        # 移动光点 + 读数
        if 0.02 < prog < 0.995:
            u = prog
            px = self.X0 + (self.X1 - self.X0) * u
            py = self.Y0 + (self.Y1 - self.Y0) * self.temp_u(u)
            temp = 12 - 8 * u ** 1.5
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 226, 176, int(245 * alpha)))
            d.ellipse([px - 15, py - 15, px + 15, py + 15], outline=(255, 206, 140, int(60 * alpha)), width=1)
            if px < self.X1 - 150:
                draw_tracked(d, (px + 26, py + 8), "%.1f°" % temp, ctx.fonts["sans_xs"],
                             (255, 226, 176, int(210 * alpha)), 1, "ls")
            else:
                draw_tracked(d, (px - 24, py + 8), "%.1f°" % temp, ctx.fonts["sans_xs"],
                             (255, 226, 176, int(210 * alpha)), 1, "rs")
        # 凝结提示
        if prog > 0.80:
            p = float(np.clip((prog - 0.80) / 0.15, 0, 1))
            cy = dew_y
            xc = self.X0 + (self.X1 - self.X0) * 0.825
            pulse = 0.55 + 0.45 * math.sin(t * 4.0)
            r = 12 + 24 * p
            d.ellipse([xc - r, cy - r, xc + r, cy + r],
                      outline=(168, 235, 210, int(130 * pulse * p * alpha)), width=1)
            draw_tracked(d, (xc + 20, cy + 52), "凝结开始", ctx.fonts["sans_s"],
                         (226, 244, 236, int(230 * p * alpha)), 5, "ls")
        out = overlay_rgba(np.array(img, np.float32) / 255.0, layer, 1.0)
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


# ============================================================ 04 凝结
class S4(Base):
    start, end = 17.2, 22.6

    def __init__(self, ctx):
        rng = np.random.default_rng(31)
        n = 16
        self.d = {
            "x": rng.uniform(0.04, 0.96, n) * LW,
            "y": rng.uniform(0.08, 0.95, n) * LH,
            "r": rng.uniform(6, 26, n),
            "ph": rng.uniform(0, 6.28, n),
            "dz": rng.uniform(0, 1, n),
        }
        # 细密的小水珠群
        self.fine = []
        for cx, cy, k in ((0.16, 0.22, 26), (0.78, 0.36, 22), (0.30, 0.72, 24), (0.62, 0.86, 20)):
            xs = rng.normal(cx * LW, 26, k)
            ys = rng.normal(cy * LH, 34, k)
            self.fine.append((xs, ys, rng.uniform(1.6, 5.0, k)))
        self.slide = [{"x": LW * 0.36, "y": LH * 0.58, "v": 10.0},
                      {"x": LW * 0.80, "y": LH * 0.24, "v": 7.0}]
        self.bokeh = [(rng.uniform(0, LW), rng.uniform(0.05, 0.75) * LH,
                       rng.uniform(0.10, 0.32) * LW, rng.uniform(0, 1), rng.uniform(0, 6.28))
                      for _ in range(6)]

    def render(self, ctx, t, lt):
        # 窗外虚化的夜色灯光
        img = vgrad([(0.0, NIGHT * 0.8), (0.45, NIGHT * 0.45), (1.0, DEEP * 1.0)])
        for bx, by, r, cw, ph in self.bokeh:
            r2 = r * (1 + 0.05 * math.sin(t * 0.5 + ph))
            col = mix(FOG * 0.60, WARM * 0.85, cw)
            img += radial_glow(bx + 8 * math.sin(t * 0.25 + ph), by, r2, col, 2.4)
        # 玻璃上的水汽薄膜
        veil = fog_field(ctx, t, 2.6, vx=1.2, vy=-0.4, spin=0.01, idx=2)
        img = add_fog(img, np.clip(veil - 0.35, 0, 1) * 0.22,
                      mix(FOG * 0.5, FOG_LIGHT * 0.75, veil))
        # 一道玻璃反光
        yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
        img += (np.exp(-((yy - 0.12) ** 2) / 0.012) * 0.06)[..., None] * FOG_LIGHT

        growth = float(ss(0.3, 4.6, lt))
        tint = (0.52, 0.68, 0.70)
        # 大水滴
        big_r = 34 + 20 * growth
        rgb, a = droplet_sprite(big_r, tint=tint)
        img = blit(img, rgb, a, LW * 0.52, LH * 0.44)
        # 中水滴
        for i in range(self.d["r"].size):
            ph = self.d["ph"][i]
            g = float(ss(0.1 + ph * 0.012, 2.6 + ph * 0.012, lt))
            r = self.d["r"][i] * (0.55 + 0.45 * g)
            x = self.d["x"][i] + 2.5 * math.sin(t * 0.4 + ph)
            y = self.d["y"][i] + 2.0 * math.cos(t * 0.35 + ph)
            rgb, a = droplet_sprite(r, tint=tint, stretch=1.0 + 0.06 * math.sin(ph))
            if self.d["dz"][i] < 0.35:
                rgb = cv2.GaussianBlur(rgb, (0, 0), 1.6)
                a = cv2.GaussianBlur(a, (0, 0), 1.6)
            img = blit(img, rgb, a, x, y, alpha=1.0)
            if r > 14:
                img = glow_at(img, x + 1, y + r * 0.9, r * 1.2, WARM * 0.05, 2.0)
        # 细密水珠
        for xs, ys, rs in self.fine:
            for k in range(len(xs)):
                r = rs[k] * (0.6 + 0.4 * growth)
                rgb, a = droplet_sprite(r, tint=tint)
                img = blit(img, rgb, a, xs[k], ys[k], alpha=0.9)
        # 滑落的水滴与尾迹
        for s in self.slide:
            sy = (s["y"] + s["v"] * lt) % (LH * 1.15)
            wob = 2.0 * math.sin(lt * 1.2 + s["x"])
            # 湿痕：一条渐隐的细带
            x0 = int(s["x"] + wob)
            y1 = int(sy - 14)
            y0 = max(0, y1 - 210)
            xs0 = np.arange(y0, max(y0 + 1, y1))
            if len(xs0) > 3:
                fade = (xs0 - y0) / max(1, (y1 - y0))
                for j, yy in enumerate(xs0):
                    w = 1.3 * (1 - fade[j]) + 0.4
                    alpha = 0.045 * (1 - fade[j]) ** 1.5
                    xl = int(np.clip(s["x"] + wob * (1 - fade[j]) + 1.5 * math.sin(yy * 0.12), 1, LW - 2))
                    img[yy, max(0, xl - int(w)):xl + int(w) + 1] += FOG_LIGHT * alpha
            rgb, a = droplet_sprite(17, tint=tint, stretch=1.18)
            img = blit(img, rgb, a, s["x"] + wob, sy)
        img = bloom(img, 0.60, 0.5, 9)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a = float(ss(0.4, 1.6, lt)) * alpha
        draw_tracked(d, (90, 214), "冷凝 · 水汽变成水滴", ctx.fonts["sans_xs"],
                     (206, 224, 218, int(145 * a)), 4, "ls")
        d.line([(90, 238), (164, 238)], fill=(150, 200, 190, int(90 * a)), width=1)
        return rgba_text(base, layer)


# ============================================================ 05 凝结核
class S5(Base):
    start, end = 22.0, 27.5

    def __init__(self, ctx):
        rng = np.random.default_rng(55)
        n = 30
        self.d = {
            "x": rng.uniform(0.05, 0.95, n) * LW,
            "y": rng.uniform(0.05, 0.95, n) * LH,
            "ph": rng.uniform(0, 6.28, n),
            "sz": rng.uniform(0.5, 2.2, n),
            "dz": rng.uniform(0, 1, n),
        }
        self.bk = [(rng.uniform(0, LW), rng.uniform(0, LH), rng.uniform(24, 110),
                    rng.uniform(0, 1)) for _ in range(5)]

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, DEEP * 0.75), (0.5, DEEP * 1.1), (1.0, DEEP * 0.7)])
        for bx, by, r, cw in self.bk:
            img += radial_glow(bx + 6 * math.sin(t * 0.2 + cw * 6), by, r,
                               mix(FOG * 0.35, WARM * 0.45, cw), 2.6)

        # 宽而柔的光束，带体积噪声
        bmask = np.clip(1 - np.abs((np.mgrid[0:LH, 0:LW][1] - (LW * 0.15 + np.mgrid[0:LH, 0:LW][0] * 0.55)) / (LW * 0.30)), 0, 1) ** 2
        bnoise = fog_field(ctx, t, 0.9, vx=3.0, vy=-2.0, idx=0)
        img = img + (bmask * (0.35 + 0.9 * bnoise))[..., None] * FOG_LIGHT * 0.11

        # 背景浮尘
        xs, ys = [], []
        for i in range(self.d["x"].size):
            ph = self.d["ph"][i]
            x = (self.d["x"][i] + 14 * math.sin(t * 0.16 + ph) + t * 0.9) % LW
            y = ((self.d["y"][i] - t * 1.6 + 5 * math.sin(t * 0.3 + ph * 2)) % LH + LH) % LH
            xs.append(x)
            ys.append(y)
        layer = splat(np.array(xs), np.array(ys), self.d["sz"] * 0.5, sigma=1.8)
        img = img + blur(layer, 1.0)[..., None] * np.array([1.0, 0.86, 0.62], np.float32) * 0.55

        # 主角：一颗凝结核，水汽在它周围凝结成环
        hx, hy = LW * 0.50, LH * 0.42
        img = glow_at(img, hx, hy, 34, WARM * 0.30, 2.0)
        img = glow_at(img, hx, hy, 7, WARM * 0.9, 1.2)
        st = float(ss(0.8, 3.6, lt))
        if st > 0.02:
            cxx, cyy = np.mgrid[-60:61, -60:61].astype(np.float32)
            dist = np.sqrt(cxx ** 2 + cyy ** 2)
            ang = np.arctan2(cyy, cxx)
            for k in range(2):
                rr = (10 + 32 * st) * (1 + k * 0.5) * (1 + 0.07 * np.sin(3 * ang + 1.4 + k))
                alpha = st * (0.45 - k * 0.16) * (0.65 + 0.35 * np.sin(2 * ang - 0.8 - k))
                ring = np.exp(-((dist - rr) ** 2) / 1.6) * alpha
                ys0, xs0 = int(hy) - 60, int(hx) - 60
                y0, y1 = max(0, ys0), min(LH, ys0 + 121)
                x0, x1 = max(0, xs0), min(LW, xs0 + 121)
                sy0, sx0 = y0 - ys0, x0 - xs0
                sub = ring[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
                img[y0:y1, x0:x1] += sub[..., None] * MINT * 0.75
        img = bloom(img, 0.6, 0.5, 8)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a = float(ss(0.4, 1.6, lt)) * alpha
        draw_tracked(d, (90, 214), "凝结核 · 每一颗尘埃都是起点", ctx.fonts["sans_xs"],
                     (206, 224, 218, int(145 * a)), 4, "ls")
        d.line([(90, 238), (164, 238)], fill=(150, 200, 190, int(90 * a)), width=1)
        return rgba_text(base, layer)


# ============================================================ 06 雾海
class S6(Base):
    start, end = 27.0, 33.0

    def __init__(self, ctx):
        rng = np.random.default_rng(9)
        self.ridge = []
        for layer in range(4):
            xs = np.linspace(0, 1, 300)
            k = 6 - layer
            r = np.zeros_like(xs)
            for j in range(k):
                r += (0.5 ** j) * np.sin(xs * (2.0 + j * 2.3) * (1.5 + layer * 0.6) + rng.uniform(0, 6.28))
            r = r / (np.abs(r).max() + 1e-9)
            self.ridge.append((0.565 + layer * 0.055, 0.02 + layer * 0.006, r))
        self.bokeh = [(rng.uniform(0, LW), rng.uniform(0, LH), rng.uniform(30, 100), rng.uniform(0, 1))
                      for _ in range(4)]

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, DEEP * 0.8), (0.30, NIGHT * 0.62), (0.58, NIGHT * 1.05), (1.0, DEEP * 0.55)])
        img = add_stars(img, ctx, t, 1.0, 0.45)
        # 月
        mx, my = LW * 0.71, LH * 0.16
        img += radial_glow(mx, my, LW * 0.90, FOG * 0.26, 2.0)
        img += radial_glow(mx, my, LW * 0.055, FOG_LIGHT * 1.05, 0.8)

        yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
        xlin = np.linspace(0, 1, LW, dtype=np.float32)

        # 由远及近的山脊 + 层间雾海
        for i, (base, amp, r) in enumerate(self.ridge):
            ridge = base - amp * np.interp(xlin, np.linspace(0, 1, len(r)), r)
            depth = i / 3.0
            col = mix(NIGHT * 0.50, DEEP * 0.16, depth)
            mask = np.clip((yy - ridge[None, :]) * 600, 0, 1)
            img = img * (1 - mask[..., None]) + col[None, None, :] * mask[..., None]

            # 雾：从山脊上方延伸的亮雾带
            f = fog_field(ctx, t, 1.15 + i * 0.18, vx=(6.0 + i * 3.0), vy=0.6 + i * 0.4, idx=(i % 3))
            band = np.exp(-((yy - (ridge[None, :] - 0.012)) ** 2) / (0.0013 + i * 0.0008))
            dens = fog_density(f * 0.8 + 0.15, 0.34, 0.84) * band
            litc = mix(FOG * 0.34, FOG_LIGHT * 0.62, np.clip((f - 0.25) * 1.3, 0, 1))
            img = add_fog(img, dens * (0.42 - 0.07 * depth), litc)

        # 前景山脊：清晰的剪影，压住整幅画面
        rng = np.random.default_rng(4)
        prof = (0.06 * np.sin(xlin * 5.1 + 0.7) + 0.045 * np.sin(xlin * 11.3 + 2.1)
                + 0.02 * np.sin(xlin * 27.0 + 0.3))
        ridge = 0.905 - 0.045 * (prof - prof.min()) / (np.ptp(prof) + 1e-9)
        mask = np.clip((yy - ridge[None, :]) * 900, 0, 1)
        img = img * (1 - mask[..., None]) + np.array([0.012, 0.020, 0.024], np.float32) * mask[..., None]
        img = bloom(img, 0.58, 0.45, 9)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a = float(ss(0.4, 1.6, lt)) * alpha
        draw_tracked(d, (90, 214), "悬浮 · 亿万颗水滴托住了光", ctx.fonts["sans_xs"],
                     (206, 224, 218, int(145 * a)), 4, "ls")
        d.line([(90, 238), (164, 238)], fill=(150, 200, 190, int(90 * a)), width=1)
        return rgba_text(base, layer)


# ============================================================ 07 能见度
class S7(Base):
    start, end = 32.4, 38.0
    HORIZON = LH * 0.60

    def __init__(self, ctx):
        pass

    def render(self, ctx, t, lt):
        img = vgrad([(0.0, NIGHT * 0.45), (0.45, NIGHT * 0.70), (0.60, NIGHT * 0.85), (1.0, DEEP * 0.35)])
        img = add_stars(img, ctx, t, 0.45, 0.45)
        img += radial_glow(LW * 0.5, self.HORIZON - 30, LW * 0.9, FOG * 0.20, 2.0)

        # 地面
        yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
        g = np.clip((yy - 0.60) * 20, 0, 1)
        img = img * (1 - g[..., None] * 0.55) + DEEP * 0.55 * g[..., None]
        # 湿地反光
        refl = np.exp(-((yy - 0.72) ** 2) / 0.012) * 0.10
        img += refl[..., None] * FOG * 0.7

        # 透视路灯
        cx = LW / 2
        fog_amt = 0.35 + 0.65 * ss(0.2, 5.0, lt)
        for i in range(1, 11):
            z = i * 0.85 - lt * 0.10
            if z < 0.4:
                continue
            sx = 26 / z
            sy = (LH * 0.16) / z
            for side in (-1, 1):
                x = cx + side * (LW * 0.42) / z
                y = self.HORIZON + sy * 0.9
                hgt = LH * 0.20 / z
                if not (-50 < x < LW + 50):
                    continue
                thick = max(1, int(round(2.6 / z)))
                # 杆
                cv2.line(img, (int(x), int(y)), (int(x), int(y - hgt)),
                         (0.10, 0.15, 0.16), thick, cv2.LINE_AA)
                # 灯
                lx, ly = int(x), int(y - hgt)
                glow_r = max(2.0, 9 / z)
                img += radial_glow(lx, ly, glow_r, WARM * 0.9, 2.2)
                img += radial_glow(lx, ly, glow_r * 0.30, WARM * 1.0, 1.0)
                # 地面倒影
                img += radial_glow(lx, int(y + sy * 0.25), glow_r * 1.6, WARM * 0.30, 2.4)

        # 越来越浓的雾
        f = fog_field(ctx, t, 1.5, vx=7.0, vy=0.5, spin=0.02, idx=0)
        f2 = fog_field(ctx, t, 3.4, vx=-4.0, vy=-0.4, idx=2)
        dens = fog_density(f * 0.6 + f2 * 0.4, 0.30 - 0.10 * ss(0.5, 5.5, lt), 0.92)
        vprof = 0.55 + 0.55 * np.exp(-((np.linspace(0, 1, LH)[:, None] - 0.60) ** 2) / 0.05)
        img = add_fog(img, dens * fog_amt * vprof * 0.9,
                      mix(FOG_DARK * 0.9, FOG_LIGHT * 0.75, np.clip(f - 0.25, 0, 1)))
        img = bloom(img, 0.55, 0.6, 8)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        if alpha <= 0.01:
            return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a = float(ss(0.3, 1.3, lt)) * alpha
        km = 1.6 - 1.25 * float(ss(0.4, 4.4, lt))
        # HUD
        draw_tracked(d, (90, 1226), "能见度", ctx.fonts["sans_xs"], (198, 216, 210, int(170 * a)), 4, "ls")
        d.text((86, 1382), "%.2f" % km, font=ctx.fonts["sans_l"], fill=(235, 243, 238, int(235 * a)), anchor="ls")
        draw_tracked(d, (322, 1382), "km", ctx.fonts["sans_s"], (198, 216, 210, int(180 * a)), 2, "ls")
        # 刻度
        y = 1436
        d.line([(90, y), (90 + 300, y)], fill=(180, 200, 194, int(90 * a)), width=1)
        for k in range(5):
            xx = 90 + 300 * k / 4
            d.line([(xx, y - 4), (xx, y + 4)], fill=(180, 200, 194, int(90 * a)), width=1)
        draw_tracked(d, (90, y + 32), "0", ctx.fonts["sans_xs"], (180, 200, 194, int(110 * a)), 0, "ls")
        draw_tracked(d, (390, y + 32), "2 km", ctx.fonts["sans_xs"], (180, 200, 194, int(110 * a)), 0, "rs")
        mark = 90 + 300 * float(np.clip(km / 2.0, 0, 1))
        d.ellipse([mark - 3, y - 3, mark + 3, y + 3], fill=(255, 210, 150, int(220 * a)))
        return rgba_text(np.array(img, np.float32) / 255.0, layer)


# ============================================================ 08 收束
class S8(Base):
    start, end = 37.4, 49.0

    def __init__(self, ctx):
        pass

    def render(self, ctx, t, lt):
        clear = float(ss(0.0, 7.0, lt))
        img = vgrad([(0.0, DEEP * 0.85), (0.35, NIGHT * 0.62), (0.66, NIGHT * 0.95), (1.0, DEEP * 0.5)])
        img = add_stars(img, ctx, t, 0.55 + 0.65 * clear, 0.60)
        mx, my = LW * 0.63, LH * 0.21
        img += radial_glow(mx, my, LW * 0.85, FOG * 0.22, 2.0)
        img += radial_glow(mx, my, LW * 0.048, FOG_LIGHT * 1.05, 0.55)
        img += radial_glow(mx, my, LW * 0.075, FOG_LIGHT * 0.22, 1.6)
        # 远山
        xs = np.linspace(0, 1, 300)
        r = 0.10 * np.sin(xs * 9 + 0.4) + 0.06 * np.sin(xs * 21 + 2.0) + 0.03 * np.sin(xs * 47 + 1.0)
        ridge = 0.78 - 0.02 * np.interp(np.linspace(0, 1, LW), xs, r / (np.abs(r).max() + 1e-9))
        yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
        mask = np.clip((yy - ridge[None, :]) * 300, 0, 1)
        img = img * (1 - mask[..., None]) + DEEP * 0.30 * mask[..., None]
        # 逐渐散去的雾
        f = fog_field(ctx, t, 1.5, vx=5.0, vy=-0.6, spin=0.02, idx=1)
        dens = fog_density(f * 0.8 + 0.1, 0.30, 0.82) * (0.25 + 0.75 * np.exp(-((yy - 0.78) ** 2) / 0.012))
        img = add_fog(img, dens * (0.62 - 0.34 * clear), mix(FOG * 0.55, FOG_LIGHT * 0.85, np.clip(f - 0.2, 0, 1)))
        img = bloom(img, 0.55, 0.5, 10)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        card = getattr(self, "card_at", 6.3)
        a1 = float(ss(card, card + 1.3, lt)) * alpha
        a2 = float(ss(card + 2.0, card + 3.0, lt)) * alpha
        dy = (1 - ease_out(ss(card, card + 1.5, lt))) * 18
        d.text((540, 760 + dy), "雾，是一朵", font=ctx.fonts["serif_m"],
               fill=(238, 245, 242, int(250 * a1)), anchor="mm")
        d.text((540, 872 + dy), "暂时落下的云。", font=ctx.fonts["serif_m"],
               fill=(238, 245, 242, int(250 * a1)), anchor="mm")
        d.line([(540 - 36, 962 + dy), (540 + 36, 962 + dy)],
               fill=(200, 226, 218, int(90 * a1)), width=1)
        # 片尾
        draw_tracked(d, (540, 1160), "画面 · 全部由代码生成", ctx.fonts["sans_xs"],
                     (198, 218, 212, int(150 * a2)), 5, "ms")
        draw_tracked(d, (540, 1206), "VIBE 知识大赏", ctx.fonts["sans_xs"],
                     (198, 218, 212, int(110 * a2)), 7, "ms")
        return rgba_text(base, layer)
