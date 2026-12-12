#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16:9 暗色电影感知识动画 —— 八个信息可视化场景"""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw

from wide_utils import (
    W, H, LW, LH, BG0, BG1, CYAN, CYAN_D, GOLD, WHITE, MUTED,
    TXT_CN, TXT_EN, TXT_DIM, ss, ease, mix, sample, radial_glow,
    blur, bloom, splat, polyline_glow, rich_text, tracked, tracked_reveal, text_width,
    add_grid, light_sweep, strip_layer, contour_map,
)

from wide_utils import vgrad as _vgrad


def vgrad(stops):
    return _vgrad(stops, (LH, LW))


RNG_SEED = 11


def stars_low(ctx, t, strength=1.0):
    s = ctx.stars
    xs = s["x"] * LW / W
    ys = s["y"] * LH / H
    tw = 0.55 + 0.45 * np.sin(t * 1.1 + s["p"]) ** 2
    b = (s["b"] * tw * strength).astype(np.float32)
    layer = splat(xs, ys, b * 0.7, sigma=0.8, size=(LH, LW))
    return layer[..., None] * np.array([0.82, 0.90, 1.0], np.float32) * 0.5


def compose(base, layer):
    a = np.array(layer.getchannel("A"), np.float32)[..., None] / 255.0
    rgb = np.array(layer.convert("RGB"), np.float32) / 255.0
    out = base * (1 - a) + rgb * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def dashed_line(d, p0, p1, fill, dash=10, gap=8, width=1):
    x0, y0 = p0
    x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0
    while t < L:
        e = min(t + dash, L)
        d.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        t = e + gap


def axis(d, x0, y0, x1, y1, color, width=1):
    d.line([(x0, y0), (x1, y0)], fill=color, width=width)
    d.line([(x0, y1), (x0, y0)], fill=color, width=width)


def header(d, ctx, idx, alpha=1.0, title="VIBE 知识大赏"):
    tracked(d, (120, 92), title, ctx.fonts["sans_xs"], (200, 214, 210, int(150 * alpha)), 5)
    d.line([(120, 106), (188, 106)], fill=(130, 180, 180, int(80 * alpha)), width=1)
    tracked(d, (1800, 92), "%02d / 08" % idx, ctx.fonts["mono_xs"], (150, 178, 180, int(110 * alpha)), 2, "r")


class Base:
    start, end = 0.0, 1.0

    def render(self, ctx, t, lt):
        return np.zeros((LH, LW, 3), np.float32)

    def text(self, base, ctx, t, lt, alpha=1.0):
        return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))


# ============================================================ 1 标题
class S1(Base):
    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.55, BG1 * 0.9), (1, BG0 * 1.1)])
        img = img + stars_low(ctx, t, 0.9)
        img = add_grid(img, 0.020)
        f = sample(ctx.tex[0], (LH, LW), 1.3, 0, t * 3.0, t * 1.0)
        dens = np.clip((f - 0.45) * 2.2, 0, 1) ** 1.6
        prof = np.clip((np.linspace(0, 1, LH)[:, None] - 0.45) * 2.0, 0, 1)
        img = img + (dens * prof)[..., None] * mix(CYAN_D, WHITE, 0.4) * 0.10
        img += radial_glow(img, LW * 0.5, LH * 0.42, LW * 0.55, GOLD * 0.05, 2.4) * 0
        img = radial_glow(img, LW * 0.5, LH * 0.42, LW * 0.55, GOLD * 0.045, 2.2)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 1, alpha)
        a1 = float(ss(0.15, 1.2, t)) * alpha
        a2 = float(ss(0.9, 1.9, t)) * alpha
        a3 = float(ss(1.3, 2.3, t)) * alpha
        # 二进制数据流（仅在左右边缘，很淡）
        strips = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for i, y in enumerate(range(150, 980, 34)):
            xs = (t * (14 + (i % 5) * 3) + i * 137) % 2400
            st = strip_layer(ctx, y, -xs, i % 3, alpha=0.55 * a1)
            strips.alpha_composite(st)
        sa = np.array(strips.getchannel("A"), np.float32)
        xx = np.arange(W)[None, :]
        edge = np.clip((430 - xx) / 160, 0, 1) + np.clip((xx - 1490) / 160, 0, 1)
        sa = np.clip(sa * np.clip(edge, 0, 1), 0, 255)
        strips.putalpha(Image.fromarray(sa.astype(np.uint8)))
        layer.alpha_composite(strips)
        d.text((W / 2, 500 + (1 - ease(ss(0.1, 1.3, t))) * 18), "雾",
               font=ctx.fonts["serif_xl"], fill=(238, 243, 238, int(252 * a1)), anchor="mm")
        lw = int(150 * a2)
        if lw > 4:
            d.line([(W / 2 - lw, 668), (W / 2 + lw, 668)],
                   fill=(200, 226, 220, int(90 * a2)), width=1)
        tracked_reveal(d, (W / 2, 742), "它是怎么形成的", ctx.fonts["sans_m"],
                       (226, 238, 233), 18, "m", t, 0.9, a2, per=0.07)
        tracked_reveal(d, (W / 2, 792), "HOW FOG FORMS", ctx.fonts["mono_xs"],
                       (150, 186, 188), 9, "m", t, 1.5, a3, per=0.05)
        return compose(base, layer)


# ============================================================ 2 水汽
class S2(Base):
    def __init__(self, ctx):
        rng = np.random.default_rng(21)
        n = 190
        centers = rng.choice([0.22, 0.46, 0.68, 0.86], n)
        self.p = {"x": np.clip(centers + rng.normal(0, 0.07, n), 0, 1),
                  "y": rng.uniform(0, 1, n),
                  "v": rng.uniform(0.02, 0.09, n), "ph": rng.uniform(0, 6.28, n),
                  "s": rng.uniform(0.4, 1.2, n)}

    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.5, BG1 * 0.75), (1, BG0)])
        img = img + stars_low(ctx, t, 0.35)
        c = contour_map(ctx, t, (LH, LW), 1.9, 2, drift=3.0)
        img = img + c[..., None] * CYAN_D * 0.10
        # 水汽微粒
        p = self.p
        t2 = t
        xs = (p["x"] * LW + 8 * np.sin(t2 * 0.5 + p["ph"])) % LW
        ys = (p["y"] * LH - p["v"] * LH * t2) % LH
        layer = splat(xs, ys, 0.45 * self.p['s'], sigma=1.15, size=(LH, LW))
        img = img + layer[..., None] * CYAN * 0.42
        img = radial_glow(img, LW * 0.72, LH * 0.45, LW * 0.4, CYAN * 0.05, 2.5)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 2, alpha)
        a = float(ss(0.2, 0.9, lt)) * alpha
        # 标签
        tracked(d, (120, 210), "01 — 水汽", ctx.fonts["sans_s"],
                (198, 220, 216, int(190 * a)), 6)
        tracked(d, (120, 242), "WATER VAPOR", ctx.fonts["mono_xs"],
                (120, 160, 164, int(140 * a)), 6)
        # 相对湿度读数
        rh = 68 + 6 * math.sin(t * 0.7) + 2 * math.sin(t * 1.9)
        d.text((120, 470), "%.0f" % rh, font=ctx.fonts["serif_l"],
               fill=(236, 242, 238, int(240 * a)), anchor="ls")
        tracked(d, (120 + 128, 470), "%", ctx.fonts["sans_m"],
                (220, 230, 226, int(200 * a)), 0)
        tracked(d, (120, 508), "相对湿度 RELATIVE HUMIDITY", ctx.fonts["sans_xs"],
                (140, 166, 170, int(160 * a)), 3)
        # 湿度波形
        y0 = 760
        x0, x1 = 120, 760
        d.line([(x0, y0), (x1, y0)], fill=(70, 110, 118, int(120 * a)), width=1)
        d.line([(x0, y0), (x0, y0 - 120)], fill=(70, 110, 118, int(120 * a)), width=1)
        for k, lab in enumerate(["0", "50", "100"]):
            yt = y0 - 120 * k / 2
            d.line([(x0 - 5, yt), (x0, yt)], fill=(80, 120, 126, int(110 * a)), width=1)
            d.text((x0 - 10, yt + 4), lab, font=ctx.fonts["mono_xs"],
                   fill=(110, 140, 144, int(110 * a)), anchor="rs")
        pts = []
        for k in range(90):
            u = k / 89
            x = x0 + (x1 - x0) * u
            yy = y0 - 90 * (0.5 + 0.5 * math.sin(u * 7 + t * 1.6)) * (0.55 + 0.45 * math.sin(u * 2.1 + 1))
            pts.append((x, yy - 30))
            if k % 10 == 0:
                d.line([(x, y0), (x, y0 - 6)], fill=(90, 130, 136, int(110 * a)), width=1)
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=(110, 200, 214, int(190 * a)), width=1)
        for k in range(0, 90, 9):
            d.ellipse([pts[k][0] - 2, pts[k][1] - 2, pts[k][0] + 2, pts[k][1] + 2],
                      fill=(180, 230, 236, int(160 * a)))
        # 公式
        fx, fy = 1260, 700
        w = rich_text(d, (fx, fy), [("RH = ", 1, 0), ("e", 1, 0), (" / ", 1, 0),
                                    ("e", 1, 0), ("s", 0.62, 10), (" × 100 %", 1, 0)],
                      ctx.fonts["math_m"], (226, 236, 232, int(225 * a)))
        d.line([(fx - 18, fy + 34), (fx + w + 18, fy + 34)],
               fill=(190, 210, 208, int(55 * a)), width=1)
        tracked(d, (fx, fy + 72), "实际水汽压 / 饱和水汽压", ctx.fonts["sans_xs"],
                (140, 164, 168, int(150 * a)), 2)
        return compose(base, layer)


# ============================================================ 3 降温
class S3(Base):
    X0, X1 = 260, 1560
    Y0, Y1 = 330, 760   # 顶部 14°C，底部 0°C

    def __init__(self, ctx):
        pass

    def temp(self, u):
        return 12.0 - 8.0 * (u ** 1.35)

    def ypos(self, T):
        return self.Y1 - (self.Y1 - self.Y0) * (T / 14.0)

    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0 * 0.95), (0.45, BG1 * 0.8), (1, BG0)])
        img = img + stars_low(ctx, t, 0.55)
        c = contour_map(ctx, t, (LH, LW), 1.1, 0, drift=1.5)
        mask = np.clip((np.linspace(0, 1, LH)[:, None] - 0.74) * 5, 0, 1)
        img = img + (c * mask)[..., None] * CYAN_D * 0.13
        img = radial_glow(img, LW * 0.82, LH * 0.12, LW * 0.5, CYAN * 0.05, 2.4)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 3, alpha)
        a = float(ss(0.2, 0.8, lt)) * alpha
        prog = ease(float(np.clip((lt - 0.6) / 3.0, 0, 1)))

        # 轴线
        axis(d, self.X0, self.Y1, self.X1, self.Y0, (70, 105, 112, int(150 * a)))
        for i in range(8):
            x = self.X0 + (self.X1 - self.X0) * i / 7
            d.line([(x, self.Y1), (x, self.Y1 + 7)], fill=(80, 120, 126, int(110 * a)), width=1)
            lab = ["18:00", "20:00", "22:00", "00:00", "02:00", "04:00", "06:00", "08:00"][i]
            d.text((x, self.Y1 + 28), lab, font=ctx.fonts["mono_xs"],
                   fill=(112, 142, 146, int(120 * a)), anchor="ms")
        for i, tv in enumerate(range(0, 15, 2)):
            y = self.ypos(tv)
            d.line([(self.X0 - 7, y), (self.X0, y)], fill=(80, 120, 126, int(110 * a)), width=1)
            d.text((self.X0 - 16, y + 4), str(tv), font=ctx.fonts["mono_xs"],
                   fill=(112, 142, 146, int(120 * a)), anchor="rs")

        # 纵轴标题（中文用黑体，数字用等宽）
        tracked(d, (self.X0 - 36, self.Y0 - 34), "气温", ctx.fonts["sans_xs"],
                (150, 176, 178, int(175 * a)), 3)
        d.text((self.X0 + 4, self.Y0 - 34), "°C", font=ctx.fonts["mono_xs"],
               fill=(130, 160, 162, int(140 * a)))
        d.text((self.X0 + 4, self.Y0 - 10), "AIR TEMPERATURE", font=ctx.fonts["mono_xs"],
               fill=(110, 140, 144, int(110 * a)))

        # 露点
        dew_y = self.ypos(5.0)
        xd = self.X0 + (self.X1 - self.X0) * max(prog, 0.02)
        dashed_line(d, (self.X0, dew_y), (xd, dew_y), (110, 214, 196, int(190 * a)), 10, 8)
        d.text((self.X0 + 10, dew_y - 10), "T_d = 5 °C", font=ctx.fonts["mono_s"],
               fill=(150, 222, 208, int(200 * a)), anchor="ls")
        tracked(d, (self.X0 + 10, dew_y + 26), "露点", ctx.fonts["sans_xs"],
                (150, 210, 200, int(170 * a)), 3)

        # 温度曲线
        n = 200
        us = np.linspace(0, max(prog, 0.001), n)
        pts = [(self.X0 + (self.X1 - self.X0) * u, self.ypos(self.temp(u))) for u in us]
        if len(pts) > 1:
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=(240, 194, 132, int(235 * a)), width=2)
            x_end, y_end = pts[-1]
            d.ellipse([x_end - 4, y_end - 4, x_end + 4, y_end + 4],
                      fill=(255, 228, 180, int(245 * a)))
            d.ellipse([x_end - 13, y_end - 13, x_end + 13, y_end + 13],
                      outline=(240, 200, 140, int(60 * a)), width=1)
            d.text((x_end + 20, y_end + 6), "%.1f°" % self.temp(max(prog, 0.001)),
                   font=ctx.fonts["mono_s"], fill=(246, 214, 166, int(215 * a)), anchor="ls")

        # 交叉点
        if prog > 0.88:
            p = float(np.clip((prog - 0.88) / 0.12, 0, 1))
            ux = (7.0 / 8.0) ** (1 / 1.35)
            cx = self.X0 + (self.X1 - self.X0) * ux
            r = 10 + 24 * p
            d.ellipse([cx - r, dew_y - r, cx + r, dew_y + r],
                      outline=(150, 226, 210, int(150 * p * a)), width=1)
            tracked(d, (cx + 18, dew_y + 40), "凝结开始", ctx.fonts["sans_s"],
                    (222, 240, 232, int(220 * p * a)), 4)
            tracked(d, (cx + 18, dew_y + 66), "CONDENSATION BEGINS", ctx.fonts["mono_xs"],
                    (130, 190, 182, int(140 * p * a)), 2)

        # 公式
        fx, fy = 1210, 250
        w = rich_text(d, (fx, fy),
                      [("e", 1, 0), ("s", 0.62, 10),
                       ("(T) = 6.112 · exp( 17.67T / (T + 243.5) )", 1, 0)],
                      ctx.fonts["math_s"], (206, 224, 220, int(200 * a)))
        d.line([(fx - 14, fy + 26), (fx + w + 14, fy + 26)],
               fill=(170, 200, 198, int(45 * a)), width=1)
        tracked(d, (fx, fy + 56), "CLAUSIUS–CLAPEYRON", ctx.fonts["mono_xs"],
                (120, 160, 162, int(140 * a)), 3)
        return compose(base, layer)


# ============================================================ 4 凝结
class S4(Base):
    def __init__(self, ctx):
        rng = np.random.default_rng(33)
        n = 46
        self.d = {"x": rng.uniform(0, 1, n), "t0": rng.uniform(0, 2.6, n),
                  "r": rng.uniform(3, 11, n), "ph": rng.uniform(0, 6.28, n)}
        self.bars = rng.uniform(0.2, 0.8, 14)

    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.6, BG1 * 0.7), (1, BG0)])
        img = img + stars_low(ctx, t, 0.25)
        img = add_grid(img, 0.028)
        # 表面线
        surf = int(LH * 0.74)
        img[surf:surf + 1, :] += CYAN_D * 0.6
        img[surf + 1:, :] *= 0.55
        # 水滴
        for i in range(len(self.d["x"])):
            g = float(np.clip((lt - self.d["t0"][i]) / 1.0, 0, 1))
            if g <= 0:
                continue
            x = self.d["x"][i] * LW
            r = (2 + self.d["r"][i] * g) * (1 + 0.05 * math.sin(t * 2 + self.d["ph"][i]))
            cy = surf - r * 0.4
            img = radial_glow(img, x, cy, r * 2.4, CYAN * 0.10 * g, 2.2)
            img = radial_glow(img, x, cy, max(1.6, r * 0.42), WHITE * 0.45 * g, 1.3)
        # 下落的水汽微粒
        rng = np.random.default_rng(9)
        n = 60
        px = rng.uniform(0, LW, n)
        py = (rng.uniform(0, 1, n) * (LH * 0.72) + t * 26) % (LH * 0.72)
        pl = splat(px, py, np.full(n, 0.35), sigma=0.9, size=(LH, LW))
        img = img + pl[..., None] * CYAN * 0.45
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 4, alpha)
        a = float(ss(0.2, 0.8, lt)) * alpha
        tracked(d, (120, 210), "02 — 凝结", ctx.fonts["sans_s"],
                (198, 220, 216, int(190 * a)), 6)
        tracked(d, (120, 242), "CONDENSATION", ctx.fonts["mono_xs"],
                (120, 160, 164, int(140 * a)), 6)

        # 公式
        fx, fy = 120, 520
        wp = d.textlength("H", font=ctx.fonts["math_m"])
        w2 = d.textlength("2", font=ctx.fonts["math_s"])
        wo = d.textlength("O (g) ", font=ctx.fonts["math_m"])
        d.text((fx, fy), "H", font=ctx.fonts["math_m"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        d.text((fx + wp, fy + 9), "2", font=ctx.fonts["math_s"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        d.text((fx + wp + w2, fy), "O (g)", font=ctx.fonts["math_m"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        ax0 = fx + wp + w2 + wo + 10
        d.line([(ax0, fy - 12), (ax0 + 52, fy - 12)], fill=(150, 210, 214, int(190 * a)), width=1)
        d.line([(ax0 + 52, fy - 12), (ax0 + 44, fy - 18)], fill=(150, 210, 214, int(190 * a)), width=1)
        d.line([(ax0 + 52, fy - 12), (ax0 + 44, fy - 6)], fill=(150, 210, 214, int(190 * a)), width=1)
        bx = ax0 + 74
        d.text((bx, fy), "H", font=ctx.fonts["math_m"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        d.text((bx + wp, fy + 9), "2", font=ctx.fonts["math_s"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        d.text((bx + wp + w2, fy), "O (l)", font=ctx.fonts["math_m"], fill=(228, 238, 232, int(230 * a)), anchor="ls")
        w = bx + wp + w2 + wo - fx
        d.line([(fx - 14, fy + 30), (fx + w + 14, fy + 30)],
               fill=(180, 208, 204, int(50 * a)), width=1)
        tracked(d, (fx, fy + 62), "ΔG < 0", ctx.fonts["math_s"],
                (240, 200, 140, int(210 * a)), 0)
        tracked(d, (fx, fy + 96), "水汽变为液滴", ctx.fonts["sans_xs"],
                (150, 176, 178, int(150 * a)), 3)

        # 粒径分布：细茎 + 拟合曲线
        bx0, by0 = 1140, 700
        d.line([(bx0, by0), (1740, by0)], fill=(70, 108, 114, int(130 * a)), width=1)
        curve = []
        for i in range(14):
            h = self.bars[i] * 150 * float(np.clip((lt - 0.5 - i * 0.03) / 1.2, 0, 1))
            x = bx0 + 14 + i * 42
            d.line([(x, by0), (x, by0 - h)], fill=(120, 200, 214, int(150 * a)), width=1)
            d.ellipse([x - 2, by0 - h - 2, x + 2, by0 - h + 2], fill=(190, 238, 240, int(200 * a)))
            curve.append((x, by0 - h))
        for i in range(len(curve) - 1):
            d.line([curve[i], curve[i + 1]], fill=(90, 170, 184, int(80 * a)), width=1)
        tracked(d, (bx0, by0 + 30), "粒径分布  r / μm", ctx.fonts["sans_xs"],
                (140, 166, 170, int(150 * a)), 2)
        for k, lab in enumerate(["5", "10", "20", "50"]):
            x = bx0 + 12 + (k * 4) * 42
            d.text((x, by0 + 54), lab, font=ctx.fonts["mono_xs"],
                   fill=(110, 140, 144, int(110 * a)), anchor="ms")
        return compose(base, layer)


# ============================================================ 5 凝结核
class S5(Base):
    def __init__(self, ctx):
        rng = np.random.default_rng(44)
        n = 34
        self.d = {"x": rng.uniform(0.05, 0.95, n) * LW, "y": rng.uniform(0.15, 0.85, n) * LH,
                  "ph": rng.uniform(0, 6.28, n), "s": rng.uniform(0.5, 2.0, n)}

    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.5, BG1 * 0.8), (1, BG0)])
        img = img + stars_low(ctx, t, 0.3)
        c = contour_map(ctx, t, (LH, LW), 1.4, 1, drift=2.5)
        img = img + c[..., None] * CYAN_D * 0.14
        # 斜光束
        yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
        band = np.exp(-((xx - (LW * 0.15 + yy * 0.6)) / (LW * 0.22)) ** 2)
        img = img + band[..., None] * WHITE * 0.045
        # 尘埃
        xs, ys = [], []
        for i in range(len(self.d["x"])):
            x = (self.d["x"][i] + 6 * math.sin(t * 0.3 + self.d["ph"][i])) % LW
            y = (self.d["y"][i] + 5 * math.cos(t * 0.25 + self.d["ph"][i])) % LH
            xs.append(x)
            ys.append(y)
        layer = splat(np.array(xs), np.array(ys), self.d["s"] * 0.5, sigma=1.3, size=(LH, LW))
        img = img + layer[..., None] * GOLD * 0.55
        # 主角凝结核
        hx, hy = LW * 0.58, LH * 0.50
        st = float(np.clip((lt - 0.4) / 2.2, 0, 1))
        img = radial_glow(img, hx, hy, 26, GOLD * 0.35, 2.0)
        img = radial_glow(img, hx, hy, 5, WHITE * 0.8, 1.0)
        for k in range(2):
            rr = (8 + 26 * st) * (1 + k * 0.55)
            ring = np.zeros((LH, LW), np.float32)
            cxx, cyy = np.mgrid[-60:61, -60:61].astype(np.float32)
            ang = np.arctan2(cyy, cxx)
            rad = rr * (1 + 0.08 * np.sin(3 * ang + k + t))
            d2 = np.sqrt(cxx ** 2 + cyy ** 2)
            rm = np.exp(-((d2 - rad) ** 2) / 1.4) * (0.55 - k * 0.18) * st
            y0, x0 = int(hy) - 60, int(hx) - 60
            ya, yb = max(0, y0), min(LH, y0 + 121)
            xa, xb = max(0, x0), min(LW, x0 + 121)
            if ya < yb and xa < xb:
                ring[ya:yb, xa:xb] = rm[ya - y0:yb - y0, xa - x0:xb - x0]
            img = img + ring[..., None] * GOLD * 0.5
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 5, alpha)
        a = float(ss(0.2, 0.8, lt)) * alpha
        tracked(d, (120, 210), "03 — 凝结核", ctx.fonts["sans_s"],
                (198, 220, 216, int(190 * a)), 6)
        tracked(d, (120, 242), "CONDENSATION NUCLEI", ctx.fonts["mono_xs"],
                (120, 160, 164, int(140 * a)), 6)

        # 标注线
        hx, hy = W * 0.58, H * 0.50
        a2 = float(ss(0.6, 1.4, lt)) * alpha
        d.line([(hx + 34, hy - 30), (hx + 130, hy - 96), (hx + 320, hy - 96)],
               fill=(210, 190, 150, int(120 * a2)), width=1)
        d.ellipse([hx + 28, hy - 36, hx + 40, hy - 24], outline=(226, 200, 156, int(120 * a2)), width=1)
        tracked(d, (hx + 336, hy - 104), "凝结核", ctx.fonts["sans_m"],
                (224, 236, 230, int(225 * a2)), 4)
        tracked(d, (hx + 336, hy - 72), "CCN · 0.1–1 μm", ctx.fonts["mono_xs"],
                (150, 180, 178, int(160 * a2)), 2)
        # 公式
        fx, fy = 120, 560
        w = rich_text(d, (fx, fy), [("N ~ exp( −ΔG", 1, 0), ("*", 0.6, -14), (" / kT )", 1, 0)],
                      ctx.fonts["math_s"], (208, 226, 222, int(200 * a2)))
        d.line([(fx - 14, fy + 26), (fx + w + 14, fy + 26)],
               fill=(170, 200, 198, int(40 * a2)), width=1)
        tracked(d, (fx, fy + 54), "成核速率  NUCLEATION RATE", ctx.fonts["sans_xs"],
                (140, 166, 170, int(150 * a2)), 3)
        return compose(base, layer)


# ============================================================ 6 雾
class S6(Base):

    def __init__(self, ctx):
        pass
    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.45, BG1 * 0.9), (1, BG0)])
        img = img + stars_low(ctx, t, 0.7)
        # 月
        img = radial_glow(img, LW * 0.80, LH * 0.18, LW * 0.34, CYAN * 0.10, 2.2)
        img = radial_glow(img, LW * 0.80, LH * 0.18, 11, WHITE * 0.30, 1.6)
        img = radial_glow(img, LW * 0.80, LH * 0.18, 6, WHITE * 0.85, 0.5)
        # 等高线
        c1 = contour_map(ctx, t, (LH, LW), 0.9, 0, drift=1.5)
        c2 = contour_map(ctx, t, (LH, LW), 1.7, 1, drift=3.0)
        mask = np.clip((np.linspace(0, 1, LH)[:, None] - 0.30) * 3, 0, 1)
        img = img + (c1 * 0.8 + c2 * 0.5)[..., None] * CYAN_D * 0.16 * mask[..., None]
        # 谷间雾
        f = sample(ctx.tex[2], (LH, LW), 1.2, 0, t * 4, 0)
        band = np.exp(-((np.linspace(0, 1, LH)[:, None] - 0.55) ** 2) / 0.02)
        dens = np.clip((f - 0.35) * 1.8, 0, 1) ** 1.3 * band
        img = img + dens[..., None] * mix(CYAN_D, WHITE, 0.55) * 0.48
        # 光
        img = radial_glow(img, LW * 0.5, LH * 0.6, LW * 0.6, WHITE * 0.03, 2.0)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 6, alpha)
        a = float(ss(0.2, 0.8, lt)) * alpha
        tracked(d, (120, 210), "04 — 雾", ctx.fonts["sans_s"],
                (198, 220, 216, int(190 * a)), 6)
        tracked(d, (120, 242), "FOG · STRATUS NEAR THE GROUND", ctx.fonts["mono_xs"],
                (120, 160, 164, int(140 * a)), 4)

        # 密度读数
        a2 = float(ss(0.7, 1.6, lt)) * alpha
        fx, fy = 1260, 420
        w = rich_text(d, (fx, fy), [("~ 10", 1, 0), ("8", 0.6, -12), (" droplets / m", 1, 0),
                                    ("3", 0.6, 8)],
                      ctx.fonts["math_m"], (226, 238, 232, int(225 * a2)))
        d.line([(fx - 16, fy + 32), (fx + w + 16, fy + 32)],
               fill=(190, 214, 210, int(45 * a2)), width=1)
        tracked(d, (fx, fy + 64), "液滴数密度  DROPLET NUMBER DENSITY", ctx.fonts["sans_xs"],
                (140, 168, 170, int(150 * a2)), 3)
        tracked(d, (fx, fy + 100), "r ≈ 5–50 μm", ctx.fonts["mono_s"],
                (190, 220, 216, int(170 * a2)), 2)
        # 小刻度
        for k in range(24):
            x = 120 + k * 22
            d.line([(x, 900), (x, 900 - (10 if k % 4 == 0 else 5))],
                   fill=(90, 120, 126, int(90 * a)), width=1)
        return compose(base, layer)


# ============================================================ 7 能见度
class S7(Base):
    X0, X1 = 260, 1660
    Y = 700

    def __init__(self, ctx):
        pass

    def render(self, ctx, t, lt):
        img = vgrad([(0, BG0), (0.5, BG1 * 0.85), (1, BG0)])
        img = img + stars_low(ctx, t, 0.3)
        f = sample(ctx.tex[0], (LH, LW), 1.0, 0, t * 6, 0)
        band = np.exp(-((np.linspace(0, 1, LH)[:, None] - 0.55) ** 2) / 0.12)
        img = img + (np.clip((f - 0.3) * 1.6, 0, 1) * band)[..., None] * mix(CYAN_D, WHITE, 0.5) * 0.13
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 7, alpha)
        a = float(ss(0.2, 0.8, lt)) * alpha
        tracked(d, (120, 210), "05 — 能见度", ctx.fonts["sans_s"],
                (198, 220, 216, int(190 * a)), 6)
        tracked(d, (120, 242), "VISIBILITY · MOR", ctx.fonts["mono_xs"],
                (120, 160, 164, int(140 * a)), 6)

        # 对数轴
        vals = [0.01, 0.1, 1, 10]
        def xpos(v):
            u = (math.log10(v) - math.log10(0.01)) / 3.0
            return self.X0 + (self.X1 - self.X0) * u
        d.line([(self.X0, self.Y), (self.X1, self.Y)], fill=(70, 108, 114, int(150 * a)), width=1)
        for v in vals:
            x = xpos(v)
            d.line([(x, self.Y), (x, self.Y + 8)], fill=(90, 130, 136, int(140 * a)), width=1)
            d.text((x, self.Y + 30), ("%g km" % v), font=ctx.fonts["mono_xs"],
                   fill=(120, 152, 156, int(130 * a)), anchor="ms")
        # 1km 雾区
        x1 = xpos(1.0)
        d.rectangle([self.X0, self.Y - 120, x1, self.Y], fill=(30, 90, 100, int(28 * a)))
        dashed_line(d, (x1, self.Y - 130), (x1, self.Y + 10),
                    (120, 220, 210, int(170 * a)), 8, 8)
        tracked(d, (x1 - 14, self.Y - 148), "雾区 FOG", ctx.fonts["sans_xs"],
                (150, 222, 212, int(190 * a)), 3, "r")

        # 读数与指针
        km = 4.0 - 3.6 * float(ss(0.3, 4.2, lt))
        xm = xpos(max(km, 0.02))
        d.line([(xm, self.Y), (xm, self.Y - 190)], fill=(240, 200, 140, int(70 * a)), width=1)
        d.ellipse([xm - 5, self.Y - 5, xm + 5, self.Y + 5], fill=(255, 220, 170, int(240 * a)))
        d.ellipse([xm - 16, self.Y - 16, xm + 16, self.Y + 16],
                  outline=(240, 200, 140, int(60 * a)), width=1)
        d.text((120, 470), "%.2f" % km, font=ctx.fonts["serif_l"],
               fill=(238, 242, 236, int(240 * a)), anchor="ls")
        tracked(d, (120 + 190, 470), "km", ctx.fonts["sans_m"],
                (200, 216, 212, int(190 * a)), 0)
        tracked(d, (120, 510), "能见度 VISIBILITY", ctx.fonts["sans_xs"],
                (140, 166, 170, int(165 * a)), 3)

        # 公式
        fx, fy = 1300, 360
        w = rich_text(d, (fx, fy), [("V < 1 km", 1, 0)], ctx.fonts["math_m"],
                      (240, 206, 152, int(225 * a)))
        d.line([(fx - 16, fy + 30), (fx + w + 16, fy + 30)],
               fill=(220, 200, 170, int(40 * a)), width=1)
        tracked(d, (fx, fy + 62), "能见度低于一公里，才称为雾", ctx.fonts["sans_xs"],
                (150, 174, 176, int(150 * a)), 2)
        return compose(base, layer)


# ============================================================ 8 收束
class S8(Base):

    def __init__(self, ctx):
        pass
    def render(self, ctx, t, lt):
        span = max(1e-6, self.end - self.start)
        clear = float(np.clip(lt / span, 0, 1))
        img = vgrad([(0, BG0 * 0.95), (0.5, BG1 * 0.8), (1, BG0)])
        img = img + stars_low(ctx, t, 0.6 + 0.5 * clear)
        c = contour_map(ctx, t, (LH, LW), 0.9, 0, drift=1.2)
        mask = np.clip((np.linspace(0, 1, LH)[:, None] - 0.72) * 5, 0, 1)
        img = img + (c * mask)[..., None] * CYAN_D * 0.18
        f = sample(ctx.tex[2], (LH, LW), 1.1, 0, t * 2, 0)
        band = np.exp(-((np.linspace(0, 1, LH)[:, None] - 0.78) ** 2) / 0.02)
        img = img + (np.clip((f - 0.4) * 1.8, 0, 1) * band)[..., None] * mix(CYAN_D, WHITE, 0.6) * 0.14 * (1 - clear * 0.6)
        img = radial_glow(img, LW * 0.5, LH * 0.3, LW * 0.5, CYAN * 0.04, 2.4)
        return img

    def text(self, base, ctx, t, lt, alpha=1.0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        header(d, ctx, 8, alpha)
        card = getattr(self, "card_at", 4.4)
        a1 = float(ss(card, card + 1.2, lt)) * alpha
        a2 = float(ss(card + 2.2, card + 3.2, lt)) * alpha
        dy = (1 - ease(ss(card, card + 1.3, lt))) * 14
        if a1 > 0.01:
            tracked_reveal(d, (W / 2, 470 + dy), "雾，是一朵", ctx.fonts["serif_m"],
                           (238, 243, 238), 6, "m", lt, card, alpha)
            tracked_reveal(d, (W / 2, 570 + dy), "暂时落下的云。", ctx.fonts["serif_m"],
                           (238, 243, 238), 6, "m", lt, card + 0.5, alpha)
            d.line([(W / 2 - 40, 604 + dy), (W / 2 + 40, 604 + dy)],
                   fill=(200, 226, 220, int(80 * a1)), width=1)
            tracked(d, (W / 2, 648 + dy), "FOG · A CLOUD THAT SETTLES", ctx.fonts["mono_xs"],
                    (150, 180, 180, int(150 * a1)), 6, "m")
        if a2 > 0.01:
            tracked(d, (1780, 900), "画面 · 由代码生成", ctx.fonts["sans_xs"],
                    (150, 172, 176, int(150 * a2)), 4, "r")
            tracked(d, (1780, 932), "VIBE 知识大赏", ctx.fonts["mono_xs"],
                    (130, 156, 160, int(120 * a2)), 5, "r")
        return compose(base, layer)
