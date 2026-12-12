#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用参考音色（音频资源/银河小浣熊_音频.mp3）做零样本克隆配音 —— F5-TTS v1 Base"""
import argparse, os, sys, time
import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(path, **kw):
    x, sr = sf.read(strip(path), dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(x.T)), sr


def _save(path, src, sample_rate, **kw):
    arr = src.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr.T
    sf.write(path, arr, sample_rate)


def strip(path):
    return path[7:] if str(path).startswith("file://") else path


torch.set_num_threads(max(4, os.cpu_count() or 8))
torchaudio.load = _load
torchaudio.save = _save

from f5_tts.api import F5TTS  # noqa: E402

REF = os.path.join(ROOT, "work/ref24k.wav")
REF_TEXT = ("灭霸的爸爸居然叫灭建国，还有那个奇异博士，他爸竟然叫奇趣蛋，"
            "被按的都是大渣男。")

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


def trim(x, sr, thresh_db=-46.0, pad=0.05):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", default="work/clone")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fixdur", type=float, default=0.0)
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--text", default="")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)

    t0 = time.time()
    tts = F5TTS(model="F5TTS_v1_Base", device="cpu", use_ema=True)
    print("model loaded %.1fs" % (time.time() - t0), flush=True)

    idxs = [args.only - 1] if args.only else ([0] if args.test else list(range(len(LINES))))
    for i in idxs:
        t1 = time.time()
        gen_text = args.text if args.text else LINES[i]
        wav, sr, _ = tts.infer(
            ref_file=REF, ref_text=REF_TEXT, gen_text=gen_text,
            nfe_step=32, cfg_strength=2.0, speed=args.speed,
            fix_duration=(args.fixdur if args.fixdur > 0 else None), seed=1234 + i,
        )
        wav = np.asarray(wav, np.float32).squeeze()
        wav = trim(wav, sr)
        peak = np.abs(wav).max() + 1e-9
        wav = wav / peak * 0.9
        p = os.path.join(ROOT, args.out, "line%02d.wav" % (i + 1))
        sf.write(p, wav, sr)
        print("line %d  %.2fs audio  %.1fs wall  -> %s" %
              (i + 1, len(wav) / sr, time.time() - t1, p), flush=True)


if __name__ == "__main__":
    main()
