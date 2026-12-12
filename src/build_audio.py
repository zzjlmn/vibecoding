#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雾 · 声音设计
参考音色: 音频资源/银河小浣熊_音频.mp3 (f0≈215Hz, 频谱质心≈2.8kHz, 轻盈偏亮)
做法:
  1) 旁白 TTS 按参考音色做微降调 + 提亮 EQ + 压缩;
  2) 用参考音频的谐波峰值做"频谱冻结"垫底 pad, 直接继承它的音色 DNA;
  3) 低频 drone + 空气噪声 + 水滴声, 全部由 numpy 合成。
输出: out/audio_mix.wav, work/timings.json
"""
import json, os, subprocess, wave
import numpy as np

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
TTS = os.path.join(ROOT, "work/tts")
OUT = os.path.join(ROOT, "out")
WORK = os.path.join(ROOT, "work")
os.makedirs(OUT, exist_ok=True)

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

INTRO = 1.30
GAPS = [1.05, 1.45, 0.95, 1.05, 0.95, 1.05, 1.25]
OUTRO = 4.6


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-2000:])
    return p.stdout


def read_wav(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != SR:
        raise ValueError("unexpected sr " + str(sr))
    return x


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def trim_silence(x, sr=SR, thresh_db=-46.0, pad=0.06):
    fl = int(0.01 * sr)
    n = len(x) // fl
    if n < 2:
        return x
    e = np.sqrt((x[: n * fl].reshape(n, fl) ** 2).mean(1))
    db = 20 * np.log10(e + 1e-9)
    idx = np.where(db > thresh_db)[0]
    if len(idx) == 0:
        return x
    a = max(0, int(idx[0] * fl - pad * sr))
    b = min(len(x), int((idx[-1] + 1) * fl + pad * sr))
    return x[a:b]


def fade(x, sr=SR, fi=0.02, fo=0.06):
    n = len(x)
    a = min(n, int(fi * sr))
    b = min(n, int(fo * sr))
    if a > 0:
        x[:a] *= np.linspace(0, 1, a) ** 1.5
    if b > 0:
        x[-b:] *= np.linspace(1, 0, b) ** 1.5
    return x


def voice_chain(i):
    """把 TTS 干声处理成与参考音色接近的旁白。"""
    src = os.path.join(TTS, "line%02d.wav" % i)
    dst = os.path.join(WORK, "voice%02d.wav" % i)
    # 参考 f0≈215Hz / TTS≈231Hz -> 0.93 降调; 用 atempo 还原时长; 提亮 2.8k 就位
    af = (
        "highpass=f=85,"
        "asetrate=44100*0.93,aresample=48000,atempo=1.0753,"
        "lowpass=f=12500,"
        "equalizer=f=320:t=q:w=1.0:g=-1.2,"
        "equalizer=f=2850:t=q:w=1.1:g=2.2,"
        "equalizer=f=6000:t=q:w=1.4:g=1.0,"
        "acompressor=threshold=0.10:ratio=2.6:attack=8:release=160:makeup=1.6,"
        "adeclick"
    )
    run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i", src,
         "-af", af, "-ac", "1", "-ar", str(SR), dst])
    return dst


def reverb(x, sr=SR, decay=0.55, wet=0.14, seed=3):
    """简易卷积混响: 指数衰减的低通噪声 IR。"""
    rng = np.random.default_rng(seed)
    n = int(1.8 * sr)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (decay * sr))
    # 柔化高频
    k = int(0.004 * sr)
    ir = np.convolve(ir, np.ones(k, np.float32) / k, mode="same")
    ir /= np.sqrt((ir ** 2).sum())
    L = len(x) + n - 1
    nfft = 1 << (L - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[: len(x)]
    return x * (1 - wet) + y * wet


def pad_from_reference(dur, sr=SR):
    """频谱冻结: 取参考 mp3 的谐波峰, 生成继承其音色的长音 pad。"""
    ref = read_wav(os.path.join(WORK, "ref48k.wav"))
    seg = ref[int(1.2 * sr): int(1.2 * sr) + int(1.4 * sr)]
    w = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * w, 65536))
    freqs = np.fft.rfftfreq(65536, 1 / sr)
    # 在 80Hz-4kHz 内找局部峰值
    peaks = []
    for k in range(2, len(spec) - 2):
        if freqs[k] < 70 or freqs[k] > 4200:
            continue
        if spec[k] > spec[k - 1] and spec[k] >= spec[k + 1] and spec[k] > spec.max() * 0.06:
            peaks.append((freqs[k], spec[k]))
    peaks.sort(key=lambda p: -p[1])
    peaks = peaks[:48]
    rng = np.random.default_rng(11)
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n, np.float32)
    for k, (f, a) in enumerate(peaks):
        f2 = f * 0.5  # 降八度, 变成和声垫
        if f2 < 40:
            continue
        lfo = 1 + 0.35 * np.sin(2 * np.pi * (0.031 + 0.013 * (k % 7)) * t + rng.random() * 6.28)
        y += (a / peaks[0][1]) ** 0.7 * 0.09 * lfo * np.sin(2 * np.pi * f2 * t + rng.random() * 6.28)
    # 整体缓慢起伏 + 低通
    env = 0.55 + 0.45 * np.sin(2 * np.pi * t / dur * 1.5 - 1.2) ** 2
    y *= env
    k = int(0.002 * sr)
    y = np.convolve(y, np.ones(k, np.float32) / k, mode="same")
    y = np.tanh(y * 0.9) * 0.5
    return y.astype(np.float32)


def pink_noise(n, sr=SR, seed=5):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)
    S = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = 1
    S *= 1 / np.sqrt(f)
    S[f < 50] *= 0
    S[f > 2600] *= 0
    y = np.fft.irfft(S, n).astype(np.float32)
    return y / (np.abs(y).max() + 1e-9)


def main():
    # 参考音频统一采样率
    run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i",
         os.path.join(ROOT, "音频资源/银河小浣熊_音频.mp3"),
         "-ac", "1", "-ar", str(SR), os.path.join(WORK, "ref48k.wav")])

    # 1. 旁白
    voices = []
    durs = []
    for i in range(1, 9):
        p = voice_chain(i)
        x = trim_silence(read_wav(p))
        x = fade(x, fi=0.03, fo=0.12)
        voices.append(x)
        durs.append(len(x) / SR)

    starts = []
    t = INTRO
    for i, d in enumerate(durs):
        starts.append(round(t, 3))
        t += d + (GAPS[i] if i < len(GAPS) else 0)
    total = round(t + OUTRO, 3)

    timing = {
        "total": total,
        "fps": 30,
        "lines": [
            {"i": i + 1, "text": LINES[i], "start": starts[i],
             "end": round(starts[i] + durs[i], 3), "dur": round(durs[i], 3)}
            for i in range(8)
        ],
    }
    with open(os.path.join(WORK, "timings.json"), "w") as f:
        json.dump(timing, f, ensure_ascii=False, indent=2)
    print(json.dumps(timing, ensure_ascii=False, indent=1))

    n = int(total * SR) + SR // 2
    voice = np.zeros(n, np.float32)
    for i, x in enumerate(voices):
        s = int(starts[i] * SR)
        voice[s: s + len(x)] += x
    voice = reverb(voice, wet=0.13, decay=0.5)

    # 2. 氛围
    t = np.arange(n) / SR
    pad = np.zeros(n, np.float32)
    src = pad_from_reference(total + 3)
    pad[: len(src)] += src[:n]

    # 低频 drone: D1/D2/A2
    drone = (
        0.20 * np.sin(2 * np.pi * 36.71 * t)
        + 0.12 * np.sin(2 * np.pi * 73.42 * t + 0.4)
        + 0.07 * np.sin(2 * np.pi * 110.0 * t + 1.1)
        + 0.05 * np.sin(2 * np.pi * 146.83 * t + 2.0)
    )
    drone *= 0.55 + 0.45 * np.sin(2 * np.pi * t / total * 0.8)
    # 空气
    air = pink_noise(n) * 0.035
    air_env = np.clip(np.sin(np.pi * t / total), 0, 1) ** 0.7
    air *= air_env

    # 水滴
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
        drops[s: s + L] += 0.05 * tone.astype(np.float32)

    bed = pad * 0.55 + drone.astype(np.float32) * 0.5 + air + drops

    # 3. 旁白闪避
    env_len = int(0.04 * SR)
    vpow = np.sqrt(np.convolve(voice ** 2, np.ones(env_len, np.float32) / env_len, "same"))
    duck = 1.0 - 0.55 * np.clip(vpow / (vpow.max() + 1e-9) * 3.2, 0, 1)
    k = int(0.25 * SR)
    duck = np.convolve(duck, np.ones(k, np.float32) / k, "same")
    bed *= duck

    mix = voice * 1.12 + bed * 0.52
    # 尾部淡出
    fo = int(2.2 * SR)
    mix[-fo:] *= np.linspace(1, 0, fo) ** 1.6
    # 母带: 温和饱和
    mix = np.tanh(mix * 1.05) * 0.92
    mix /= max(1e-9, np.abs(mix).max()) / 0.95
    write_wav(os.path.join(OUT, "audio_mix_raw.wav"), mix)

    # 统一响度 -14 LUFS
    run([FF, "-y", "-hide_banner", "-loglevel", "error", "-i",
         os.path.join(OUT, "audio_mix_raw.wav"),
         "-af", "loudnorm=I=-14:TP=-1.2:LRA=9", "-ar", str(SR),
         os.path.join(OUT, "audio_mix.wav")])
    print("audio done", total, "s")


if __name__ == "__main__":
    main()
