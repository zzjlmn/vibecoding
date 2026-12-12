# 媒体文件清单

本仓库提交的媒体文件、规格与校验值。生成时间：2026-12-13。

## 1. 成片

### `out/fog_vibe_wide_16x9.mp4` — 横屏主版本

| 项 | 值 |
| --- | --- |
| 时长 | 35.70 s |
| 分辨率 | 1920 × 1080 |
| 帧率 | 30 fps |
| 视频 | H.264 High，yuv420p，≈12.6 Mbps |
| 音频 | AAC-LC，48 kHz 单声道，117 kbps，**纯人声无背景音** |
| 响度 | -16.8 LUFS / True Peak -1.5 dBFS |
| 大小 | 56,831,560 B（≈54.2 MiB） |
| SHA-256 | `f2b79ba266d6b277928b51674d9dda71110582b5e8a89f074b5ab4cd974225cc` |

### `out/fog_vibe_v3_9x16.mp4` — 竖屏主版本

| 项 | 值 |
| --- | --- |
| 时长 | 35.70 s |
| 分辨率 | 1080 × 1920 |
| 帧率 | 30 fps |
| 视频 | H.264 High，yuv420p，≈13.9 Mbps |
| 音频 | AAC-LC，48 kHz 单声道，117 kbps，**纯人声无背景音** |
| 响度 | -16.8 LUFS / True Peak -1.5 dBFS |
| 大小 | 62,655,356 B（≈59.8 MiB） |
| SHA-256 | `54ca57a4aea25fbc5ef7ad2ec722d78c374be1729d91ee28c9f6805cd0f82f12` |

## 2. 音频

### `out/audio_voice_v3.wav` — 纯人声轨

| 项 | 值 |
| --- | --- |
| 时长 | 36.70 s（含尾部留白） |
| 采样率 | 48 kHz，单声道，16-bit PCM |
| 响度 | -16.7 LUFS |
| 大小 | 3,523,566 B |
| SHA-256 | `940d4ccda10ce2b5de212f772f1058f4fe13faaa1614fd7138789252bafe6f56` |

### `音频资源/银河小浣熊_音频.mp3` — 音色参考

| 项 | 值 |
| --- | --- |
| 时长 | 8.06 s |
| 编码 | MP3，44.1 kHz 立体声，145 kbps |
| 用途 | F5-TTS 零样本克隆的音色参考；内容为合成 TTS 样本，不出现在成片中 |
| 大小 | 147,396 B |
| SHA-256 | `fdedd4eac47f27930a2fb4860e522003ee84dd6b2ab39a0880675de7ab33bef4` |

## 3. 封面与字幕

| 文件 | 大小 | SHA-256 |
| --- | --- | --- |
| `out/cover_wide.png` | 1,434,641 B | `95d5eda4efe8ff2fc4767cc45ee9cb9d1db5ec259fe3bc165a00e824c4798947` |
| `out/cover_v3.png` | 1,656,108 B | `e8830f70a7742673046fcf3e79f7ec6c075072fbd14bed91c5535a092bee280e` |
| `out/fog_vibe_wide.srt` | 1,151 B | `d8f79775767e15b618c86b86738e3f624b9a569497692bdd50fc904fdaab1a92` |
| `out/fog_vibe_v3.srt` | 714 B | `36496436aa32119d41864bb11f0dd6b87007c1764034023d30bf6a774fbee9b2` |

## 4. 校验方法

```bash
# 校验文件完整性
shasum -a 256 out/fog_vibe_wide_16x9.mp4 out/fog_vibe_v3_9x16.mp4 out/audio_voice_v3.wav

# 查看成片规格
ffprobe -hide_banner out/fog_vibe_wide_16x9.mp4

# 查看响度
ffmpeg -hide_banner -i out/fog_vibe_wide_16x9.mp4 -filter_complex ebur128=peak=true -f null -
```

## 5. 体积说明

- 仓库未启用 Git LFS；两条 1080p 成片均小于 GitHub 单文件 100 MB 上限，因此直接提交。
- 未提交的历史版本（v1 / v2 / v2 voice）与 `work/` 中间产物见 `.gitignore`；
  如需归档，建议使用 Release 附件或启用 Git LFS。
