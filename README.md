# English2Meaning

一个控制复杂度的本地最小链路：

```text
Video -> ffmpeg 音频 -> MLX Whisper 带时间戳 transcript
      -> LLM visual-points JSON -> ffmpeg 定点截图
      -> transcript + frames
```

最终运行时只保留一个 ASR：`mlx-community/whisper-large-v3-turbo`。
没有加入 VAD、speaker diarization、OCR、scene detection、frame dedup 或独立视觉模型。

## 当前实测环境

- macOS 26.6.2 / Apple Silicon arm64 / 16 GB RAM
- Python 3.12.14（`uv` 创建）
- Homebrew `ffmpeg 9.0.1`
- `mlx-whisper 0.4.3` / `mlx 0.32.1`
- PyTorch MPS 可用；最终运行脚本不依赖 PyTorch API

## 安装

```bash
brew install ffmpeg
uv venv --python 3.12 /Users/alan/English2Meaning/.venv
uv pip install --python /Users/alan/English2Meaning/.venv/bin/python -r /Users/alan/English2Meaning/requirements.txt
```

首次运行会从 Hugging Face 下载 `mlx-community/whisper-large-v3-turbo`，权重约 1.61 GB；之后复用本机 Hugging Face 缓存。

## 两步运行

第一步只做音频、ASR 和视觉选择 prompt：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py \
  /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video
```

把生成的 `visual_selection_prompt.md` 交给 ChatGPT 或其他 LLM，让它只返回约定的 JSON 数组；保存为 `visual-points.json`，形状如下：

```json
[
  {"time_s": 72.84, "reason": "API diagram is likely visible.", "confidence": 0.9}
]
```

第二步复用同一个输入视频和输出目录，生成每个点前后各一张截图：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py \
  /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --points /path/to/visual-points.json \
  --force
```

`--force` 在已有相同视频、模型和语言的 `transcript.json` 时会复用已有 ASR 结果，只重新读取 points 并截帧。

默认偏移是 `-2,0,2` 秒；可用 `--offsets -5,0,5` 调整。脚本会拒绝超出视频范围的时间点，不会自动添加更多候选。

## 输出

- `audio-16khz-mono.wav`：ffmpeg 抽出的 ASR 输入
- `transcript.json`：`segments[].start/end/text` 与 `segments[].words[].start/end`
- `transcript.txt`：便于阅读的带时间段文本
- `visual_selection_prompt.md`：交给 LLM 的最小选择契约
- `frames/`：定点 JPG 截图
- `frames.json`：每个点、偏移、实际截取时间和文件路径
- `analysis_bundle.md`：交给多模态模型时的文件清单

## A/B 实测记录

测试视频：YouTube `What is an API? (in 3 minutes)`，yt-dlp 元数据确认时长 205 秒；下载后的 MP4 由 ffprobe 确认时长 204.594 秒、854×480、H.264 + Opus。抽音频后为 204.593 秒、16 kHz、单声道 PCM WAV。

| 方案 | 输入 | 时间 | 结果 |
|---|---:|---:|---|
| Whisper large-v3-turbo / MLX | 204.593 s | 约 16 s | 44 segments；返回原生 segment/word timestamps；3,615 文本字符 |
| Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B | 204.593 s | 232.29 s | 607 word timestamps；3,462 文本字符；需两套权重 |

Qwen 初次使用 `max_new_tokens=512` 时出现中后段截断；按官方长音频提示提高到 2,048 后文本恢复完整，但速度和部署复杂度仍明显高于 Whisper。因此最终构建不保留 Qwen 运行时，仅保留 A/B 结果 JSON 作为记录。

## 已验证的端到端输出

`runs/e2e-api/` 是用同一测试视频、3 个 visual points、默认 `-2,0,2` 偏移生成的最终样例。它包含 transcript、prompt、points 对应的 9 张截图和 `frames.json` manifest。
本样例的 points 文件是用于验证截帧契约的测试 fixture；没有在本机额外部署 selector LLM，实际使用时把 `visual_selection_prompt.md` 交给你选择的 ChatGPT/LLM 即可。

本地测试视频、音频、模型缓存和 `runs/` 生成物只用于验证，baseline 提交中不包含这些文件；它们仍保留在本机的 `/Users/alan/English2Meaning` 目录。
