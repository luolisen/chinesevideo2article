# ChineseVideo2Article（CV2A）

ChineseVideo2Article 是一个运行在 macOS / Apple Silicon 上的本地中文视频整理工具。它把中文 Bilibili 视频转换成高保真、结构清晰、适合阅读的中文文章。

CV2A 不是 Video Summarizer。

```text
不是总结视频
而是整理视频
```

文章整理的优先级是：

```text
源信息保真 > 阅读结构 > 语言流畅度 > 简短
```

它会尽量保留原始观点、论证过程、例子、类比、定义、人名、产品名、技术名词、数字、限定条件、反例、保留意见、前因后果和信息展开顺序。模型只编辑 transcript，不负责补充外部知识、联网纠错、fact-check 或重新创作结论。

## 主链

```text
Bilibili URL
    ↓
knowledge candidate selection
    ↓
yt-dlp --format ba（audio-only）
    ↓
ffmpeg
    ↓
16 kHz mono WAV
    ↓
mlx-community/whisper-large-v3-turbo
language=zh, word_timestamps=True
    ↓
timestamped transcript.json / transcript.txt
    ↓
Whisper segments 的 token-aware chunks
    ↓
每个 chunk 独立进行 faithful restructuring
    ↓
确定性按原顺序 assembly
    ↓
article.md
    ↓
$HOME/Obsidian/Sources/CV2A mirror
```

文章生成不会把全部 chunk 再交给 LLM 做一次 global synthesis。chunk 以 Whisper segment 为最小单位，使用当前加载模型的 tokenizer 计算 chat prompt token 数；不会按“一个汉字约 N tokens”估算，也不会从中文句子中间硬切。模型上下文长度优先从当前 tokenizer/model metadata 读取，也可以用显式参数覆盖。

## 安装

项目需要 Python 3.12、`uv`、`ffmpeg`、`ffprobe` 和可执行的 `yt-dlp`。Apple Silicon 上可以这样安装：

```bash
brew install ffmpeg
printf '%s\n' "$HOME"
uv venv --python 3.12 "$HOME/ChineseVideo2Article/.venv"
uv pip install \
  --python "$HOME/ChineseVideo2Article/.venv/bin/python" \
  -r "$HOME/ChineseVideo2Article/requirements.txt"
uv pip install \
  --python "$HOME/ChineseVideo2Article/.venv/bin/python" \
  --no-deps -e "$HOME/ChineseVideo2Article"
export PATH="$HOME/ChineseVideo2Article/.venv/bin:$PATH"
```

首次使用会从 Hugging Face 下载本地 Whisper 和 Qwen 文章模型权重；之后使用本机缓存。默认模型是：

- ASR：`mlx-community/whisper-large-v3-turbo`
- 文章：`mlx-community/Qwen3-4B-Instruct-2507-4bit`
- ASR language：固定为 `zh`
- 文章运行时：`mlx-lm==0.31.3`
- `yt-dlp`：本项目验证版本 `2026.08.19`

如果 `yt-dlp`、`ffmpeg`、`ffprobe` 或 Python MLX 依赖缺失，批处理会在开始前明确失败。单个任务的 yt-dlp 失败会保留真实 stdout/stderr 到该 task 的 run 中；CV2A 不会静默 fallback 到完整视频下载，也不会绕过登录、风控或付费限制。

## CLI

检查实际参数：

```bash
cv2a --help
```

处理一个 URL：

```bash
cv2a "https://www.bilibili.com/video/..."
```

知识库候选池选择：

```bash
cv2a "URL" --knowledge include
cv2a "URL" --knowledge exclude
```

未显式传入 `--knowledge` 时，交互式 CLI 会在调用 yt-dlp 前询问 `Y/N/C`。选择 `C` 会取消当前任务，不启动 prerequisite、yt-dlp、ffmpeg、Whisper 或文章模型。非交互式 CLI 安全默认 `exclude`，并将 `knowledge_origin: non-interactive-default` 写入 run metadata。

多个 URL 默认顺序执行，不会并发下载、并发 Whisper 或并发 LLM：

```bash
cv2a "URL1" "URL2" "URL3"
```

大量 URL 使用文本文件：

```bash
cv2a --batch "$HOME/urls.txt"
```

`--knowledge include` 或 `--knowledge exclude` 在 `--batch` 模式下作用于整批 URL；batch 文本文件仍保持一行一个 URL，不增加额外语法。

批处理文件规则：

- 一行一个 URL；
- 纯空行忽略；
- 以 `#` 开头的行是注释并忽略；
- 其他行按原始顺序保留；
- 不会静默去重，重复 URL 会成为两个独立 task；
- 一个 task 失败后继续下一个 task。

批处理会显示 task 状态和结束摘要：

```text
[1/3] running stage=Source URL1
[1/3] success run=.../runs/...
[2/3] failed stage=Audio: ...
[3/3] success run=.../runs/...
Total: 3
Success: 2
Failed: 1
```

失败摘要包括 URL、失败阶段和简明原因。原始 debug 信息保存在失败 task 的 run 目录中。全局 prerequisite（例如系统没有 `ffmpeg`）缺失时会在队列开始前 fail fast。

常用参数：

```bash
# 单 URL 指定独立 run 目录
cv2a "URL" --output "$HOME/ChineseVideo2Article/runs/my-run"

# 批处理时 --output 指定 runs 根目录
cv2a --batch "$HOME/urls.txt" --output "$HOME/ChineseVideo2Article/runs"

# 只做 audio、ASR 和 transcript，但仍保存 knowledge 选择
cv2a "URL" --asr-only --knowledge exclude

# 逐 task 校验后复用缓存，并允许覆盖 article.md
cv2a "URL" --force
```

文章 token 控制参数（仅在确有需要时覆盖）：

```bash
cv2a "URL" --article-max-tokens 2048
cv2a "URL" --article-context-tokens CONTEXT_TOKENS
cv2a "URL" --article-chunk-tokens INPUT_TOKENS
```

`--force` 或显式复用已有 run 时，CV2A 会逐 task 核验 source URL、ASR model、`language=zh`、knowledge、transcript schema、segment contract 以及 16 kHz mono WAV。只有完全匹配才复用；不会仅因为 `transcript.json` 存在就直接复用。没有 `knowledge` 字段的历史 run 不会被自动当成 `exclude` 复用。

## TUI queue

不带 URL 运行会进入 Python 3.12 自带的 `curses` TUI：

```bash
cv2a
```

主页面支持：

```text
ChineseVideo2Article

Queue:
1. ○ K Source       https://...
2. ○ S Pending      https://...

[Enter] Run Queue
[A] Add URL
[D] Delete Selected
[C] Clear Queue
[Q] Quit
```

使用 `[A]` 输入 URL 后，若没有全局 `--knowledge` 参数，会立即对该 URL 询问 `Y/N/C`；取消不会把 URL 加入队列。`K` 表示 `knowledge: include`，`S` 表示 `knowledge: exclude`。每个 `BatchTask` 独立保存选择，删除任务时一起删除。运行期间显示 `Task 2 / 5` 和当前阶段：`Source`、`Audio`、`Whisper ASR`、`Transcript`、`Article`、`Obsidian`。完成后可以查看当前 article、transcript、run output、debug/details、batch summary，并用 `[N]` 建立下一批 queue。TUI 不再打开本地视频文件选择器，也没有视觉选择、截图或图像阶段。按 `[Q]` 会请求终止当前 pipeline 子进程并结束当前 queue；普通 task 失败则继续后续 task。

## 输出目录

默认项目目录和 runs 目录都是当前安装目录下的：

```text
$HOME/ChineseVideo2Article/
├── acquisition.py
├── article_generator.py
├── batch.py
├── knowledge.py
├── mlx_runtime.py
├── pipeline.py
├── source_metadata.py
├── transcript.py
├── tui.py
├── .venv/
├── runs/
└── README.md
```

每个 URL 都有独立 run，目录名来自 yt-dlp 实际返回的 title/id，并经过安全文件名处理：

```text
runs/
├── 视频标题-BVxxxx/
│   ├── metadata.json
│   ├── downloaded-audio.*
│   ├── audio-16khz-mono.wav
│   ├── transcript.json
│   ├── transcript.txt
│   ├── article_chunks.json
│   ├── article.md
│   ├── analysis_bundle.md
│   └── *.stderr.log / *.stdout.log
└── failed-xxxxxxxxxxxx/
    ├── metadata.stderr.log
    └── error.json
```

`metadata.json` 在项目 wrapper 顶层保存原始 source URL、`knowledge` 和 `knowledge_origin`；`yt_dlp` 对象仍是原始 yt-dlp metadata，不会被篡改。`transcript.json` 保留 segment timestamps 和 word timestamps。`article_chunks.json` 保存 chunk index、segment ids、源时间范围和输入 token 数，方便追溯文章生成使用了哪些连续 transcript 范围。

主 pipeline 的 audio、ASR、transcript、article 成功后，完整的 `article.md` 会复制到：

```text
$HOME/Obsidian/Sources/CV2A/<真实视频标题>.md
```

CV2A 不创建主题分类目录，也不根据文章内容决定目录。mirror 是 secondary output，目标已经存在时依次使用 `Title.md`、`Title (2).md`、`Title (3).md`，绝不静默覆盖。mirror 失败会在 bundle 和终端中显示 warning，不会把已成功的主 pipeline 判为失败。

### Source frontmatter

`run/article.md` 和 Obsidian mirror 是同一个文件内容。frontmatter 由程序根据 `metadata.json` 中 yt-dlp 的真实 metadata 确定性生成，不由文章模型或 transcript chunk 生成。示例：

```yaml
---
title: "真实视频标题"
type: source
collection: CV2A
source_type: video
platform: bilibili
source: "https://www.bilibili.com/video/BV..."
source_id: "BV..."
author:
  - "真实 UP 主"
published: 2026-08-25
created: 2026-08-25
language: zh
knowledge: include
status: raw
topics: []
tags:
  - source
  - source/cv2a
---
```

字段映射是固定的：`title > fulltitle > id`；`webpage_url > original_url > 输入 URL`；`id` 直接作为 `source_id`；`uploader > channel > creator` 作为作者；`upload_date > timestamp` 转为 `YYYY-MM-DD`（timestamp 按 UTC 日期转换）；只有 yt-dlp 明确返回 BiliBili extractor 时才写入 `platform: bilibili`。缺失或无法验证的可选字段省略，`topics` 始终为空数组。frontmatter 不写 cookie、headers、token、绝对本地路径或完整原始 metadata。

`knowledge: include` 表示允许后续 Wiki Agent 提炼 Concept/MOC；`knowledge: exclude` 表示只保留 Source。两者 acquisition、Whisper、chunked article generation 和正文完全相同，只改变 frontmatter 选择。`status` 由 CV2A 固定写为 `raw`；CV2A 不自行写入 `processed` 或 `needs_review`。后续知识编译流程负责更新状态。

进入 `Sources/CV2A` 只表示保留忠实来源文章，不表示这篇资料一定会被提炼成 Concept 或 MOC。CV2A 只生成 `type: source` 的忠实来源文章，不自动生成 Concepts、Maps、MOC、Project、主题分类或内部链接。

Obsidian 目录配置优先级为：

```text
显式 --obsidian-dir
    > CV2A_OBSIDIAN_DIR
    > $HOME/Obsidian/Sources/CV2A
```

示例：

```bash
cv2a "URL" --obsidian-dir "$HOME/Obsidian/Sources/CV2A"
```

## 环境变量

可选配置全部使用 `CV2A_` 前缀：

```text
CV2A_WHISPER_MODEL
CV2A_ARTICLE_MODEL
CV2A_ARTICLE_MAX_TOKENS
CV2A_ARTICLE_CONTEXT_TOKENS
CV2A_OBSIDIAN_DIR
```

配置只使用 `CV2A_` 前缀，也没有 Obsidian category 配置、主题子目录配置或图像选择模型参数。

## 当前限制

- 本地运行需要 Apple Silicon、Python 3.12 和 MLX 运行时；模型首次下载需要磁盘空间和网络。
- Bilibili 是否可处理由当前 yt-dlp extractor 的实际行为决定；CV2A 不写脆弱的 BV/av 正则，也不绕过平台限制。
- 当前批处理严格顺序执行，不做并发下载、并发 ASR 或并发文章模型推理。
- 当前版本只处理中文 ASR 到中文文章，不做翻译、多语言、OCR、截图、scene detection、评论、弹幕、speaker diarization、VAD、Web UI、数据库、RAG 或自动事实搜索。
- 如果 transcript 本身有 ASR 误识别，文章会保持接近 transcript，不用外部知识擅自修正。
- 没有用户指定的真实 Bilibili URL，因此本项目的正式验证包含 mock acquisition、fixture、单元测试和 smoke tests；真实 Bilibili acquisition / ASR E2E 尚未使用用户指定 URL 验证。
