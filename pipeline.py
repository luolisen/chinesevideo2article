#!/usr/bin/env python3
"""Minimal Video -> ASR -> local visual selector -> frames pipeline.

The existing manual points JSON flow remains compatible. With no ``--points``
argument, the default path now runs one local MLX-LM selector and writes the
same points contract before extracting frames.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_SELECTOR_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MAX_VISUAL_POINTS = 8
DEFAULT_SELECTOR_MAX_TOKENS = 512
DEFAULT_ARTICLE_MAX_TOKENS = 1536
OBSIDIAN_MIRROR_DIR = Path("/Users/alan/Obsidian/E2M")


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(
            f"找不到 {name}。请先确认它在 PATH 中；macOS 可执行：brew install ffmpeg"
        )
    return path


def probe_duration(ffprobe: str, video: Path) -> float:
    result = run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise SystemExit(f"无法从 ffprobe 读取视频时长：{video}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise SystemExit(f"视频时长无效：{duration!r}")
    return duration


def extract_audio(ffmpeg: str, video: Path, audio: Path) -> None:
    run_command(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(audio),
        ]
    )


def as_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} 必须是数字")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须是数字") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} 必须是有限数字")
    return result


def normalize_word(word: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "word": str(word.get("word", "")),
        "start": as_float(word.get("start", 0.0), "word.start"),
        "end": as_float(word.get("end", 0.0), "word.end"),
    }
    if word.get("probability") is not None:
        item["probability"] = as_float(word["probability"], "word.probability")
    return item


def normalize_segments(result: dict[str, Any]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index, raw in enumerate(result.get("segments", [])):
        segment: dict[str, Any] = {
            "id": int(raw.get("id", index)),
            "start": as_float(raw.get("start", 0.0), "segment.start"),
            "end": as_float(raw.get("end", 0.0), "segment.end"),
            "text": str(raw.get("text", "")).strip(),
        }
        words = raw.get("words")
        if isinstance(words, list):
            segment["words"] = [normalize_word(word) for word in words]
        segments.append(segment)
    return segments


def write_transcript_text(path: Path, segments: list[dict[str, Any]]) -> None:
    lines = [
        f"[{segment['start']:08.2f} -> {segment['end']:08.2f}] {segment['text']}"
        for segment in segments
        if segment["text"]
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_selection_prompt(
    path: Path,
    video: Path,
    duration: float,
    segments: list[dict[str, Any]],
) -> None:
    transcript_lines = [
        f"- [start_s={s['start']:.2f}, end_s={s['end']:.2f}] {s['text']}"
        for s in segments
        if s["text"]
    ]
    content = f"""# English2Meaning visual-point selection

Input video: `{video}`
Duration: `{duration:.3f}` seconds

Choose at most {MAX_VISUAL_POINTS} moments where the spoken transcript alone is
unlikely to recover important visual information. Prefer charts, diagrams,
screen/UI changes, code, slides, maps, drop-down menus, interfaces, logos, or
explicit references such as \"as you can see\", \"on the left\", or \"this shows\".
Treat those concrete visual terms as strong cues. Do not select ordinary narration just because it is
interesting. Use the numeric seconds printed in the transcript; do not convert
them to MM:SS. Use the time inside the relevant transcript segment; the local
script will extract frames at that time minus 2 seconds, at that time, and plus
2 seconds. Read the entire transcript before answering and do not stop after
the first point. A visual point needs a concrete on-screen artifact or visual
transition that spoken words do not fully recover; abstract explanations and
general narration are not enough. When a segment introduces a concrete visual
object, prefer that segment's `start_s`.

Return only a JSON array. Every item must use this exact shape:

```json
[
  {{"time_s": 72.84, "reason": "The API waiter diagram is likely visible.", "confidence": 0.9}}
]
```

`time_s` must be between 0 and {duration:.3f}. `confidence` is optional and
must be between 0 and 1. If no visual point is justified, return `[]`.

## Timestamped transcript (all times are numeric seconds)

""" + "\n".join(transcript_lines) + "\n"
    path.write_text(content, encoding="utf-8")


def normalize_points(raw: Any, duration: float) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        raw = raw.get("points")
    if not isinstance(raw, list):
        raise ValueError("visual points JSON 必须是数组，或包含 points 数组的对象")
    if len(raw) > MAX_VISUAL_POINTS:
        raise ValueError(f"visual points 最多 {MAX_VISUAL_POINTS} 个")

    points: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index + 1} 个 visual point 不是对象")
        try:
            time_s = as_float(item.get("time_s"), f"points[{index}].time_s")
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if time_s < 0 or time_s > duration:
            raise ValueError(
                f"points[{index}].time_s={time_s} 超出视频范围 0..{duration:.3f}"
            )
        point: dict[str, Any] = {"time_s": time_s}
        if item.get("reason") is not None:
            point["reason"] = str(item["reason"])
        if item.get("confidence") is not None:
            try:
                confidence = as_float(item["confidence"], f"points[{index}].confidence")
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            if not 0 <= confidence <= 1:
                raise ValueError(f"points[{index}].confidence 必须在 0..1 之间")
            point["confidence"] = confidence
        points.append(point)
    return sorted(points, key=lambda point: point["time_s"])


def load_points(path: Path, duration: float) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法读取 visual points JSON：{path}: {exc}") from exc
    try:
        return normalize_points(raw, duration)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def parse_offsets(value: str) -> tuple[float, ...]:
    try:
        offsets = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise SystemExit("--offsets 必须是逗号分隔的数字，例如 -2,0,2") from exc
    if not offsets:
        raise SystemExit("--offsets 不能为空")
    if any(not math.isfinite(offset) for offset in offsets):
        raise SystemExit("--offsets 只能包含有限数字")
    return offsets


def frame_tag(offset: float) -> str:
    sign = "p" if offset >= 0 else "m"
    magnitude = f"{abs(offset):.2f}".replace(".", "p")
    return f"{sign}{magnitude}s"


def extract_frames(
    ffmpeg: str,
    video: Path,
    output_dir: Path,
    points: list[dict[str, Any]],
    offsets: tuple[float, ...],
    duration: float,
) -> dict[str, Any]:
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_points: list[dict[str, Any]] = []

    for point_index, point in enumerate(points, start=1):
        time_s = point["time_s"]
        frame_items: list[dict[str, Any]] = []
        for offset in offsets:
            requested_time = time_s + offset
            actual_time = min(max(requested_time, 0.0), duration)
            filename = (
                f"point-{point_index:02d}_at-{time_s:07.2f}_"
                f"offset-{frame_tag(offset)}.jpg"
            )
            target = frames_dir / filename
            run_command(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{actual_time:.3f}",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(target),
                ]
            )
            frame_items.append(
                {
                    "offset_s": offset,
                    "requested_time_s": requested_time,
                    "actual_time_s": actual_time,
                    "path": str(target.relative_to(output_dir)),
                }
            )
        manifest_points.append({**point, "frames": frame_items})

    manifest = {
        "source_video": str(video),
        "duration_s": duration,
        "offsets_s": list(offsets),
        "points": manifest_points,
    }
    (output_dir / "frames.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def mirror_article(
    article: Path,
    video: Path,
    target_dir: Path = OBSIDIAN_MIRROR_DIR,
) -> Path:
    """Copy article.md to the fixed E2M Obsidian folder without overwriting."""

    target_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    suffix = 1
    while True:
        filename = f"{stem}.md" if suffix == 1 else f"{stem} ({suffix}).md"
        target = target_dir / filename
        try:
            with article.open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
        except FileExistsError:
            suffix += 1
            continue
        return target


def write_bundle(
    path: Path,
    transcript: dict[str, Any],
    manifest: dict[str, Any] | None,
    selector: dict[str, Any] | None = None,
    article: Path | None = None,
) -> None:
    lines = [
        "# English2Meaning analysis bundle",
        "",
        f"- Source video: `{transcript['source_video']}`",
        f"- Audio: `{transcript['audio_file']}`",
        f"- ASR model: `{transcript['model']}`",
        f"- Duration: `{transcript['duration_s']:.3f}` seconds",
        "",
        "## Files",
        "",
        "- `transcript.txt`: readable timestamped transcript",
        "- `transcript.json`: segment and word timestamps",
        "- `visual_selection_prompt.md`: the visual-point selection contract",
    ]
    if article is not None:
        lines.append("- `article.md`: faithful English reading article")
    if selector is not None:
        lines.extend(
            [
                "- `visual-points.json`: validated points returned by the local selector",
                "- `selector.json`: selector model and timing metadata",
            ]
        )
    if manifest is None:
        lines.extend(
            [
                "",
                "No frames were extracted in this run.",
            ]
        )
    else:
        lines.extend(["", "- `frames.json`: selected points and extracted frame paths"])
        for point in manifest["points"]:
            reason = f" — {point['reason']}" if point.get("reason") else ""
            lines.append(
                f"- point `{point['time_s']:.2f}s`{reason}: "
                + ", ".join(frame["path"] for frame in point["frames"])
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_output_dir(video: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return (Path.cwd() / "runs" / f"{video.stem}-{stamp}").resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="输入视频文件")
    parser.add_argument("--output", type=Path, help="输出目录；默认写入当前目录的 runs/")
    parser.add_argument(
        "--model",
        default=os.environ.get("E2M_WHISPER_MODEL", DEFAULT_MODEL),
        help=f"MLX Whisper 模型或本地目录（默认：{DEFAULT_MODEL}）",
    )
    parser.add_argument("--language", default="en", help="ASR 语言；默认 en")
    parser.add_argument(
        "--points",
        type=Path,
        help="手工提供的既有 visual points JSON；省略时默认自动运行本地 selector",
    )
    parser.add_argument(
        "--selector-model",
        default=os.environ.get("E2M_SELECTOR_MODEL", DEFAULT_SELECTOR_MODEL),
        help=f"MLX-LM selector 模型或本地目录（默认：{DEFAULT_SELECTOR_MODEL}）",
    )
    parser.add_argument(
        "--selector-max-tokens",
        type=int,
        default=DEFAULT_SELECTOR_MAX_TOKENS,
        help=f"selector 最大生成 token 数（默认：{DEFAULT_SELECTOR_MAX_TOKENS}）",
    )
    parser.add_argument(
        "--article-max-tokens",
        type=int,
        default=DEFAULT_ARTICLE_MAX_TOKENS,
        help=f"article 最大生成 token 数（默认：{DEFAULT_ARTICLE_MAX_TOKENS}）",
    )
    parser.add_argument(
        "--no-selector",
        action="store_true",
        help="只完成音频、ASR 和 prompt，不运行本地 selector 或截帧",
    )
    parser.add_argument(
        "--asr-only",
        action="store_true",
        help="只完成音频和 transcript；可与 --force 一起复用缓存",
    )
    parser.add_argument(
        "--selector-only",
        action="store_true",
        help="只复用已有 transcript 运行本地 selector，不截帧",
    )
    parser.add_argument(
        "--frames-only",
        action="store_true",
        help="只复用已有 transcript 和 --points 截帧，不运行 ASR",
    )
    parser.add_argument(
        "--offsets",
        default="-2,0,2",
        help="每个 visual point 附近的截图偏移秒数；默认 -2,0,2",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="允许复用非空输出目录；只会覆盖该目录内本脚本生成的文件",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.selector_only and args.points is not None:
        raise SystemExit("--selector-only 不与 --points 一起使用")
    if args.frames_only and args.points is None:
        raise SystemExit("--frames-only 必须同时提供 --points <points.json>")
    if args.frames_only and (args.selector_only or args.asr_only or args.no_selector):
        raise SystemExit("--frames-only 不能与 --selector-only、--asr-only 或 --no-selector 一起使用")
    if args.selector_only and (args.asr_only or args.no_selector):
        raise SystemExit("--selector-only 不能与 --asr-only 或 --no-selector 一起使用")
    if args.asr_only and args.points is not None:
        raise SystemExit("--asr-only 不与 --points 一起使用")
    if args.no_selector and args.points is not None:
        raise SystemExit("--no-selector 不与 --points 一起使用")
    if args.selector_max_tokens < 1:
        raise SystemExit("--selector-max-tokens 必须是正整数")
    if args.article_max_tokens < 1:
        raise SystemExit("--article-max-tokens 必须是正整数")
    if args.selector_only or args.frames_only:
        if not args.force:
            raise SystemExit("--selector-only 和 --frames-only 都要求 --force，以明确复用已有输出")

    video = args.video.expanduser().resolve()
    if not video.is_file():
        raise SystemExit(f"找不到输入视频：{video}")

    output_dir = build_output_dir(video, args.output)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise SystemExit(f"输出目录非空：{output_dir}；换一个目录或加 --force")
    output_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = require_binary("ffmpeg")
    ffprobe = require_binary("ffprobe")
    duration = probe_duration(ffprobe, video)
    audio = output_dir / "audio-16khz-mono.wav"
    transcript_json_path = output_dir / "transcript.json"
    transcript_text_path = output_dir / "transcript.txt"
    prompt_path = output_dir / "visual_selection_prompt.md"

    transcript: dict[str, Any] | None = None
    elapsed = 0.0
    can_reuse = args.force and transcript_json_path.is_file() and audio.is_file()
    if can_reuse:
        try:
            candidate = json.loads(transcript_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            candidate = None
        if (
            isinstance(candidate, dict)
            and candidate.get("source_video") == str(video)
            and candidate.get("model") == args.model
            and candidate.get("language") == args.language
            and isinstance(candidate.get("segments"), list)
        ):
            transcript = candidate
            duration = float(candidate["duration_s"])
            print("[1/6] 复用输出目录中已有的音频和 transcript", flush=True)

    if (args.selector_only or args.frames_only) and transcript is None:
        raise SystemExit(
            "输出目录中没有可复用的 transcript/audio，先完成一次普通运行后再使用该调试模式"
        )

    if transcript is None:
        print(f"[1/6] 提取音频：{audio}", flush=True)
        extract_audio(ffmpeg, video, audio)

        try:
            import mlx_whisper
        except ImportError as exc:
            raise SystemExit(
                "当前 Python 环境没有 mlx-whisper。请执行："
                "uv pip install --python /Users/alan/English2Meaning/.venv/bin/python mlx-whisper"
            ) from exc

        print(f"[2/6] 本地 ASR：{args.model}", flush=True)
        started = time.monotonic()
        result = mlx_whisper.transcribe(
            str(audio),
            path_or_hf_repo=args.model,
            language=args.language,
            word_timestamps=True,
            verbose=False,
        )
        elapsed = time.monotonic() - started
        segments = normalize_segments(result)
        transcript = {
            "source_video": str(video),
            "audio_file": str(audio),
            "model": args.model,
            "language": result.get("language", args.language),
            "duration_s": duration,
            "asr_elapsed_s": round(elapsed, 3),
            "segments": segments,
        }
        transcript_json_path.write_text(
            json.dumps(transcript, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_transcript_text(transcript_text_path, segments)
    else:
        segments = transcript["segments"]
        elapsed = float(transcript.get("asr_elapsed_s", 0.0))

    print(f"[3/6] 写入视觉选择 prompt：{prompt_path}", flush=True)
    write_selection_prompt(prompt_path, video, duration, segments)

    selector_meta: dict[str, Any] | None = None
    manifest = None
    article_file: Path | None = None
    selector_runtime = None
    if args.asr_only or args.no_selector:
        write_bundle(output_dir / "analysis_bundle.md", transcript, manifest)
        print("[4/6] 已按调试模式停止：未运行 selector、article，也未截帧", flush=True)
        print(f"完成：{output_dir}", flush=True)
        print(f"transcript segments: {len(segments)}; ASR seconds: {elapsed:.2f}", flush=True)
        return 0

    if args.points is not None:
        points = load_points(args.points.expanduser().resolve(), duration)
        print(
            f"[4/6] 使用 points JSON：{len(points)} 个点",
            flush=True,
        )
    else:
        try:
            from selector import LocalSelector, SelectorError, parse_json_value
        except ImportError as exc:
            raise SystemExit(f"无法导入本地 selector：{exc}") from exc

        print(f"[4/6] 本地 visual selector：{args.selector_model}", flush=True)
        selector_started = time.monotonic()
        try:
            selector = LocalSelector(args.selector_model)
        except SelectorError as exc:
            raise SystemExit(str(exc)) from exc
        selector_runtime = selector.runtime_session

        points = None
        last_error = "未知错误"
        generate_elapsed = 0.0
        attempts = 0
        prompt_text = prompt_path.read_text(encoding="utf-8")
        for attempt in (1, 2):
            attempts = attempt
            request = prompt_text
            if attempt == 2:
                request += (
                    "\n\nYour previous response failed validation. Correct it now. "
                    "Return only a JSON array using the exact existing points schema. "
                    f"Validation error: {last_error}\n"
                    f"Previous response:\n{raw_output[:4000]}\n"
                )
            raw_output = ""
            try:
                generation_started = time.monotonic()
                raw_output = selector.generate(request, args.selector_max_tokens)
                generate_elapsed += time.monotonic() - generation_started
                payload = parse_json_value(raw_output)
                points = normalize_points(payload, duration)
                break
            except (SelectorError, ValueError) as exc:
                last_error = str(exc)
                if attempt == 1:
                    print(f"selector 输出未通过轻量校验，进行一次重试：{last_error}", flush=True)
                else:
                    raise SystemExit(f"selector 两次输出都未通过校验：{last_error}") from exc

        assert points is not None
        selector_elapsed = time.monotonic() - selector_started
        selector_meta = {
            "model": selector.model_id,
            "runtime": f"mlx-lm {selector.runtime}",
            "load_elapsed_s": round(selector.load_elapsed_s, 3),
            "generate_elapsed_s": round(generate_elapsed, 3),
            "elapsed_s": round(selector_elapsed, 3),
            "attempts": attempts,
            "points_count": len(points),
        }
        (output_dir / "visual-points.json").write_text(
            json.dumps(points, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "selector.json").write_text(
            json.dumps(selector_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"selector points: {len(points)}; elapsed: {selector_elapsed:.2f}s",
            flush=True,
        )

    if args.selector_only:
        article_file = (output_dir / "article.md") if (output_dir / "article.md").is_file() else None
        write_bundle(output_dir / "analysis_bundle.md", transcript, manifest, selector_meta, article_file)
        print("[5/6] 已按调试模式停止：未生成 article，也未截帧", flush=True)
        print(f"完成：{output_dir}", flush=True)
        print(f"transcript segments: {len(segments)}; ASR seconds: {elapsed:.2f}", flush=True)
        print(f"visual points: {len(points)}", flush=True)
        return 0

    if not args.frames_only:
        try:
            from article_generator import ArticleGenerator, SelectorError
        except ImportError as exc:
            raise SystemExit(f"无法导入 article generator：{exc}") from exc

        article_path = output_dir / "article.md"
        print(f"[5/6] 生成 faithful reading article：{article_path}", flush=True)
        article_started = time.monotonic()
        try:
            article_generator = ArticleGenerator(args.selector_model, runtime=selector_runtime)
            article_text = article_generator.write_article(
                transcript_text_path,
                article_path,
                max_tokens=args.article_max_tokens,
                overwrite=args.force,
            )
        except (SelectorError, ValueError) as exc:
            raise SystemExit(f"article 生成失败：{exc}") from exc
        article_file = article_path
        print(
            f"article chars: {len(article_text)}; elapsed: {time.monotonic() - article_started:.2f}s",
            flush=True,
        )

    offsets = parse_offsets(args.offsets)
    print(
        f"[6/6] 定点截帧：{len(points)} 个点 × {len(offsets)} 张",
        flush=True,
    )
    try:
        manifest = extract_frames(
            ffmpeg,
            video,
            output_dir,
            points,
            offsets,
            duration,
        )
    finally:
        if article_file is not None:
            try:
                obsidian_path = mirror_article(article_file, video)
            except (OSError, shutil.Error) as exc:
                print(f"[Obsidian] failed: {exc}", flush=True)
            else:
                print(f"[Obsidian] success: {obsidian_path}", flush=True)
    write_bundle(output_dir / "analysis_bundle.md", transcript, manifest, selector_meta, article_file)

    print(f"完成：{output_dir}", flush=True)
    print(f"transcript segments: {len(segments)}; ASR seconds: {elapsed:.2f}", flush=True)
    frame_count = sum(len(point["frames"]) for point in manifest["points"])
    print(f"visual points: {len(points)}; frames: {frame_count}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        print(f"外部命令失败（退出码 {exc.returncode}）：{detail}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
