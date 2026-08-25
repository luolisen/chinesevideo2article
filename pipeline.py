#!/usr/bin/env python3
"""Bilibili URL -> audio -> Chinese ASR -> faithful article pipeline."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from acquisition import (
    AcquisitionError,
    download_audio,
    fetch_metadata,
    load_metadata,
    write_metadata,
)
from article_generator import (
    DEFAULT_ARTICLE_MAX_TOKENS,
    DEFAULT_ARTICLE_MODEL,
    ArticleGenerationError,
    ArticleGenerator,
)
from knowledge import KnowledgeValue, argparse_knowledge, validate_knowledge
from mlx_runtime import MLXRuntimeError
from source_metadata import SourceMetadata, extract_source_metadata, prepend_frontmatter
from transcript import TRANSCRIPT_SCHEMA, load_transcript, normalize_segments, write_transcript_text


DEFAULT_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_LANGUAGE = "zh"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEFAULT_OBSIDIAN_DIR = Path.home() / "Obsidian" / "Sources" / "CV2A"
DEFAULT_ARTICLE_MAX_TOKENS = int(
    os.environ.get("CV2A_ARTICLE_MAX_TOKENS", str(DEFAULT_ARTICLE_MAX_TOKENS))
)
DEFAULT_ARTICLE_MODEL = os.environ.get("CV2A_ARTICLE_MODEL", DEFAULT_ARTICLE_MODEL)
DEFAULT_WHISPER_MODEL = os.environ.get("CV2A_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
RUN_NAME_LIMIT = 120


ProgressCallback = Callable[[str, str], None]


class PipelineError(RuntimeError):
    """A task-scoped error that records the failing stage and run directory."""

    def __init__(
        self,
        stage: str,
        message: str,
        *,
        run_dir: Path | None = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.run_dir = run_dir
        self.stderr = stderr


@dataclass
class PipelineResult:
    source_url: str
    run_dir: Path
    article_path: Path | None
    transcript_path: Path
    obsidian_path: Path | None
    obsidian_error: str | None = None
    reused_transcript: bool = False


def resolve_obsidian_dir(
    explicit: Path | None = None,
    *,
    environ: dict[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Resolve explicit CLI, environment, then the default Source directory."""

    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    environment = os.environ if environ is None else environ
    configured = environment.get("CV2A_OBSIDIAN_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    base = (home or Path.home()).expanduser().resolve()
    return base / "Obsidian" / "Sources" / "CV2A"


def default_obsidian_dir() -> Path:
    return resolve_obsidian_dir()


def safe_filename(value: str, *, fallback: str = "video", limit: int = RUN_NAME_LIMIT) -> str:
    cleaned = re.sub(r"[\x00-\x1f\\/:*?\"<>|]", "_", str(value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = cleaned or fallback
    return cleaned[:limit].rstrip(" .") or fallback


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise PipelineError(
            "Prerequisite",
            f"找不到 {name}。请先安装并确保它在 PATH 中。",
        )
    return path


def check_prerequisites(*, verify_python: bool = True) -> dict[str, str]:
    """Fail fast for global prerequisites before a batch starts."""

    missing: list[str] = []
    binaries: dict[str, str] = {}
    for name in ("yt-dlp", "ffmpeg", "ffprobe"):
        path = shutil.which(name)
        if path is None:
            missing.append(name)
        else:
            binaries[name] = path
    if verify_python:
        for module in ("mlx_whisper", "mlx_lm"):
            if importlib.util.find_spec(module) is None:
                missing.append(f"Python module {module}")
    if missing:
        raise PipelineError(
            "Prerequisite",
            "全局 prerequisite 缺失：" + ", ".join(missing),
        )
    return binaries


def _write_command_logs(output_dir: Path, prefix: str, stdout: str, stderr: str) -> None:
    (output_dir / f"{prefix}.stdout.log").write_text(stdout, encoding="utf-8")
    (output_dir / f"{prefix}.stderr.log").write_text(stderr, encoding="utf-8")


def run_external(
    command: list[str],
    *,
    output_dir: Path,
    log_prefix: str,
    stage: str,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    _write_command_logs(output_dir, log_prefix, result.stdout, result.stderr)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip() or "无 stderr/stdout 输出"
        raise PipelineError(
            stage,
            f"外部命令失败（退出码 {result.returncode}）：{detail}",
            run_dir=output_dir,
            stderr=result.stderr,
        )
    return result


def probe_duration(ffprobe: str, audio: Path, output_dir: Path) -> float:
    result = run_external(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio),
        ],
        output_dir=output_dir,
        log_prefix="audio-probe",
        stage="Audio",
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise PipelineError("Audio", f"ffprobe 没有返回有效音频时长：{result.stdout!r}", run_dir=output_dir) from exc
    if duration <= 0:
        raise PipelineError("Audio", f"音频时长无效：{duration!r}", run_dir=output_dir)
    return duration


def normalize_audio(ffmpeg: str, source_audio: Path, target_audio: Path, output_dir: Path) -> None:
    run_external(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_audio),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target_audio),
        ],
        output_dir=output_dir,
        log_prefix="audio-normalize",
        stage="Audio",
    )


def build_run_name(metadata: dict[str, Any], source_url: str) -> str:
    raw_metadata = metadata.get("yt_dlp", metadata)
    source_metadata = extract_source_metadata(raw_metadata, source_url)
    title = safe_filename(source_metadata.title)
    identifier = safe_filename(
        source_metadata.source_id
        or hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12],
        fallback="source",
    )
    return safe_filename(f"{title}-{identifier}")


def _unique_run_dir(root: Path, name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / name
    if not candidate.exists() or not any(candidate.iterdir()):
        return candidate
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return root / safe_filename(f"{name}-{stamp}-{uuid.uuid4().hex[:6]}")


def _failure_dir(root: Path, source_url: str) -> Path:
    short_hash = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12]
    return _unique_run_dir(root, f"failed-{short_hash}")


def _record_error(run_dir: Path | None, error: PipelineError) -> None:
    if run_dir is None:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "cv2a.error.v1",
        "stage": error.stage,
        "message": str(error),
        "stderr": error.stderr,
    }
    (run_dir / "error.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if error.stderr:
        (run_dir / "failure.stderr.log").write_text(error.stderr, encoding="utf-8")


def _cached_transcript_matches(
    run_dir: Path,
    source_url: str,
    whisper_model: str,
    language: str,
    knowledge: str | None = None,
) -> bool:
    try:
        metadata = load_metadata(run_dir / "metadata.json")
        transcript = load_transcript(run_dir / "transcript.json")
    except (OSError, ValueError):
        return False
    return (
        metadata.get("source_url") == source_url
        and transcript.get("source_url") == source_url
        and transcript.get("model") == whisper_model
        and transcript.get("language") == language
        and (knowledge is None or metadata.get("knowledge") == knowledge)
        and (run_dir / "audio-16khz-mono.wav").is_file()
        and (run_dir / "transcript.txt").is_file()
    )


def find_cached_run(
    root: Path,
    source_url: str,
    whisper_model: str,
    language: str,
    knowledge: str | None = None,
) -> Path | None:
    if not root.is_dir():
        return None
    for candidate in sorted(root.iterdir()):
        if candidate.is_dir() and not candidate.name.startswith("."):
            if _cached_transcript_matches(candidate, source_url, whisper_model, language, knowledge):
                return candidate
    return None


def _load_existing_metadata(run_dir: Path) -> dict[str, Any]:
    try:
        return load_metadata(run_dir / "metadata.json")
    except ValueError as exc:
        raise PipelineError("Source", str(exc), run_dir=run_dir) from exc


def _prepare_run(
    source_url: str,
    *,
    output_dir: Path | None,
    output_root: Path,
    force: bool,
    whisper_model: str,
    language: str,
    knowledge: KnowledgeValue,
    knowledge_origin: str,
    ytdlp: str,
) -> tuple[Path, dict[str, Any], bool]:
    if output_dir is not None:
        run_dir = output_dir.expanduser().resolve()
        if run_dir.exists() and any(run_dir.iterdir()):
            if not force:
                raise PipelineError(
                    "Source",
                    f"输出目录非空：{run_dir}；换一个目录或加 --force",
                    run_dir=run_dir,
                )
            if not _cached_transcript_matches(
                run_dir, source_url, whisper_model, language, knowledge
            ):
                raise PipelineError(
                    "Source",
                    "已有 run 不满足 source URL/ASR model/language/transcript contract，拒绝静默复用",
                    run_dir=run_dir,
                )
            return run_dir, _load_existing_metadata(run_dir), True
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            metadata = fetch_metadata(source_url, run_dir, ytdlp=ytdlp)
            write_metadata(
                run_dir / "metadata.json",
                source_url,
                metadata,
                knowledge=knowledge,
                knowledge_origin=knowledge_origin,
            )
        except AcquisitionError as exc:
            error = PipelineError(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr)
            _record_error(run_dir, error)
            raise error from exc
        return run_dir, load_metadata(run_dir / "metadata.json"), False

    output_root.mkdir(parents=True, exist_ok=True)
    if force:
        cached = find_cached_run(output_root, source_url, whisper_model, language, knowledge)
        if cached is not None:
            return cached, _load_existing_metadata(cached), True

    staging = output_root / f".cv2a-staging-{hashlib.sha256(source_url.encode()).hexdigest()[:12]}-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        metadata = fetch_metadata(source_url, staging, ytdlp=ytdlp)
        write_metadata(
            staging / "metadata.json",
            source_url,
            metadata,
            knowledge=knowledge,
            knowledge_origin=knowledge_origin,
        )
    except AcquisitionError as exc:
        failed = _failure_dir(output_root, source_url)
        shutil.move(str(staging), str(failed))
        error = PipelineError(exc.stage, str(exc), run_dir=failed, stderr=exc.stderr)
        _record_error(failed, error)
        raise error from exc
    run_dir = _unique_run_dir(output_root, build_run_name(metadata={"yt_dlp": metadata}, source_url=source_url))
    shutil.move(str(staging), str(run_dir))
    return run_dir, load_metadata(run_dir / "metadata.json"), False


def mirror_article(article: Path, source_metadata: SourceMetadata, target_dir: Path) -> Path:
    """Mirror the complete run article using its real title, without overwrite."""

    target_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_filename(source_metadata.title)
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
    *,
    source_url: str,
    source_metadata: SourceMetadata,
    knowledge_origin: str,
    transcript: dict[str, Any],
    article: Path | None,
    article_chunks: Path | None,
    obsidian_path: Path | None,
    obsidian_error: str | None,
    reused_transcript: bool,
) -> None:
    lines = [
        "# ChineseVideo2Article run",
        "",
        f"- Source URL: `{source_url}`",
        f"- Title: `{source_metadata.title}`",
        f"- ASR model: `{transcript['model']}`",
        f"- Language: `{transcript['language']}`",
        f"- Knowledge: `{source_metadata.knowledge}` (origin: `{knowledge_origin}`)",
        f"- Duration: `{float(transcript['duration_s']):.3f}` seconds",
        f"- Reused transcript: `{str(reused_transcript).lower()}`",
        "",
        "## Files",
        "",
        "- `metadata.json`: real metadata returned by yt-dlp",
        "- `downloaded-audio.*`: audio-only source downloaded by yt-dlp",
        "- `audio-16khz-mono.wav`: ffmpeg-normalized ASR input",
        "- `transcript.json`: timestamped segment and word transcript",
        "- `transcript.txt`: readable timestamped transcript",
    ]
    if article is not None:
        lines.append("- `article.md`: deterministic Source frontmatter + chunked, faithful Chinese article")
    if article_chunks is not None:
        lines.append("- `article_chunks.json`: deterministic chunk/time traceability")
    if obsidian_path is not None:
        lines.append(f"- Obsidian mirror: `{obsidian_path}`")
    if obsidian_error:
        lines.extend(["", f"- Obsidian mirror warning: `{obsidian_error}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit(progress: ProgressCallback | None, stage: str, detail: str) -> None:
    print(f"[{stage}] {detail}", flush=True)
    if progress:
        progress(stage, detail)


def process_url(
    source_url: str,
    *,
    output_dir: Path | None = None,
    output_root: Path | None = None,
    force: bool = False,
    asr_only: bool = False,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    article_model: str = DEFAULT_ARTICLE_MODEL,
    article_max_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
    article_context_tokens: int | None = None,
    article_chunk_tokens: int | None = None,
    obsidian_dir: Path | None = None,
    knowledge: str = "exclude",
    knowledge_origin: str = "non-interactive-default",
    binaries: dict[str, str] | None = None,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    source_url = source_url.strip()
    if not source_url:
        raise PipelineError("Source", "URL 不能为空")
    if output_dir is not None and output_root is not None:
        raise PipelineError("Source", "output_dir 与 output_root 不能同时指定")
    if article_max_tokens < 1:
        raise PipelineError("Article", "文章最大生成 token 数必须是正整数")
    try:
        selected_knowledge = validate_knowledge(knowledge)
    except ValueError as exc:
        raise PipelineError("Knowledge", str(exc)) from exc
    binaries = binaries or check_prerequisites()
    root = output_root.expanduser().resolve() if output_root else DEFAULT_RUNS_DIR
    output_dir = output_dir.expanduser().resolve() if output_dir else None

    try:
        emit(progress, "Source", "读取 yt-dlp metadata")
        run_dir, metadata, reused = _prepare_run(
            source_url,
            output_dir=output_dir,
            output_root=root,
            force=force,
            whisper_model=whisper_model,
            language=DEFAULT_LANGUAGE,
            knowledge=selected_knowledge,
            knowledge_origin=knowledge_origin,
            ytdlp=binaries["yt-dlp"],
        )
        emit(progress, "Source", f"run: {run_dir}")
        try:
            source_metadata = extract_source_metadata(
                metadata["yt_dlp"], source_url, knowledge=selected_knowledge
            )
        except (KeyError, ValueError) as exc:
            raise PipelineError("Source", str(exc), run_dir=run_dir) from exc

        audio = run_dir / "audio-16khz-mono.wav"
        transcript_json = run_dir / "transcript.json"
        transcript_text = run_dir / "transcript.txt"
        reused_transcript = reused and _cached_transcript_matches(
            run_dir, source_url, whisper_model, DEFAULT_LANGUAGE, selected_knowledge
        )
        if reused_transcript:
            transcript_payload = load_transcript(transcript_json)
            segments = transcript_payload["segments"]
            duration = float(transcript_payload["duration_s"])
            emit(progress, "Audio", "复用已验证的 16 kHz mono WAV")
            emit(progress, "Whisper ASR", "复用已验证的 transcript")
        else:
            emit(progress, "Audio", "yt-dlp 下载 audio-only 格式")
            try:
                downloaded = download_audio(source_url, run_dir, ytdlp=binaries["yt-dlp"])
            except AcquisitionError as exc:
                raise PipelineError(exc.stage, str(exc), run_dir=run_dir, stderr=exc.stderr) from exc
            normalize_audio(binaries["ffmpeg"], downloaded, audio, run_dir)
            duration = probe_duration(binaries["ffprobe"], audio, run_dir)

            emit(progress, "Whisper ASR", f"{whisper_model} language={DEFAULT_LANGUAGE}")
            try:
                import mlx_whisper
            except ImportError as exc:
                raise PipelineError(
                    "Whisper ASR",
                    "当前 Python 环境没有 mlx-whisper。请按 requirements.txt 安装依赖。",
                    run_dir=run_dir,
                ) from exc
            started = time.monotonic()
            try:
                raw_result = mlx_whisper.transcribe(
                    str(audio),
                    path_or_hf_repo=whisper_model,
                    language=DEFAULT_LANGUAGE,
                    word_timestamps=True,
                    verbose=False,
                )
            except Exception as exc:
                raise PipelineError("Whisper ASR", f"mlx-whisper 推理失败：{exc}", run_dir=run_dir) from exc
            elapsed = time.monotonic() - started
            try:
                segments = normalize_segments(raw_result)
            except ValueError as exc:
                raise PipelineError("Transcript", str(exc), run_dir=run_dir) from exc
            transcript_payload = {
                "schema": TRANSCRIPT_SCHEMA,
                "source_url": source_url,
                "audio_file": str(audio),
                "model": whisper_model,
                "language": DEFAULT_LANGUAGE,
                "detected_language": raw_result.get("language") if isinstance(raw_result, dict) else None,
                "duration_s": duration,
                "asr_elapsed_s": round(elapsed, 3),
                "segments": segments,
            }
            transcript_json.write_text(
                json.dumps(transcript_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            write_transcript_text(transcript_text, segments)
        emit(progress, "Transcript", f"{len(segments)} segments")
        if not transcript_text.is_file():
            write_transcript_text(transcript_text, segments)

        article_path: Path | None = None
        article_chunks_path: Path | None = None
        obsidian_path: Path | None = None
        obsidian_error: str | None = None
        if asr_only:
            write_bundle(
                run_dir / "analysis_bundle.md",
                source_url=source_url,
                source_metadata=source_metadata,
                knowledge_origin=knowledge_origin,
                transcript=transcript_payload,
                article=None,
                article_chunks=None,
                obsidian_path=None,
                obsidian_error=None,
                reused_transcript=reused_transcript,
            )
            return PipelineResult(source_url, run_dir, None, transcript_json, None, None, reused_transcript)

        emit(progress, "Article", f"chunked faithful restructuring with {article_model}")
        article_path = run_dir / "article.md"
        article_chunks_path = run_dir / "article_chunks.json"
        article_body_path = run_dir / ".cv2a-article-body.md"
        try:
            generator = ArticleGenerator(article_model, context_tokens=article_context_tokens)
            generator.write_article(
                transcript_json,
                article_body_path,
                max_tokens=article_max_tokens,
                max_input_tokens=article_chunk_tokens,
                overwrite=True,
                manifest_path=article_chunks_path,
            )
            article_body = article_body_path.read_text(encoding="utf-8")
            article_path.write_text(
                prepend_frontmatter(article_body, source_metadata), encoding="utf-8"
            )
        except (ArticleGenerationError, MLXRuntimeError) as exc:
            raise PipelineError("Article", str(exc), run_dir=run_dir) from exc
        finally:
            article_body_path.unlink(missing_ok=True)

        emit(progress, "Obsidian", "mirror article.md")
        mirror_target = resolve_obsidian_dir(obsidian_dir)
        try:
            obsidian_path = mirror_article(article_path, source_metadata, mirror_target)
        except (OSError, shutil.Error) as exc:
            obsidian_error = str(exc)
            print(f"[Obsidian] warning: {obsidian_error}", flush=True)

        write_bundle(
            run_dir / "analysis_bundle.md",
            source_url=source_url,
            source_metadata=source_metadata,
            knowledge_origin=knowledge_origin,
            transcript=transcript_payload,
            article=article_path,
            article_chunks=article_chunks_path,
            obsidian_path=obsidian_path,
            obsidian_error=obsidian_error,
            reused_transcript=reused_transcript,
        )
        emit(progress, "Done", f"article chars: {len(article_path.read_text(encoding='utf-8'))}")
        return PipelineResult(
            source_url,
            run_dir,
            article_path,
            transcript_json,
            obsidian_path,
            obsidian_error,
            reused_transcript,
        )
    except PipelineError as exc:
        _record_error(exc.run_dir, exc)
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        error = PipelineError("Pipeline", str(exc), run_dir=output_dir)
        _record_error(output_dir, error)
        raise error from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="一个 Bilibili URL；是否可处理由 yt-dlp extractor 决定")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", type=Path, help="指定这个 URL 的独立 run 目录")
    outputs.add_argument("--output-root", type=Path, help="自动 run 目录的根目录")
    parser.add_argument("--force", action="store_true", help="按 source/model/language/contract 校验后复用缓存")
    parser.add_argument("--asr-only", action="store_true", help="只完成音频、ASR 和 transcript")
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help=f"MLX Whisper 模型（默认：{DEFAULT_WHISPER_MODEL}）",
    )
    parser.add_argument(
        "--article-model",
        default=DEFAULT_ARTICLE_MODEL,
        help=f"MLX-LM 文章模型（默认：{DEFAULT_ARTICLE_MODEL}）",
    )
    parser.add_argument("--article-max-tokens", type=int, default=DEFAULT_ARTICLE_MAX_TOKENS)
    parser.add_argument("--article-context-tokens", type=int)
    parser.add_argument("--article-chunk-tokens", type=int)
    parser.add_argument("--knowledge", type=argparse_knowledge, choices=("include", "exclude"))
    parser.add_argument(
        "--obsidian-dir",
        type=Path,
        help="Obsidian Source mirror 目录；默认 $HOME/Obsidian/Sources/CV2A",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        binaries = check_prerequisites()
        result = process_url(
            args.url,
            output_dir=args.output,
            output_root=args.output_root,
            force=args.force,
            asr_only=args.asr_only,
            whisper_model=args.whisper_model,
            article_model=args.article_model,
            article_max_tokens=args.article_max_tokens,
            article_context_tokens=args.article_context_tokens,
            article_chunk_tokens=args.article_chunk_tokens,
            obsidian_dir=args.obsidian_dir,
            knowledge=args.knowledge or "exclude",
            knowledge_origin="explicit" if args.knowledge else "non-interactive-default",
            binaries=binaries,
        )
    except PipelineError as exc:
        print(f"[{exc.stage}] {exc}", file=sys.stderr)
        if exc.run_dir:
            print(f"run: {exc.run_dir}", file=sys.stderr)
        return 1
    print(f"Run output: {result.run_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
