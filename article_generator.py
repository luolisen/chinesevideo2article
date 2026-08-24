#!/usr/bin/env python3
"""Token-aware, faithful Chinese article generation for CV2A."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mlx_runtime import MLXLMRuntime, MLXRuntimeError
from transcript import load_transcript


DEFAULT_ARTICLE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_ARTICLE_MAX_TOKENS = 2048
DEFAULT_CONTEXT_ENV = "CV2A_ARTICLE_CONTEXT_TOKENS"


class ArticleGenerationError(RuntimeError):
    """Raised when chunking or article generation cannot preserve the contract."""


class RuntimeLike(Protocol):
    model_id: str
    runtime: str
    load_elapsed_s: float

    def token_count_messages(self, messages: list[dict[str, str]]) -> int: ...

    def context_length(self, explicit: int | None = None) -> int: ...

    def generate_messages(self, messages: list[dict[str, str]], max_tokens: int) -> str: ...


ARTICLE_SYSTEM_PROMPT = """你是 ChineseVideo2Article 的高保真中文文章整理器。

你的任务是把中文视频 transcript 整理成自然、可连续阅读的中文文章。

这不是摘要任务。

优先级：
源信息保真 > 阅读结构 > 语言流畅度 > 简短。

必须：
- 保留原始观点、论证过程、例子、类比、定义、名字、数字、限定条件和解释顺序。
- 保留具体细节。
- 保留作者观点形成和展开的过程。
- 修复明显的 ASR 断句和标点问题。
- 删除没有信息意义的口语 filler、false start 和机械重复。
- 把连续口语整理成自然段。
- 当主题确实发生明显变化时，可以使用简洁 Markdown 小标题。
- 保持原信息顺序。

禁止：
- 总结全文。
- 提炼“核心观点”。
- 把长论证压成一句结论。
- 删除例子来缩短文章。
- 删除限定条件。
- 添加 transcript 中没有的信息。
- 使用外部知识纠错。
- fact-check。
- 改变作者原意。
- 重排作者的论证顺序。
- 为了文采升级词汇。
- 添加原文不存在的总结或结论。

如果 transcript 有不清楚的内容，保持接近 transcript，不要猜测。

输出只包含整理后的 Markdown 正文。
"""


def _segment_line(segment: dict[str, Any]) -> str:
    return (
        f"[[segment_id={segment['id']} start_s={float(segment['start']):.3f} "
        f"end_s={float(segment['end']):.3f}]] {str(segment['text']).strip()}"
    )


def build_article_prompt(segments: list[dict[str, Any]]) -> str:
    if not segments:
        raise ArticleGenerationError("文章 chunk 不能没有 transcript segment")
    transcript_text = "\n".join(_segment_line(segment) for segment in segments)
    return (
        "请只整理下面这一段 transcript。它是完整视频的连续片段；不要总结，也不要补写 "
        "本片段之外的信息。保留片段内的具体细节和原始顺序。输出只包含整理后的 Markdown 正文。\n\n"
        "<transcript_chunk>\n"
        f"{transcript_text}\n"
        "</transcript_chunk>"
    )


def build_article_messages(segments: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ARTICLE_SYSTEM_PROMPT},
        {"role": "user", "content": build_article_prompt(segments)},
    ]


def _normalize_blocks(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n", text.strip())
    normalized: list[str] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if any(line.startswith(("#", "- ", "* ", ">", "```")) for line in lines):
            normalized.append("\n".join(lines))
        elif all(not re.search(r"[A-Za-z0-9]", line) for line in lines):
            normalized.append("".join(lines))
        else:
            normalized.append(" ".join(lines))
    return normalized


def clean_article(text: str) -> str:
    """Remove only wrappers/format noise; never enforce a paragraph limit."""

    article = str(text).strip()
    if article.startswith("```") and article.endswith("```"):
        lines = article.splitlines()
        if len(lines) >= 2:
            article = "\n".join(lines[1:-1]).strip()
    lines = article.splitlines()
    if lines and re.match(
        r"^\s*(?:以下是|下面是|这里是|here is|here's|sure[,!]? here is)\b.*(?:文章|整理|article|version)",
        lines[0],
        flags=re.IGNORECASE,
    ):
        article = "\n".join(lines[1:]).strip()
    article = re.sub(r"(?m)^\s*(?:嗯|呃|额|那个|就是说)[，,:：-]?\s*", "", article)
    blocks = _normalize_blocks(article)
    if not blocks:
        raise ArticleGenerationError("article generator 返回了空文章")
    return "\n\n".join(blocks).strip() + "\n"


def assemble_articles(parts: list[str]) -> str:
    """Deterministically join ordered chunk articles without global synthesis."""

    blocks: list[str] = []
    for part in parts:
        for block in _normalize_blocks(clean_article(part)):
            if blocks and block == blocks[-1]:
                continue
            blocks.append(block)
    if not blocks:
        raise ArticleGenerationError("没有可拼接的 article chunk")
    return "\n\n".join(blocks).strip() + "\n"


@dataclass
class ArticleChunk:
    index: int
    segments: list[dict[str, Any]]
    input_tokens: int

    @property
    def start_s(self) -> float:
        return float(self.segments[0]["start"])

    @property
    def end_s(self) -> float:
        return float(self.segments[-1]["end"])


def _resolve_context_tokens(runtime: RuntimeLike, explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit
    env_value = os.environ.get(DEFAULT_CONTEXT_ENV)
    if env_value:
        try:
            parsed = int(env_value)
        except ValueError as exc:
            raise ArticleGenerationError(f"{DEFAULT_CONTEXT_ENV} 必须是正整数") from exc
        if parsed < 1:
            raise ArticleGenerationError(f"{DEFAULT_CONTEXT_ENV} 必须是正整数")
        return parsed
    try:
        return runtime.context_length()
    except MLXRuntimeError as exc:
        raise ArticleGenerationError(str(exc)) from exc


def chunk_segments(
    segments: list[dict[str, Any]],
    runtime: RuntimeLike,
    *,
    max_output_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
    max_input_tokens: int | None = None,
    context_tokens: int | None = None,
) -> list[ArticleChunk]:
    """Group whole Whisper segments using the actual loaded tokenizer.

    A segment is the smallest unit. If a single segment cannot fit, this
    function fails instead of cutting its Chinese text in the middle or
    silently dropping it.
    """

    if not segments:
        raise ArticleGenerationError("transcript 中没有可生成文章的 segments")
    if max_output_tokens < 1:
        raise ArticleGenerationError("文章最大生成 token 数必须是正整数")
    context = _resolve_context_tokens(runtime, context_tokens)
    if max_input_tokens is None:
        if context is None:
            raise ArticleGenerationError("无法确定文章输入 token budget")
        budget = context - max_output_tokens
    else:
        if max_input_tokens < 1:
            raise ArticleGenerationError("文章 chunk 输入 token 数必须是正整数")
        budget = max_input_tokens
        if context is not None and budget + max_output_tokens > context:
            raise ArticleGenerationError(
                f"输入 token budget {budget} + 输出 token budget {max_output_tokens} "
                f"超过当前 context {context}"
            )
    if budget < 1:
        raise ArticleGenerationError(
            f"当前 context {context} 不足以容纳文章 prompt 和 {max_output_tokens} 个输出 token"
        )

    chunks: list[ArticleChunk] = []
    current: list[dict[str, Any]] = []
    for segment in segments:
        candidate = [*current, segment]
        try:
            token_count = runtime.token_count_messages(build_article_messages(candidate))
        except MLXRuntimeError as exc:
            raise ArticleGenerationError(str(exc)) from exc
        if token_count <= budget:
            current = candidate
            continue
        if not current:
            raise ArticleGenerationError(
                f"segment {segment.get('id')} 单独需要 {token_count} tokens，"
                f"超过 chunk 输入预算 {budget}；不能从中文句子中间硬切"
            )
        chunks.append(
            ArticleChunk(
                index=len(chunks) + 1,
                segments=current,
                input_tokens=runtime.token_count_messages(build_article_messages(current)),
            )
        )
        current = [segment]
        single_count = runtime.token_count_messages(build_article_messages(current))
        if single_count > budget:
            raise ArticleGenerationError(
                f"segment {segment.get('id')} 单独需要 {single_count} tokens，"
                f"超过 chunk 输入预算 {budget}；不能从中文句子中间硬切"
            )
    if current:
        chunks.append(
            ArticleChunk(
                index=len(chunks) + 1,
                segments=current,
                input_tokens=runtime.token_count_messages(build_article_messages(current)),
            )
        )

    flattened = [segment for chunk in chunks for segment in chunk.segments]
    if flattened != segments:
        raise ArticleGenerationError("chunking contract 失败：segment 顺序或数量发生变化")
    return chunks


class ArticleGenerator:
    """Generate an article from ordered transcript chunks with one MLX runtime."""

    def __init__(
        self,
        model_id: str = DEFAULT_ARTICLE_MODEL,
        runtime: RuntimeLike | None = None,
        *,
        context_tokens: int | None = None,
    ) -> None:
        self.runtime_session = runtime or MLXLMRuntime(model_id)
        if self.runtime_session.model_id != model_id:
            raise ArticleGenerationError(
                f"复用的 MLX-LM runtime 模型不匹配："
                f"{self.runtime_session.model_id} != {model_id}"
            )
        self.model_id = model_id
        self.runtime = self.runtime_session.runtime
        self.load_elapsed_s = self.runtime_session.load_elapsed_s if runtime is None else 0.0
        self.context_tokens = context_tokens

    def generate_from_segments(
        self,
        segments: list[dict[str, Any]],
        *,
        max_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
        max_input_tokens: int | None = None,
    ) -> tuple[str, list[ArticleChunk], list[str]]:
        chunks = chunk_segments(
            segments,
            self.runtime_session,
            max_output_tokens=max_tokens,
            max_input_tokens=max_input_tokens,
            context_tokens=self.context_tokens,
        )
        parts: list[str] = []
        for chunk in chunks:
            try:
                raw = self.runtime_session.generate_messages(
                    build_article_messages(chunk.segments), max_tokens
                )
            except MLXRuntimeError as exc:
                raise ArticleGenerationError(f"chunk {chunk.index} 推理失败：{exc}") from exc
            parts.append(clean_article(raw))
        return assemble_articles(parts), chunks, parts

    def write_article(
        self,
        transcript_path: Path,
        output_path: Path,
        *,
        max_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
        max_input_tokens: int | None = None,
        overwrite: bool = False,
        manifest_path: Path | None = None,
    ) -> str:
        output_path = output_path.expanduser().resolve()
        if output_path.exists() and not overwrite:
            raise ArticleGenerationError(f"article 输出已存在：{output_path}；请明确允许覆盖")
        payload = load_transcript(transcript_path)
        article, chunks, parts = self.generate_from_segments(
            payload["segments"], max_tokens=max_tokens, max_input_tokens=max_input_tokens
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(article, encoding="utf-8")
        if manifest_path is None:
            manifest_path = output_path.parent / "article_chunks.json"
        manifest = {
            "schema": "cv2a.article_chunks.v1",
            "source_url": payload.get("source_url"),
            "model": self.model_id,
            "runtime": f"mlx-lm {self.runtime}",
            "chunk_count": len(chunks),
            "chunks": [
                {
                    "index": chunk.index,
                    "segment_ids": [segment["id"] for segment in chunk.segments],
                    "start_s": chunk.start_s,
                    "end_s": chunk.end_s,
                    "input_tokens": chunk.input_tokens,
                    "article_chars": len(parts[chunk.index - 1]),
                }
                for chunk in chunks
            ],
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return article


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="CV2A transcript.json")
    parser.add_argument("--output", type=Path, help="article.md 输出路径；默认写到 transcript 同目录")
    parser.add_argument(
        "--model",
        default=os.environ.get("CV2A_ARTICLE_MODEL", DEFAULT_ARTICLE_MODEL),
        help=f"MLX-LM 文章模型（默认：{DEFAULT_ARTICLE_MODEL}）",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.environ.get("CV2A_ARTICLE_MAX_TOKENS", DEFAULT_ARTICLE_MAX_TOKENS)),
        help=f"每个 chunk 最大生成 token 数（默认：{DEFAULT_ARTICLE_MAX_TOKENS}）",
    )
    parser.add_argument("--article-context-tokens", type=int, help="显式指定模型上下文 token 数")
    parser.add_argument("--chunk-input-tokens", type=int, help="显式指定 chunk 输入 token 上限")
    parser.add_argument("--force", action="store_true", help="允许覆盖已有 article.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    transcript = args.transcript.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else transcript.parent / "article.md"
    generator = ArticleGenerator(args.model, context_tokens=args.article_context_tokens)
    article = generator.write_article(
        transcript,
        output,
        max_tokens=args.max_tokens,
        max_input_tokens=args.chunk_input_tokens,
        overwrite=args.force,
    )
    print(f"完成：{output}")
    print(f"article chars: {len(article)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
