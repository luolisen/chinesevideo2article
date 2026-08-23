#!/usr/bin/env python3
"""Generate a faithful English reading article from an existing transcript."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from selector import DEFAULT_SELECTOR_MODEL, MLXLMRuntime, SelectorError


DEFAULT_ARTICLE_MAX_TOKENS = 1536
TIMESTAMP_PREFIX = re.compile(r"^\s*\[[^\]]+\]\s*")
FILLER_PREFIX = re.compile(
    r"^\s*(?:okay|ok|well|you know|let's see|ahem)\b[,:-]?\s*",
    flags=re.IGNORECASE,
)
FILLER_AFTER_SENTENCE = re.compile(
    r"(?<=[.!?])\s+(?:okay|ok|well|you know|let's see|ahem)\b[,:-]?\s*",
    flags=re.IGNORECASE,
)
MAX_ARTICLE_PARAGRAPHS = 8

ARTICLE_SYSTEM_PROMPT = """You are the English2Meaning Faithful Reading Article generator.

Convert the spoken English transcript into a natural English article for reading
practice. This is faithful restructuring, not summarization.

Priority: source fidelity > writing quality.

Rules:
- Preserve the original information, important vocabulary, expressions, examples,
  analogies, definitions, names, numbers, qualifiers, and explanation order.
- Remove spoken fillers such as "okay", "well", "you know", "let's see", and
  "ahem" when they do not carry information; also remove false starts and
  accidental repetition.
- Repair obvious ASR sentence-boundary problems and join related sentences into
  3 to 8 natural English paragraphs. Use normal paragraph text, not one sentence
  per line, and separate paragraphs with a blank line.
- Improve structure, not style. Do not upgrade vocabulary or make the language
  more academic, formal, or sophisticated.
- Do not summarize, shorten away important details, translate, explain, fact-check,
  or add any information that is not in the transcript.
- When the transcript is unclear, stay close to it instead of guessing.

Return only the article as plain Markdown. Do not add an introduction, commentary,
editing notes, a conclusion that is not in the source, a code fence, or a sentence
such as "Here is your article".
"""


def _text_from_json(path: Path) -> str:
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 transcript JSON：{path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("segments"), list):
        raise ValueError("transcript JSON 必须包含 segments 数组")
    texts = [
        str(segment.get("text", "")).strip()
        for segment in raw["segments"]
        if isinstance(segment, dict) and str(segment.get("text", "")).strip()
    ]
    if not texts:
        raise ValueError("transcript 中没有可生成文章的文本")
    return "\n".join(texts)


def _text_from_txt(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"无法读取 transcript 文本：{path}: {exc}") from exc
    cleaned = [TIMESTAMP_PREFIX.sub("", line).strip() for line in lines]
    cleaned = [line for line in cleaned if line]
    if not cleaned:
        raise ValueError("transcript 中没有可生成文章的文本")
    return "\n".join(cleaned)


def load_transcript_text(path: Path) -> str:
    """Read the current transcript.json or timestamped transcript.txt contract."""

    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"找不到 transcript：{path}")
    if path.suffix.lower() == ".json":
        return _text_from_json(path)
    return _text_from_txt(path)


def build_article_prompt(transcript_text: str) -> str:
    return (
        "Transform the transcript between <transcript> and </transcript> into the "
        "faithful reading article described by the system instructions. Read the "
        "whole transcript before writing. Keep the original order and preserve "
        "concrete details; only remove spoken delivery noise.\n\n"
        "<transcript>\n"
        f"{transcript_text}\n"
        "</transcript>"
    )


def clean_article(text: str) -> str:
    """Remove only accidental model wrappers, never rewrite the article itself."""

    article = text.strip()
    if article.startswith("```") and article.endswith("```"):
        lines = article.splitlines()
        if len(lines) >= 2:
            article = "\n".join(lines[1:-1]).strip()
    lines = article.splitlines()
    if lines and re.match(
        r"^\s*(here is|here's|sure[,!]? here is)\b.*\b(article|version)\b",
        lines[0],
        flags=re.IGNORECASE,
    ):
        article = "\n".join(lines[1:]).strip()
    article_lines: list[str] = []
    for line in article.splitlines():
        had_filler = bool(FILLER_PREFIX.search(line)) or bool(
            FILLER_AFTER_SENTENCE.search(line)
        )
        line = FILLER_PREFIX.sub("", line)
        line = FILLER_AFTER_SENTENCE.sub(" ", line)
        # Removing a standalone "Ahem." or "Okay." must not leave a stray
        # punctuation mark at the beginning of the next sentence.
        line = re.sub(r"^\s*[.?!,:;-]\s*", "", line)
        # A filler can occur after an earlier sentence on the same line. Keep
        # the following sentence readable after removing it.
        line = re.sub(
            r"(?<=[.!?])\s+([a-z])",
            lambda match: " " + match.group(1).upper(),
            line,
        )
        if had_filler and line and line[0].islower():
            line = line[0].upper() + line[1:]
        # Keep empty lines until paragraph normalization; they are meaningful
        # paragraph boundaries emitted by the model.
        article_lines.append(line.strip())

    blocks = re.split(r"\n\s*\n", "\n".join(article_lines))
    normalized_blocks: list[str] = []
    for block in blocks:
        block_lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not block_lines:
            continue
        if any(line.startswith(("#", "- ", "* ", ">", "```")) for line in block_lines):
            normalized_blocks.append("\n".join(block_lines))
        else:
            normalized_blocks.append(" ".join(block_lines))
    # Keep the output readable when the model inserts a paragraph break after
    # nearly every spoken turn. Merge the shortest neighboring blocks first;
    # this changes structure only and never changes sentence content or order.
    while len(normalized_blocks) > MAX_ARTICLE_PARAGRAPHS:
        merge_at = min(
            range(len(normalized_blocks) - 1),
            key=lambda index: len(normalized_blocks[index])
            + len(normalized_blocks[index + 1]),
        )
        normalized_blocks[merge_at] = (
            normalized_blocks[merge_at] + " " + normalized_blocks[merge_at + 1]
        )
        del normalized_blocks[merge_at + 1]
    article = "\n\n".join(normalized_blocks).strip()
    if not article:
        raise ValueError("article generator 返回了空文章")
    return article + "\n"


class ArticleGenerator:
    """Generate article.md with the already-selected local MLX-LM model."""

    def __init__(
        self,
        model_id: str = DEFAULT_SELECTOR_MODEL,
        runtime: MLXLMRuntime | None = None,
    ) -> None:
        self.runtime_session = runtime or MLXLMRuntime(model_id)
        if self.runtime_session.model_id != model_id:
            raise SelectorError(
                f"复用的 MLX-LM runtime 模型不匹配："
                f"{self.runtime_session.model_id} != {model_id}"
            )
        self.model_id = self.runtime_session.model_id
        self.runtime = self.runtime_session.runtime
        self.load_elapsed_s = self.runtime_session.load_elapsed_s if runtime is None else 0.0

    def generate_article(
        self,
        transcript_text: str,
        max_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
    ) -> str:
        raw = self.runtime_session.generate_messages(
            [
                {"role": "system", "content": ARTICLE_SYSTEM_PROMPT},
                {"role": "user", "content": build_article_prompt(transcript_text)},
            ],
            max_tokens,
        )
        return clean_article(raw)

    def write_article(
        self,
        transcript_path: Path,
        output_path: Path,
        max_tokens: int = DEFAULT_ARTICLE_MAX_TOKENS,
        overwrite: bool = False,
    ) -> str:
        output_path = output_path.expanduser().resolve()
        if output_path.exists() and not overwrite:
            raise ValueError(f"article 输出已存在：{output_path}；请明确允许覆盖")
        article = self.generate_article(load_transcript_text(transcript_path), max_tokens)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(article, encoding="utf-8")
        return article


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="transcript.json 或 transcript.txt")
    parser.add_argument("--output", type=Path, help="article.md 输出路径；默认写到 transcript 同目录")
    parser.add_argument(
        "--model",
        default=os.environ.get("E2M_SELECTOR_MODEL", DEFAULT_SELECTOR_MODEL),
        help=f"MLX-LM 模型或本地目录（默认：{DEFAULT_SELECTOR_MODEL}）",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_ARTICLE_MAX_TOKENS,
        help=f"文章最大生成 token 数（默认：{DEFAULT_ARTICLE_MAX_TOKENS}）",
    )
    parser.add_argument("--force", action="store_true", help="允许覆盖已有 article.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens 必须是正整数")
    transcript = args.transcript.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else transcript.parent / "article.md"
    )
    try:
        generator = ArticleGenerator(args.model)
        article = generator.write_article(
            transcript,
            output,
            max_tokens=args.max_tokens,
            overwrite=args.force,
        )
    except (SelectorError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"完成：{output}")
    print(f"article chars: {len(article)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
