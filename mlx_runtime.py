#!/usr/bin/env python3
"""Shared MLX-LM runtime for CV2A article generation."""

from __future__ import annotations

import importlib.metadata
import math
import time
from typing import Any


class MLXRuntimeError(RuntimeError):
    """Raised when the local MLX-LM runtime cannot be used safely."""


def _value_length(value: Any) -> int:
    """Return a token sequence length for common tokenizer return values."""

    if isinstance(value, dict):
        for key in ("input_ids", "ids", "tokens"):
            if key in value:
                return _value_length(value[key])
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (str, bytes)):
        return len(value)
    try:
        length = len(value)
    except TypeError as exc:
        raise MLXRuntimeError("当前 tokenizer 没有返回可计数的 token 序列") from exc
    if length and isinstance(value, (list, tuple)) and isinstance(value[0], (list, tuple)):
        return len(value[0])
    return length


class MLXLMRuntime:
    """Load one MLX-LM model and expose generation/tokenizer operations."""

    def __init__(self, model_id: str) -> None:
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise MLXRuntimeError(
                "当前 Python 环境没有 mlx-lm。请先按 requirements.txt 安装依赖。"
            ) from exc

        self._generate = generate
        self._make_sampler = make_sampler
        started = time.monotonic()
        try:
            self._model, self._tokenizer = load(model_id)
        except Exception as exc:  # MLX-LM may expose several runtime-specific errors.
            raise MLXRuntimeError(f"无法加载本地文章模型 {model_id}: {exc}") from exc
        self.model_id = model_id
        self.load_elapsed_s = time.monotonic() - started
        try:
            self.runtime = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            self.runtime = "unknown"

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def generate_messages(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        if max_tokens < 1:
            raise MLXRuntimeError("文章最大生成 token 数必须是正整数")
        try:
            formatted_prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            raise MLXRuntimeError(f"无法用文章模型 tokenizer 生成 chat prompt: {exc}") from exc

        try:
            sampler = self._make_sampler(temp=0.0)
            result = self._generate(
                self._model,
                self._tokenizer,
                formatted_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        except Exception as exc:
            raise MLXRuntimeError(f"本地文章模型推理失败：{exc}") from exc
        return result if isinstance(result, str) else str(result)

    def token_count_text(self, text: str) -> int:
        tokenizer = self._tokenizer
        encoder = getattr(tokenizer, "encode", None)
        if callable(encoder):
            try:
                return _value_length(encoder(text, add_special_tokens=False))
            except TypeError:
                return _value_length(encoder(text))
            except Exception as exc:
                raise MLXRuntimeError(f"当前 tokenizer 无法对文本计数：{exc}") from exc

        try:
            return _value_length(tokenizer(text, add_special_tokens=False))
        except Exception as exc:
            raise MLXRuntimeError(f"当前 tokenizer 没有可用的文本编码接口：{exc}") from exc

    def token_count_messages(self, messages: list[dict[str, str]]) -> int:
        try:
            encoded = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(encoded, str):
                return self.token_count_text(encoded)
            return _value_length(encoded)
        except Exception as exc:
            raise MLXRuntimeError(f"当前 tokenizer 无法对 chat prompt 计数：{exc}") from exc

    @staticmethod
    def _read_value(source: Any, name: str) -> Any:
        if source is None:
            return None
        if isinstance(source, dict):
            return source.get(name)
        return getattr(source, name, None)

    def context_length(self, explicit: int | None = None) -> int:
        """Read the context length from the loaded model/tokenizer.

        No model-specific context size is guessed.  Callers can provide an
        explicit value when a custom local model does not expose its metadata.
        """

        if explicit is not None:
            if explicit < 1:
                raise MLXRuntimeError("显式文章上下文 token 数必须是正整数")
            return explicit

        sources = [
            self._tokenizer,
            getattr(self._tokenizer, "tokenizer", None),
            getattr(self._tokenizer, "_tokenizer", None),
            self._model,
            getattr(self._model, "args", None),
            getattr(self._model, "config", None),
        ]
        names = (
            "model_max_length",
            "max_position_embeddings",
            "max_seq_len",
            "max_sequence_length",
            "context_length",
            "max_length",
        )
        candidates: list[int] = []
        for source in sources:
            for name in names:
                value = self._read_value(source, name)
                if isinstance(value, bool):
                    continue
                try:
                    number = int(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if number > 0 and number < 10_000_000 and math.isfinite(float(number)):
                    candidates.append(number)
        if candidates:
            return min(candidates)
        raise MLXRuntimeError(
            "当前 tokenizer/model 没有暴露上下文长度；请显式传入 "
            "--article-context-tokens 或 CV2A_ARTICLE_CONTEXT_TOKENS。"
        )
