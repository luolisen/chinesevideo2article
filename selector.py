#!/usr/bin/env python3
"""Small MLX-LM adapter used only for visual-point selection."""

from __future__ import annotations

import importlib.metadata
import json
import re
import time
from typing import Any


DEFAULT_SELECTOR_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_MAX_TOKENS = 512


class SelectorError(RuntimeError):
    """Raised when the local selector runtime cannot be used."""


def parse_json_value(text: str) -> Any:
    """Extract one JSON array/object from a model response."""

    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    for opening, closing in (("[", "]"), ("{", "}")):
        start = candidate.find(opening)
        end = candidate.rfind(closing)
        if start >= 0 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise SelectorError("本地 selector 没有返回可解析的 JSON 数组或对象")


class MLXLMRuntime:
    """Load one MLX-LM model and expose plain chat generation."""

    def __init__(self, model_id: str) -> None:
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise SelectorError(
                "当前 Python 环境没有 mlx-lm。请先按 requirements.txt 安装依赖。"
            ) from exc

        self._generate = generate
        self._make_sampler = make_sampler
        started = time.monotonic()
        try:
            self._model, self._tokenizer = load(model_id)
        except Exception as exc:  # MLX-LM may raise several runtime-specific errors.
            raise SelectorError(f"无法加载本地 selector 模型 {model_id}: {exc}") from exc
        self.model_id = model_id
        self.load_elapsed_s = time.monotonic() - started
        try:
            self.runtime = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            self.runtime = "unknown"

    def generate_messages(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        if max_tokens < 1:
            raise SelectorError("selector max tokens 必须是正整数")
        try:
            formatted_prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            raise SelectorError(f"无法用 selector tokenizer 生成 chat prompt: {exc}") from exc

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
            raise SelectorError(f"本地 selector 推理失败：{exc}") from exc
        return result if isinstance(result, str) else str(result)


class LocalSelector:
    """Use one MLX-LM runtime for the narrow visual-point task."""

    SYSTEM_PROMPT = (
        "You are a narrow visual-point selector. Read the entire transcript "
        "before deciding and find all justified moments where spoken transcript "
        "alone cannot recover important visual information. Do not stop after "
        "the first point. Usually return 0 to 6 points. Do not summarize, "
        "translate, teach, or answer the video. Return only one JSON array "
        "using the requested schema, with no markdown and no extra text."
    )

    def __init__(self, model_id: str, runtime: MLXLMRuntime | None = None) -> None:
        self.runtime_session = runtime or MLXLMRuntime(model_id)
        if self.runtime_session.model_id != model_id:
            raise SelectorError(
                f"复用的 MLX-LM runtime 模型不匹配："
                f"{self.runtime_session.model_id} != {model_id}"
            )
        self.model_id = self.runtime_session.model_id
        self.runtime = self.runtime_session.runtime
        self.load_elapsed_s = self.runtime_session.load_elapsed_s if runtime is None else 0.0

    def generate(self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        return self.runtime_session.generate_messages(
            [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens,
        )
