#!/usr/bin/env python3
"""Knowledge-candidate selection contracts for CV2A."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Literal


KnowledgeValue = Literal["include", "exclude"]
KNOWLEDGE_VALUES = ("include", "exclude")
KNOWLEDGE_PROMPT = """是否将这份资料加入知识库候选池？
[Y] 是：允许后续提炼为 Concept/MOC
[N] 否：仅保存为 Source 资料
[C] 取消"""


class KnowledgeSelectionCancelled(RuntimeError):
    """The user cancelled before a task entered the acquisition pipeline."""


def validate_knowledge(value: str) -> KnowledgeValue:
    if value not in KNOWLEDGE_VALUES:
        raise ValueError("knowledge 必须是 include 或 exclude")
    return value  # type: ignore[return-value]


def argparse_knowledge(value: str) -> KnowledgeValue:
    try:
        return validate_knowledge(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def knowledge_symbol(value: str) -> str:
    return "K" if validate_knowledge(value) == "include" else "S"


def resolve_knowledge(
    explicit: str | None,
    *,
    interactive: bool,
    input_fn: Callable[[], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[KnowledgeValue, str]:
    """Resolve explicit, interactive, or safe non-interactive selection."""

    if explicit is not None:
        return validate_knowledge(explicit), "explicit"
    if not interactive:
        return "exclude", "non-interactive-default"

    output_fn(KNOWLEDGE_PROMPT)
    while True:
        try:
            choice = input_fn().strip().lower()
        except EOFError:
            return "exclude", "non-interactive-default"
        if choice in {"y", "yes"}:
            return "include", "interactive"
        if choice in {"n", "no"}:
            return "exclude", "interactive"
        if choice in {"c", "cancel", "q"}:
            raise KnowledgeSelectionCancelled("用户取消当前任务")
        output_fn("请输入 Y、N 或 C。")
