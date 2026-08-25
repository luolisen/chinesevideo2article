#!/usr/bin/env python3
"""Sequential batch queue primitives shared by CLI, TUI, and tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from knowledge import KnowledgeValue, validate_knowledge


VALID_STATUSES = ("pending", "running", "success", "failed")


@dataclass
class BatchTask:
    index: int
    url: str
    knowledge: KnowledgeValue = "exclude"
    knowledge_origin: str = "task-default"
    status: str = "pending"
    stage: str = "Pending"
    error: str = ""
    run_dir: Path | None = None
    result: Any = None


@dataclass
class BatchSummary:
    tasks: list[BatchTask]

    @property
    def total(self) -> int:
        return len(self.tasks)

    @property
    def success(self) -> int:
        return sum(task.status == "success" for task in self.tasks)

    @property
    def failed(self) -> int:
        return sum(task.status == "failed" for task in self.tasks)


def parse_batch_file(path: Path) -> list[str]:
    """Read one URL per line; blank lines and lines beginning with # are comments."""

    try:
        lines = path.expanduser().read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"无法读取 batch 文件：{path}: {exc}") from exc
    urls: list[str] = []
    for line in lines:
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        urls.append(value)
    if not urls:
        raise ValueError(f"batch 文件没有可处理的 URL：{path}")
    return urls


def make_tasks(
    urls: Iterable[str],
    *,
    knowledge: str = "exclude",
    knowledge_origin: str = "task-default",
) -> list[BatchTask]:
    cleaned = [str(url).strip() for url in urls if str(url).strip()]
    if not cleaned:
        raise ValueError("至少需要一个非空 URL")
    selected = validate_knowledge(knowledge)
    return [
        BatchTask(
            index=index,
            url=url,
            knowledge=selected,
            knowledge_origin=knowledge_origin,
        )
        for index, url in enumerate(cleaned, start=1)
    ]


def run_batch(
    tasks: list[BatchTask],
    executor: Callable[[BatchTask, Callable[[str, str], None]], Any],
    *,
    on_update: Callable[[BatchTask, int], None] | None = None,
) -> BatchSummary:
    """Run tasks in order and isolate one task's failure from the next task."""

    total = len(tasks)
    for task in tasks:
        task.status = "running"
        task.stage = "Source"
        task.error = ""
        if on_update:
            on_update(task, total)

        def progress(stage: str, _detail: str = "") -> None:
            task.stage = stage
            if on_update:
                on_update(task, total)

        try:
            task.result = executor(task, progress)
        except Exception as exc:  # One task must not terminate the queue.
            task.status = "failed"
            task.stage = str(getattr(exc, "stage", None) or task.stage or "Unknown")
            task.error = str(exc) or exc.__class__.__name__
        else:
            task.status = "success"
            task.stage = "Done"
        if on_update:
            on_update(task, total)
    return BatchSummary(tasks)


def format_summary(summary: BatchSummary) -> str:
    lines = [
        f"Total: {summary.total}",
        f"Success: {summary.success}",
        f"Failed: {summary.failed}",
    ]
    failures = [task for task in summary.tasks if task.status == "failed"]
    if failures:
        lines.extend(["", "Failed tasks:"])
        for task in failures:
            lines.append(f"- [{task.index}] {task.url}")
            lines.append(f"  stage: {task.stage}")
            lines.append(f"  reason: {task.error}")
    return "\n".join(lines)
