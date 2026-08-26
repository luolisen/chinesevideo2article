#!/usr/bin/env python3
"""CLI and Python 3.12 curses queue UI for ChineseVideo2Article."""

from __future__ import annotations

import argparse
import curses
import os
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from batch import BatchSummary, BatchTask, format_summary, make_tasks, parse_batch_file, run_batch
from knowledge import (
    KnowledgeSelectionCancelled,
    argparse_knowledge,
    knowledge_symbol,
    resolve_knowledge,
    validate_knowledge,
)
from pipeline import (
    DEFAULT_ARTICLE_MAX_TOKENS,
    DEFAULT_ARTICLE_MODEL,
    DEFAULT_RUNS_DIR,
    DEFAULT_WHISPER_MODEL,
    PipelineError,
    check_prerequisites,
    process_url,
)


PROJECT_DIR = Path(__file__).resolve().parent
PIPELINE = PROJECT_DIR / "pipeline.py"
PIPELINE_STAGES = ("Source", "Audio", "Whisper ASR", "Transcript", "Article", "Obsidian")


@dataclass
class TuiState:
    queue: list[BatchTask] = field(default_factory=list)
    selected: int = 0
    current_index: int | None = None
    current_stage: str = "Pending"
    current_output: Path | None = None
    logs: dict[int, list[str]] = field(default_factory=dict)
    summary: BatchSummary | None = None
    view: str = "queue"
    message: str = ""


def put(stdscr: curses.window, row: int, text: str, attribute: int = 0) -> None:
    height, width = stdscr.getmaxyx()
    if row < 0 or row >= height - 1 or width < 1:
        return
    try:
        stdscr.addnstr(row, 0, text, max(width - 1, 0), attribute)
    except curses.error:
        pass


def is_enter(key: int) -> bool:
    return key in (10, 13, curses.KEY_ENTER)


def status_symbol(status: str) -> str:
    return {"pending": "○", "running": "●", "success": "✓", "failed": "!"}.get(status, "?")


def draw_queue(stdscr: curses.window, state: TuiState) -> None:
    stdscr.erase()
    put(stdscr, 0, "ChineseVideo2Article", curses.A_BOLD)
    put(stdscr, 2, "Queue:")
    if not state.queue:
        put(stdscr, 4, "<empty>")
    for row, task in enumerate(state.queue, start=4):
        marker = ">" if task.index - 1 == state.selected else " "
        put(
            stdscr,
            row,
            f"{marker} {task.index}. {status_symbol(task.status)} {knowledge_symbol(task.knowledge)} "
            f"{task.stage:<12} {task.url}",
        )
    if state.message:
        put(stdscr, max(6, len(state.queue) + 6), f"! {state.message}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 3, "↑/↓ Select  [A] Add URL  [D] Delete  [C] Clear")
    put(stdscr, height - 2, "[Enter] Run Queue  [Q] Quit")
    stdscr.refresh()


def draw_running(stdscr: curses.window, state: TuiState) -> None:
    stdscr.erase()
    put(stdscr, 0, "ChineseVideo2Article", curses.A_BOLD)
    current = state.current_index or 0
    put(stdscr, 2, f"Task {current} / {len(state.queue)}")
    if state.queue and 0 < current <= len(state.queue):
        put(stdscr, 3, state.queue[current - 1].url)
        task = state.queue[current - 1]
        put(stdscr, 4, f"Knowledge: {task.knowledge} ({knowledge_symbol(task.knowledge)})")
    put(stdscr, 5, f"Current stage: {state.current_stage}")
    for row, stage in enumerate(PIPELINE_STAGES, start=7):
        if stage == state.current_stage:
            symbol = "●"
        elif current and state.queue[current - 1].stage == "Done":
            symbol = "✓"
        else:
            symbol = "○"
        put(stdscr, row, f"{symbol} {stage}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 2, "[Q] Stop current task and end this queue")
    stdscr.refresh()


def draw_summary(stdscr: curses.window, state: TuiState) -> None:
    stdscr.erase()
    put(stdscr, 0, "ChineseVideo2Article", curses.A_BOLD)
    summary = state.summary
    if summary is None:
        put(stdscr, 3, "No batch summary")
    else:
        put(stdscr, 2, f"Total: {summary.total}")
        put(stdscr, 3, f"Success: {summary.success}")
        put(stdscr, 4, f"Failed: {summary.failed}")
        for row, task in enumerate(summary.tasks, start=6):
            suffix = f" — {task.error}" if task.status == "failed" else ""
            put(stdscr, row, f"{task.index}. {status_symbol(task.status)} {task.stage} {task.url}{suffix}")
    if state.message:
        put(stdscr, max(12, len(state.queue) + 8), f"! {state.message}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 3, "[A] Article  [T] Transcript  [O] Open Output  [D] Details")
    put(stdscr, height - 2, "[N] New Queue  [Q] Quit")
    stdscr.refresh()


def show_lines(stdscr: curses.window, title: str, lines: list[str]) -> None:
    offset = 0
    stdscr.keypad(True)
    while True:
        stdscr.erase()
        height, _ = stdscr.getmaxyx()
        put(stdscr, 0, title, curses.A_BOLD)
        visible = max(height - 3, 1)
        for index, line in enumerate(lines[offset : offset + visible], start=1):
            put(stdscr, index, line)
        put(stdscr, height - 2, "↑/↓ 或 J/K 滚动 · Space 翻页 · Q/Esc 返回")
        stdscr.refresh()
        key = stdscr.getch()
        if key in (ord("q"), ord("Q"), 27):
            return
        if key in (curses.KEY_DOWN, ord("j")):
            offset = min(offset + 1, max(len(lines) - visible, 0))
        elif key in (curses.KEY_UP, ord("k")):
            offset = max(offset - 1, 0)
        elif key in (curses.KEY_NPAGE, ord(" ")):
            offset = min(offset + visible, max(len(lines) - visible, 0))
        elif key == curses.KEY_PPAGE:
            offset = max(offset - visible, 0)


def ask_knowledge_curses(
    stdscr: curses.window,
    explicit: str | None = None,
) -> tuple[str, str] | None:
    if explicit is not None:
        return validate_knowledge(explicit), "explicit"
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 8, "是否加入知识库？")
    put(stdscr, height - 7, "[Y] 是：以后可以整理成概念或主题导航")
    put(stdscr, height - 6, "[N] 否：只保存原始文章/学习资料")
    put(stdscr, height - 5, "[C] 取消")
    stdscr.refresh()
    while True:
        key = stdscr.getch()
        if key in (ord("y"), ord("Y")):
            return "include", "tui-interactive"
        if key in (ord("n"), ord("N")):
            return "exclude", "tui-interactive"
        if key in (ord("c"), ord("C"), 27):
            return None
        put(stdscr, height - 4, "请输入 Y、N 或 C。")
        stdscr.refresh()


def add_url(stdscr: curses.window, state: TuiState, explicit_knowledge: str | None = None) -> None:
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 4, "URL: ")
    try:
        curses.curs_set(1)
    except curses.error:
        pass
    curses.echo()
    try:
        raw = stdscr.getstr(height - 4, 5, 4096).decode("utf-8", errors="replace").strip()
    finally:
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass
    if raw:
        selection = ask_knowledge_curses(stdscr, explicit_knowledge)
        if selection is None:
            state.message = "已取消，本 URL 未加入队列"
            return
        selected, origin = selection
        state.queue.append(
            BatchTask(
                index=len(state.queue) + 1,
                url=raw,
                knowledge=selected,
                knowledge_origin=origin,
            )
        )
        state.selected = len(state.queue) - 1
        state.message = ""
    else:
        state.message = "URL 不能为空"


def delete_selected(state: TuiState) -> None:
    if not state.queue:
        return
    del state.queue[state.selected]
    for index, task in enumerate(state.queue, start=1):
        task.index = index
    state.selected = min(state.selected, max(len(state.queue) - 1, 0))


def _pipeline_command(task: BatchTask, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, str(PIPELINE), task.url]
    if args.output:
        command.extend(["--output-root", str(args.output.expanduser().resolve())])
    if args.force:
        command.append("--force")
    if args.asr_only:
        command.append("--asr-only")
    command.extend(["--whisper-model", args.whisper_model, "--article-model", args.article_model])
    command.extend(["--article-max-tokens", str(args.article_max_tokens)])
    if args.article_context_tokens is not None:
        command.extend(["--article-context-tokens", str(args.article_context_tokens)])
    if args.article_chunk_tokens is not None:
        command.extend(["--article-chunk-tokens", str(args.article_chunk_tokens)])
    command.extend(["--knowledge", validate_knowledge(task.knowledge)])
    if args.obsidian_dir:
        command.extend(["--obsidian-dir", str(args.obsidian_dir.expanduser().resolve())])
    return command


def _record_pipeline_line(state: TuiState, task: BatchTask, line: str) -> None:
    state.logs.setdefault(task.index, []).append(line)
    state.logs[task.index] = state.logs[task.index][-160:]
    if line.startswith("Run output:"):
        task.run_dir = Path(line.split(":", 1)[1].strip())
    if line.startswith("run:") and task.run_dir is None:
        task.run_dir = Path(line.split(":", 1)[1].strip())
    if line.startswith("[") and "]" in line:
        stage = line[1 : line.find("]")]
        if stage in PIPELINE_STAGES:
            task.stage = stage
            state.current_stage = stage
        elif stage == "Done":
            task.stage = "Done"
            state.current_stage = "Done"


def _run_one_subprocess(stdscr: curses.window, state: TuiState, task: BatchTask, args: argparse.Namespace) -> bool:
    command = _pipeline_command(task, args)
    try:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        task.status = "failed"
        task.stage = "Source"
        task.error = f"无法启动 pipeline：{exc}"
        return False
    assert process.stdout is not None
    descriptor = process.stdout.fileno()
    os.set_blocking(descriptor, False)
    buffer = b""
    stop_requested = False
    stdscr.nodelay(True)
    try:
        while process.poll() is None:
            ready, _, _ = select.select([descriptor], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(descriptor, 8192)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    buffer += chunk.replace(b"\r", b"\n")
                    parts = buffer.split(b"\n")
                    buffer = parts.pop()
                    for part in parts:
                        line = part.decode("utf-8", errors="replace").strip()
                        if line:
                            _record_pipeline_line(state, task, line)
            key = stdscr.getch()
            if key in (ord("q"), ord("Q")):
                process.terminate()
                stop_requested = True
                break
            draw_running(stdscr, state)
        if stop_requested:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            process.wait()
        try:
            while True:
                chunk = os.read(descriptor, 8192)
                if not chunk:
                    break
                buffer += chunk.replace(b"\r", b"\n")
        except BlockingIOError:
            pass
        for part in buffer.split(b"\n"):
            line = part.decode("utf-8", errors="replace").strip()
            if line:
                _record_pipeline_line(state, task, line)
    finally:
        stdscr.nodelay(False)
    if stop_requested:
        task.status = "failed"
        task.stage = state.current_stage or "Source"
        task.error = "用户停止当前任务"
        return False
    if process.returncode == 0:
        task.status = "success"
        task.stage = "Done"
        if task.run_dir:
            state.current_output = task.run_dir
        return True
    task.status = "failed"
    if task.run_dir:
        state.current_output = task.run_dir
    task.error = next(
        (line for line in reversed(state.logs.get(task.index, [])) if line),
        f"pipeline exited with {process.returncode}",
    )
    return False


def run_tui_queue(stdscr: curses.window, state: TuiState, args: argparse.Namespace) -> None:
    try:
        check_prerequisites()
    except PipelineError as exc:
        state.message = str(exc)
        state.view = "queue"
        return
    state.message = ""
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    for task in state.queue:
        if task.status in ("success", "failed"):
            continue
        state.current_index = task.index
        state.current_stage = "Source"
        task.status = "running"
        task.stage = "Source"
        draw_running(stdscr, state)
        ok = _run_one_subprocess(stdscr, state, task, args)
        if not ok and task.error == "用户停止当前任务":
            for pending in state.queue:
                if pending.status == "pending":
                    pending.error = "队列因用户停止而未运行"
            break
    state.current_index = None
    state.summary = BatchSummary(state.queue)
    state.view = "summary"


def show_task_file(stdscr: curses.window, state: TuiState, filename: str, title: str) -> None:
    if state.current_output is None:
        show_lines(stdscr, title, ["当前没有成功任务的 run output"])
        return
    path = state.current_output / filename
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        lines = [f"无法读取 {path}: {exc}"]
    show_lines(stdscr, f"{title} · {path}", lines or ["<空>"])


def show_details(stdscr: curses.window, state: TuiState) -> None:
    if state.current_output is None:
        show_lines(stdscr, "Details", ["当前没有成功任务的 run output"])
        return
    files = (
        "metadata.json",
        "metadata.stderr.log",
        "audio-download.stderr.log",
        "audio-normalize.stderr.log",
        "transcript.json",
        "transcript.txt",
        "article_chunks.json",
        "analysis_bundle.md",
        "error.json",
    )
    lines = [f"Run output: {state.current_output}", ""]
    task_index = max((task.index for task in state.queue if task.run_dir == state.current_output), default=None)
    if task_index is not None:
        lines.extend(["--- pipeline output ---", *state.logs.get(task_index, []), ""])
    for filename in files:
        path = state.current_output / filename
        lines.extend([f"--- {filename} ---", str(path)])
        try:
            content = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            content = [f"无法读取或不是文本文件：{exc}"]
        lines.extend(content or ["<空>"])
        lines.append("")
    show_lines(stdscr, f"Details · {state.current_output}", lines)


def open_output(state: TuiState) -> None:
    if state.current_output and state.current_output.exists():
        subprocess.run(["open", str(state.current_output)], check=False)
        state.message = f"已请求打开：{state.current_output}"


def draw_main(stdscr: curses.window, state: TuiState) -> None:
    if state.view == "summary":
        draw_summary(stdscr, state)
    elif state.view == "running":
        draw_running(stdscr, state)
    else:
        draw_queue(stdscr, state)


def tui_app(stdscr: curses.window, state: TuiState, args: argparse.Namespace) -> None:
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.keypad(True)
    while True:
        draw_main(stdscr, state)
        key = stdscr.getch()
        if state.view == "queue":
            if key in (ord("q"), ord("Q")):
                return
            if key in (curses.KEY_DOWN, ord("j")) and state.queue:
                state.selected = min(state.selected + 1, len(state.queue) - 1)
            elif key in (curses.KEY_UP, ord("k")) and state.queue:
                state.selected = max(state.selected - 1, 0)
            elif key in (ord("a"), ord("A")):
                add_url(stdscr, state, getattr(args, "knowledge", None))
            elif key in (ord("d"), ord("D")):
                delete_selected(state)
            elif key in (ord("c"), ord("C")):
                state.queue.clear()
                state.selected = 0
                state.message = ""
            elif is_enter(key):
                if not state.queue:
                    state.message = "请先加入至少一个 URL"
                else:
                    state.view = "running"
                    run_tui_queue(stdscr, state, args)
        elif state.view == "running":
            continue
        else:
            if key in (ord("q"), ord("Q")):
                return
            if key in (ord("a"), ord("A")):
                show_task_file(stdscr, state, "article.md", "Article")
            elif key in (ord("t"), ord("T")):
                show_task_file(stdscr, state, "transcript.txt", "Transcript")
            elif key in (ord("o"), ord("O")):
                open_output(state)
            elif key in (ord("d"), ord("D")):
                show_details(stdscr, state)
            elif key in (ord("n"), ord("N")):
                state.queue.clear()
                state.selected = 0
                state.summary = None
                state.current_output = None
                state.logs.clear()
                state.message = ""
                state.view = "queue"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="*", help="一个或多个 Bilibili URL；多个 URL 顺序执行")
    parser.add_argument("--batch", type=Path, help="URL 文本文件；一行一个 URL，# 开头为注释")
    parser.add_argument("--output", type=Path, help="单 URL 时为 run 目录；批处理时为 runs 根目录")
    parser.add_argument("--force", action="store_true", help="按 contract 校验后逐任务复用缓存")
    parser.add_argument("--asr-only", action="store_true", help="只完成音频、ASR 和 transcript")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--article-model", default=DEFAULT_ARTICLE_MODEL)
    parser.add_argument("--article-max-tokens", type=int, default=DEFAULT_ARTICLE_MAX_TOKENS)
    parser.add_argument("--article-context-tokens", type=int)
    parser.add_argument("--article-chunk-tokens", type=int)
    parser.add_argument(
        "--knowledge",
        type=argparse_knowledge,
        choices=("include", "exclude"),
        help="知识库选择；缺省时交互询问，非交互默认为 exclude",
    )
    parser.add_argument(
        "--obsidian-dir",
        type=Path,
        help="Obsidian Source mirror 目录；默认 $HOME/Obsidian/Sources/CV2A",
    )
    return parser.parse_args(argv)


def collect_urls(args: argparse.Namespace) -> list[str]:
    if args.batch and args.urls:
        raise ValueError("--batch 不能与位置参数 URL 同时使用")
    if args.batch:
        return parse_batch_file(args.batch)
    if not args.urls:
        return []
    return [url.strip() for url in args.urls if url.strip()]


def run_cli(args: argparse.Namespace, urls: list[str]) -> int:
    try:
        selected_knowledge, knowledge_origin = resolve_knowledge(
            getattr(args, "knowledge", None),
            interactive=sys.stdin.isatty() and sys.stdout.isatty(),
        )
    except KnowledgeSelectionCancelled as exc:
        print(str(exc), file=sys.stderr)
        return 130
    if knowledge_origin == "non-interactive-default":
        print(
            "[Knowledge] 未提供 --knowledge 且当前为非交互模式，安全默认 exclude（仅保存为 Source）",
            flush=True,
        )
    try:
        binaries = check_prerequisites()
    except PipelineError as exc:
        print(f"[{exc.stage}] {exc}", file=sys.stderr)
        return 1
    tasks = make_tasks(
        urls,
        knowledge=selected_knowledge,
        knowledge_origin=knowledge_origin,
    )
    single_output = args.output if len(tasks) == 1 and not args.batch else None
    # A single explicit --output is the run directory itself; only batch
    # input uses that path as an output root. Passing both values makes the
    # pipeline reject an otherwise valid documented CLI invocation.
    output_root = args.output if single_output is None and args.output else None

    def executor(task: BatchTask, progress) -> object:
        return process_url(
            task.url,
            output_dir=single_output,
            output_root=output_root,
            force=args.force,
            asr_only=args.asr_only,
            whisper_model=args.whisper_model,
            article_model=args.article_model,
            article_max_tokens=args.article_max_tokens,
            article_context_tokens=args.article_context_tokens,
            article_chunk_tokens=args.article_chunk_tokens,
            obsidian_dir=args.obsidian_dir,
            knowledge=task.knowledge,
            knowledge_origin=task.knowledge_origin,
            binaries=binaries,
            progress=progress,
        )

    def on_update(task: BatchTask, total: int) -> None:
        if task.status == "running":
            print(f"[{task.index}/{total}] running stage={task.stage} {task.url}", flush=True)
        elif task.status == "success":
            print(f"[{task.index}/{total}] success run={task.result.run_dir}", flush=True)
        elif task.status == "failed":
            print(f"[{task.index}/{total}] failed stage={task.stage}: {task.error}", flush=True)

    summary = run_batch(tasks, executor, on_update=on_update)
    print(format_summary(summary))
    return 1 if summary.failed else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        urls = collect_urls(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if urls:
        return run_cli(args, urls)
    try:
        curses.wrapper(tui_app, TuiState(), args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
