#!/usr/bin/env python3
"""Thin curses frontend for the standalone English2Meaning pipeline."""

from __future__ import annotations

import argparse
import curses
import datetime as dt
import json
import os
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
PIPELINE = PROJECT_DIR / "pipeline.py"


@dataclass
class State:
    video: Path | None = None
    output: Path | None = None
    stage: str = "等待输入"
    result: str = ""
    elapsed_s: float | None = None
    log: list[str] = field(default_factory=list)
    metrics: dict[str, int] = field(default_factory=dict)


def clean_path(value: str) -> Path:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return Path(value).expanduser().resolve()


def default_output(video: Path) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return PROJECT_DIR / "runs" / f"{video.stem}-{stamp}"


def add_log(state: State, message: str) -> None:
    state.log.append(message)
    del state.log[:-80]


def put(stdscr: curses.window, row: int, text: str, attribute: int = 0) -> None:
    height, width = stdscr.getmaxyx()
    if row < 0 or row >= height - 1 or width < 1:
        return
    try:
        stdscr.addnstr(row, 0, text, max(width - 1, 0), attribute)
    except curses.error:
        pass


def prompt(stdscr: curses.window, label: str) -> str:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning TUI")
    put(stdscr, 2, label)
    stdscr.refresh()
    curses.echo()
    try:
        value = stdscr.getstr(3, 0).decode("utf-8", errors="replace")
    finally:
        curses.noecho()
    return value.strip()


def read_metrics(output: Path | None) -> dict[str, int]:
    if output is None:
        return {}
    metrics: dict[str, int] = {}
    try:
        transcript = json.loads((output / "transcript.json").read_text(encoding="utf-8"))
        metrics["segments"] = len(transcript.get("segments", []))
    except (OSError, json.JSONDecodeError):
        pass
    try:
        points = json.loads((output / "visual-points.json").read_text(encoding="utf-8"))
        if isinstance(points, dict):
            points = points.get("points", [])
        metrics["points"] = len(points) if isinstance(points, list) else 0
    except (OSError, json.JSONDecodeError):
        pass
    try:
        frames = json.loads((output / "frames.json").read_text(encoding="utf-8"))
        metrics["frames"] = sum(
            len(point.get("frames", []))
            for point in frames.get("points", [])
            if isinstance(point, dict)
        )
    except (OSError, json.JSONDecodeError):
        pass
    if output is not None and (output / "article.md").is_file():
        metrics["article"] = 1
    return metrics


def stage_for_line(line: str) -> str | None:
    stages = {
        "[1/6]": "音频",
        "[2/6]": "Whisper ASR",
        "[3/6]": "Transcript / prompt",
        "[4/6]": "Visual Selection",
        "[5/6]": "Article",
        "[6/6]": "Frames",
    }
    for marker, stage in stages.items():
        if marker in line:
            return stage
    return None


def draw_main(stdscr: curses.window, state: State) -> None:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning TUI", curses.A_BOLD)
    put(stdscr, 1, "Video → transcript → article + images")
    put(stdscr, 3, f"Video:  {state.video or '<按 V 输入视频路径>'}")
    put(stdscr, 4, f"Output: {state.output or '<运行时自动生成到项目 runs/>'}")
    put(stdscr, 6, f"Stage:  {state.stage}")
    if state.result:
        put(stdscr, 7, f"Result: {state.result}")
    if state.elapsed_s is not None:
        put(stdscr, 8, f"Elapsed: {state.elapsed_s:.2f}s")

    log_row = 11
    if state.result == "成功":
        put(stdscr, 10, "✓ Audio   ✓ ASR   ✓ Visual Selection   ✓ Frames   ✓ Article")
        put(stdscr, 11, "Results:")
        put(
            stdscr,
            12,
            "Article generated: "
            + ("article.md" if state.metrics.get("article") else "not generated"),
        )
        put(
            stdscr,
            13,
            f"Frames: {state.metrics.get('frames', 0)}    "
            f"Visual points: {state.metrics.get('points', 0)}    "
            f"Transcript segments: {state.metrics.get('segments', 0)}",
        )
        log_row = 15
    elif state.metrics:
        put(
            stdscr,
            10,
            "Metrics: "
            f"segments={state.metrics.get('segments', 0)}  "
            f"points={state.metrics.get('points', 0)}  "
            f"frames={state.metrics.get('frames', 0)}",
        )
    put(stdscr, log_row, "Recent pipeline output:")
    height, _ = stdscr.getmaxyx()
    visible = max(height - log_row - 4, 1)
    for index, line in enumerate(state.log[-visible:], start=log_row + 1):
        put(stdscr, index, line)
    put(stdscr, height - 3, "[R] Run  [V] Video  [S] Output Dir")
    put(stdscr, height - 2, "[A] Article  [T] Transcript  [I] Images  [O] Open Output  [D] Debug  [Q] Quit")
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
        elif key == curses.KEY_NPAGE or key == ord(" "):
            offset = min(offset + visible, max(len(lines) - visible, 0))
        elif key == curses.KEY_PPAGE:
            offset = max(offset - visible, 0)


def show_output_file(stdscr: curses.window, title: str, path: Path) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        lines = [f"无法读取 {path}: {exc}"]
    show_lines(stdscr, f"{title} · {path}", lines or ["<空>"])


def show_debug(stdscr: curses.window, output: Path) -> None:
    files = (
        "visual-points.json",
        "selector.json",
        "frames.json",
        "analysis_bundle.md",
    )
    lines: list[str] = []
    for filename in files:
        path = output / filename
        lines.extend([f"--- {filename} ---", f"{path}"])
        try:
            content = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            content = [f"无法读取：{exc}"]
        lines.extend(content or ["<空>"])
        lines.append("")
    show_lines(stdscr, f"Debug · {output}", lines)


def open_images(stdscr: curses.window, state: State) -> None:
    if state.output is None:
        return
    frames_dir = state.output / "frames"
    if frames_dir.is_dir():
        subprocess.run(["open", str(frames_dir)], check=False)
        add_log(state, f"已请求 Finder 打开图片目录：{frames_dir}")
        return
    manifest = state.output / "frames.json"
    if manifest.is_file():
        show_output_file(stdscr, "Frames manifest", manifest)
    else:
        show_lines(stdscr, "Images", [f"找不到图片目录：{frames_dir}"])


def run_pipeline(stdscr: curses.window, state: State) -> None:
    if state.video is None or not state.video.is_file():
        add_log(state, "请输入一个存在的视频文件（按 V）。")
        state.result = "未运行"
        return
    if state.output is None:
        state.output = default_output(state.video)
    if not PIPELINE.is_file():
        add_log(state, f"找不到 pipeline.py：{PIPELINE}")
        state.result = "失败"
        return

    command = [
        sys.executable,
        str(PIPELINE),
        str(state.video),
        "--output",
        str(state.output),
    ]
    state.stage = "启动"
    state.result = "运行中"
    state.elapsed_s = None
    state.metrics = {}
    state.log.clear()
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        add_log(state, f"无法启动 pipeline：{exc}")
        state.result = "失败"
        return

    assert process.stdout is not None
    descriptor = process.stdout.fileno()
    os.set_blocking(descriptor, False)
    buffer = b""
    interrupted = False
    try:
        curses.curs_set(0)
    except curses.error:
        pass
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
                            add_log(state, line)
                            stage = stage_for_line(line)
                            if stage:
                                state.stage = stage
            key = stdscr.getch()
            if key in (ord("q"), ord("Q")):
                process.terminate()
                interrupted = True
                add_log(state, "已请求停止当前运行……")
                break
            draw_main(stdscr, state)

        if interrupted:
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
        if buffer.strip():
            for part in buffer.split(b"\n"):
                line = part.decode("utf-8", errors="replace").strip()
                if line:
                    add_log(state, line)
    finally:
        stdscr.nodelay(False)

    state.elapsed_s = time.monotonic() - started
    if interrupted:
        state.stage = "已停止"
        state.result = "已停止"
    elif process.returncode == 0:
        state.stage = "完成"
        state.result = "成功"
        state.metrics = read_metrics(state.output)
    else:
        state.stage = "失败"
        state.result = f"失败（退出码 {process.returncode}）"
    draw_main(stdscr, state)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="可选：启动时直接指定视频")
    parser.add_argument("--output", type=Path, help="可选：指定输出目录；省略时自动生成")
    return parser.parse_args(argv)


def app(stdscr: curses.window, args: argparse.Namespace) -> None:
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    state = State(
        video=args.video.expanduser().resolve() if args.video else None,
        output=args.output.expanduser().resolve() if args.output else None,
    )
    if state.video is None:
        value = prompt(stdscr, "输入视频路径（可直接粘贴 Finder 路径）：")
        if value:
            state.video = clean_path(value)

    while True:
        draw_main(stdscr, state)
        key = stdscr.getch()
        if key in (ord("q"), ord("Q")):
            return
        if key in (ord("v"), ord("V")):
            value = prompt(stdscr, "输入视频路径：")
            if value:
                state.video = clean_path(value)
                if args.output is None:
                    state.output = None
                state.result = "已更新视频"
            continue
        if key in (ord("s"), ord("S")):
            value = prompt(stdscr, "输入输出目录（留空则下次自动生成）：")
            state.output = clean_path(value) if value else None
            state.result = "已更新输出目录"
            continue
        if key in (ord("r"), ord("R")):
            run_pipeline(stdscr, state)
            continue
        if key in (ord("a"), ord("A")) and state.output:
            show_output_file(stdscr, "Article", state.output / "article.md")
            continue
        if key in (ord("t"), ord("T")) and state.output:
            show_output_file(stdscr, "Transcript", state.output / "transcript.txt")
            continue
        if key in (ord("i"), ord("I")) and state.output:
            open_images(stdscr, state)
            continue
        if key in (ord("d"), ord("D")) and state.output:
            show_debug(stdscr, state.output)
            continue
        if key in (ord("o"), ord("O")) and state.output and state.output.exists():
            subprocess.run(["open", str(state.output)], check=False)
            add_log(state, f"已请求 Finder 打开：{state.output}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        curses.wrapper(app, args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
