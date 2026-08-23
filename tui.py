#!/usr/bin/env python3
"""Thin curses frontend for the standalone English2Meaning pipeline."""

from __future__ import annotations

import argparse
import curses
import datetime as dt
import json
import math
import os
import re
import select
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
PIPELINE = PROJECT_DIR / "pipeline.py"
OBSIDIAN_MIRROR_DIR = Path("/Users/alan/Obsidian/E2M")
PIPELINE_STAGES = (
    "Audio",
    "Whisper ASR",
    "Transcript / prompt",
    "Visual Selection",
    "Article",
    "Frames",
    "Obsidian",
)


@dataclass
class VideoInfo:
    duration_s: float | None = None
    container: str | None = None
    error: str | None = None


@dataclass
class StageState:
    status: str = "pending"  # pending, running, done, failed
    elapsed_s: float | None = None


def new_stage_states() -> dict[str, StageState]:
    return {name: StageState() for name in PIPELINE_STAGES}


@dataclass
class State:
    video: Path | None = None
    video_info: VideoInfo | None = None
    output: Path | None = None
    output_explicit: bool = False
    view: str = "home"
    stage: str = "等待输入"
    result: str = ""
    elapsed_s: float | None = None
    log: list[str] = field(default_factory=list)
    metrics: dict[str, int] = field(default_factory=dict)
    stages: dict[str, StageState] = field(default_factory=new_stage_states)
    mirror_path: Path | None = None
    mirror_error: str | None = None
    message: str = ""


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
    del state.log[:-120]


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


def probe_video(video: Path) -> VideoInfo:
    """Read only metadata that ffprobe actually returns; never infer it."""

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return VideoInfo(error="找不到 ffprobe，无法读取视频 metadata")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration,format_name",
            "-of",
            "json",
            str(video),
        ],
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        return VideoInfo(error=f"ffprobe 读取失败：{detail or '未知错误'}")
    try:
        payload = json.loads(result.stdout)
        metadata = payload["format"]
        duration = float(metadata["duration"])
        container = str(metadata["format_name"])
        if not math.isfinite(duration) or duration <= 0 or not container:
            raise ValueError
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc) or "metadata 字段缺失或无效"
        return VideoInfo(error=f"ffprobe 返回的 metadata 无效：{detail}")
    return VideoInfo(duration_s=duration, container=container)


def choose_video_file() -> tuple[Path | None, str | None]:
    """Open Apple's native file picker without restricting extensions."""

    osascript = shutil.which("osascript")
    if osascript is None:
        return None, "找不到 macOS osascript，无法打开原生文件选择器"
    script = (
        'set chosenFile to choose file with prompt '
        '"Choose a video for English2Meaning"\n'
        "return POSIX path of chosenFile"
    )
    result = subprocess.run(
        [osascript, "-e", script],
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        lowered = detail.lower()
        if "user canceled" in lowered or "user cancelled" in lowered:
            return None, None
        return None, f"文件选择器失败：{detail or '未知错误'}"
    raw_path = result.stdout.strip()
    if not raw_path:
        return None, None
    selected = clean_path(raw_path)
    if not selected.is_file():
        return None, f"文件选择器返回的路径不是文件：{selected}"
    return selected, None


def select_video(state: State, video: Path) -> None:
    video = video.expanduser().resolve()
    if not video.is_file():
        state.video = None
        state.video_info = None
        state.view = "home"
        state.message = f"找不到视频文件：{video}"
        return
    state.video = video
    state.video_info = probe_video(video)
    state.view = "selected"
    state.stage = "等待运行"
    state.result = ""
    state.elapsed_s = None
    state.metrics = {}
    state.stages = new_stage_states()
    state.mirror_path = None
    state.mirror_error = None
    state.message = ""
    if not state.output_explicit:
        state.output = None


def pick_video(stdscr: curses.window, state: State) -> None:
    """Temporarily release curses so the native macOS dialog owns the UI."""

    try:
        curses.def_prog_mode()
        curses.endwin()
    except curses.error:
        pass
    try:
        selected, error = choose_video_file()
    finally:
        try:
            curses.reset_prog_mode()
            stdscr.clear()
            stdscr.refresh()
        except curses.error:
            pass
    if error:
        state.message = error
    elif selected is not None:
        select_video(state, selected)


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
    if (output / "article.md").is_file():
        metrics["article"] = 1
    return metrics


def set_stage(
    state: State,
    name: str,
    status: str,
    elapsed_s: float | None = None,
) -> None:
    stage = state.stages[name]
    stage.status = status
    if elapsed_s is not None:
        stage.elapsed_s = elapsed_s


def complete_stages_before(state: State, name: str) -> None:
    for stage_name in PIPELINE_STAGES:
        if stage_name == name:
            break
        if state.stages[stage_name].status == "pending":
            set_stage(state, stage_name, "done")


def update_stage_from_line(state: State, line: str) -> None:
    """Parse the markers emitted by the current six-stage pipeline."""

    if "[1/6]" in line:
        if "复用" in line:
            set_stage(state, "Audio", "done")
            set_stage(state, "Whisper ASR", "done")
            set_stage(state, "Transcript / prompt", "running")
            state.stage = "Transcript / prompt"
        else:
            set_stage(state, "Audio", "running")
            state.stage = "Audio"
        return
    if "[2/6]" in line:
        set_stage(state, "Audio", "done")
        set_stage(state, "Whisper ASR", "running")
        state.stage = "Whisper ASR"
        return
    if "[3/6]" in line:
        set_stage(state, "Audio", "done")
        set_stage(state, "Whisper ASR", "done")
        set_stage(state, "Transcript / prompt", "running")
        state.stage = "Transcript / prompt"
        return
    if "ASR seconds:" in line:
        match = re.search(r"ASR seconds:\s*([0-9.]+)", line)
        elapsed = float(match.group(1)) if match else None
        set_stage(state, "Whisper ASR", "done", elapsed)
        return
    if "[4/6]" in line:
        set_stage(state, "Transcript / prompt", "done")
        if "使用 points JSON" in line:
            set_stage(state, "Visual Selection", "done")
            state.stage = "Visual Selection"
        else:
            set_stage(state, "Visual Selection", "running")
            state.stage = "Visual Selection"
        return
    if "selector points:" in line:
        match = re.search(r"elapsed:\s*([0-9.]+)s", line)
        elapsed = float(match.group(1)) if match else None
        set_stage(state, "Visual Selection", "done", elapsed)
        state.stage = "Visual Selection"
        return
    if "[5/6]" in line:
        complete_stages_before(state, "Article")
        set_stage(state, "Article", "running")
        state.stage = "Article"
        return
    if "article chars:" in line:
        match = re.search(r"elapsed:\s*([0-9.]+)s", line)
        elapsed = float(match.group(1)) if match else None
        set_stage(state, "Article", "done", elapsed)
        state.stage = "Article"
        return
    if "[6/6]" in line:
        complete_stages_before(state, "Frames")
        set_stage(state, "Frames", "running")
        state.stage = "Frames"
        return
    if line.startswith("visual points:") and "frames:" in line:
        set_stage(state, "Frames", "done")
        state.stage = "Frames"
        return
    if line.startswith("[Obsidian] success:"):
        mirror_text = line[len("[Obsidian] success:") :].strip()
        state.mirror_path = Path(mirror_text)
        set_stage(state, "Obsidian", "done")
        return
    if line.startswith("[Obsidian] failed:"):
        state.mirror_error = line[len("[Obsidian] failed:") :].strip()
        set_stage(state, "Obsidian", "failed")


def draw_stage(stdscr: curses.window, row: int, name: str, state: State) -> None:
    item = state.stages[name]
    symbol = {
        "done": "✓",
        "running": "●",
        "failed": "!",
        "pending": "○",
    }[item.status]
    text = f"{symbol} {name}"
    if item.elapsed_s is not None:
        text += f"    {item.elapsed_s:.2f}s"
    put(stdscr, row, text)


def draw_home(stdscr: curses.window, state: State) -> None:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning", curses.A_BOLD)
    put(stdscr, 3, "No video selected")
    put(stdscr, 5, "[Enter] Open Video")
    put(stdscr, 6, "[O] Open Video")
    put(stdscr, 8, "Obsidian:")
    put(stdscr, 9, str(OBSIDIAN_MIRROR_DIR))
    if state.message:
        put(stdscr, 11, f"! {state.message}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 2, "[Q] Quit")
    stdscr.refresh()


def draw_selected(stdscr: curses.window, state: State) -> None:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning", curses.A_BOLD)
    if state.video is None:
        draw_home(stdscr, state)
        return
    info = state.video_info
    put(stdscr, 2, "Video:")
    put(stdscr, 3, state.video.name)
    put(stdscr, 5, "Path:")
    put(stdscr, 6, str(state.video))
    row = 8
    if info and info.duration_s is not None:
        put(stdscr, row, f"Duration: {info.duration_s:.2f}s")
        row += 1
    if info and info.container:
        put(stdscr, row, f"Container: {info.container}")
        row += 1
    put(stdscr, row, f"Extension: {state.video.suffix or '<none>'}")
    row += 2
    if info and info.error:
        put(stdscr, row, f"! Metadata error: {info.error}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 2, "[Enter] Run  [C] Change Video  [Q] Back / Quit")
    stdscr.refresh()


def draw_running(stdscr: curses.window, state: State) -> None:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning", curses.A_BOLD)
    put(stdscr, 2, f"Running: {state.video.name if state.video else '<unknown>'}")
    put(stdscr, 3, f"Current: {state.stage}")
    for row, name in enumerate(PIPELINE_STAGES, start=5):
        draw_stage(stdscr, row, name, state)
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 2, "[Q] Stop current run")
    stdscr.refresh()


def draw_results(stdscr: curses.window, state: State) -> None:
    stdscr.erase()
    put(stdscr, 0, "English2Meaning", curses.A_BOLD)
    put(stdscr, 2, "✓ Complete" if state.result == "成功" else f"! {state.result or 'Failed'}")
    if state.video:
        put(stdscr, 3, f"Video: {state.video.name}")
    if state.elapsed_s is not None:
        put(stdscr, 4, f"Total: {state.elapsed_s:.2f}s")
    if state.output:
        put(stdscr, 6, f"Run output: {state.output}")
    put(stdscr, 8, f"Article: {'✓ article.md' if state.metrics.get('article') else 'not available'}")
    put(stdscr, 9, f"Transcript: {state.metrics.get('segments', 0)} segments")
    put(
        stdscr,
        10,
        f"Visual points: {state.metrics.get('points', 0)}    "
        f"Images: {state.metrics.get('frames', 0)}",
    )
    put(stdscr, 12, "Obsidian:")
    if state.mirror_path:
        put(stdscr, 13, f"✓ {state.mirror_path}")
    elif state.mirror_error:
        put(stdscr, 13, "! Obsidian copy failed")
        put(stdscr, 14, state.mirror_error)
    else:
        put(stdscr, 13, "○ no mirror status")
    if state.message:
        put(stdscr, 16, f"! {state.message}")
    height, _ = stdscr.getmaxyx()
    put(stdscr, height - 3, "[A] Article  [T] Transcript  [I] Images  [O] Open Output")
    put(stdscr, height - 2, "[N] New Video  [D] Details  [Q] Quit")
    stdscr.refresh()


def draw_main(stdscr: curses.window, state: State) -> None:
    if state.view == "selected":
        draw_selected(stdscr, state)
    elif state.view == "running":
        draw_running(stdscr, state)
    elif state.view == "results":
        draw_results(stdscr, state)
    else:
        draw_home(stdscr, state)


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


def show_output_file(stdscr: curses.window, title: str, path: Path) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        lines = [f"无法读取 {path}: {exc}"]
    show_lines(stdscr, f"{title} · {path}", lines or ["<空>"])


def show_details(stdscr: curses.window, state: State) -> None:
    if state.output is None:
        show_lines(stdscr, "Details", ["还没有 run output"])
        return
    files = (
        "visual-points.json",
        "selector.json",
        "frames.json",
        "visual_selection_prompt.md",
        "audio-16khz-mono.wav",
        "transcript.json",
        "analysis_bundle.md",
    )
    lines = [f"Run output: {state.output}", ""]
    lines.extend(["--- pipeline stdout ---", *state.log, ""])
    for filename in files:
        path = state.output / filename
        lines.extend([f"--- {filename} ---", str(path)])
        try:
            content = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            content = [f"无法读取或不是文本文件：{exc}"]
        lines.extend(content or ["<空>"])
        lines.append("")
    show_lines(stdscr, f"Details · {state.output}", lines)


def open_images(stdscr: curses.window, state: State) -> None:
    if state.output is None:
        return
    frames_dir = state.output / "frames"
    if frames_dir.is_dir():
        subprocess.run(["open", str(frames_dir)], check=False)
        state.message = f"已请求 Finder 打开图片目录：{frames_dir}"
        return
    show_lines(stdscr, "Images", [f"找不到图片目录：{frames_dir}"])


def open_output(state: State) -> None:
    if state.output and state.output.exists():
        subprocess.run(["open", str(state.output)], check=False)
        state.message = f"已请求 Finder 打开：{state.output}"


def run_pipeline(stdscr: curses.window, state: State) -> None:
    if state.video is None or not state.video.is_file():
        state.view = "home"
        state.message = "请输入一个存在的视频文件。"
        return
    if state.output is None:
        state.output = default_output(state.video)
    if not PIPELINE.is_file():
        state.view = "results"
        state.result = "失败"
        state.message = f"找不到 pipeline.py：{PIPELINE}"
        return

    command = [sys.executable, str(PIPELINE), str(state.video), "--output", str(state.output)]
    state.view = "running"
    state.stage = "启动"
    state.result = "运行中"
    state.elapsed_s = None
    state.metrics = {}
    state.stages = new_stage_states()
    state.mirror_path = None
    state.mirror_error = None
    state.message = ""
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
        state.view = "results"
        state.result = "失败"
        state.message = f"无法启动 pipeline：{exc}"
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
                            update_stage_from_line(state, line)
            key = stdscr.getch()
            if key in (ord("q"), ord("Q")):
                process.terminate()
                interrupted = True
                add_log(state, "已请求停止当前运行……")
                break
            draw_running(stdscr, state)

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
                    update_stage_from_line(state, line)
    finally:
        stdscr.nodelay(False)

    state.elapsed_s = time.monotonic() - started
    if interrupted:
        state.result = "已停止"
        state.stage = "已停止"
    elif process.returncode == 0:
        state.result = "成功"
        state.stage = "完成"
        state.metrics = read_metrics(state.output)
    else:
        state.result = f"失败（退出码 {process.returncode}）"
        state.stage = "失败"
        for name in PIPELINE_STAGES:
            if state.stages[name].status == "running":
                set_stage(state, name, "failed")
                break
        state.message = next((line for line in reversed(state.log) if line), "pipeline 失败")
    state.view = "results"
    draw_results(stdscr, state)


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
        output=args.output.expanduser().resolve() if args.output else None,
        output_explicit=args.output is not None,
    )
    if args.video is not None:
        select_video(state, args.video)

    while True:
        draw_main(stdscr, state)
        key = stdscr.getch()
        if state.view == "home":
            if key in (ord("q"), ord("Q")):
                return
            if is_enter(key) or key in (ord("o"), ord("O")):
                pick_video(stdscr, state)
            continue
        if state.view == "selected":
            if is_enter(key):
                run_pipeline(stdscr, state)
            elif key in (ord("c"), ord("C")):
                pick_video(stdscr, state)
            elif key in (ord("q"), ord("Q")):
                state.video = None
                state.video_info = None
                state.view = "home"
                state.message = ""
            continue
        if state.view == "running":
            # run_pipeline owns input polling while the subprocess is alive.
            continue
        if key in (ord("a"), ord("A")) and state.output:
            show_output_file(stdscr, "Article", state.output / "article.md")
        elif key in (ord("t"), ord("T")) and state.output:
            show_output_file(stdscr, "Transcript", state.output / "transcript.txt")
        elif key in (ord("i"), ord("I")):
            open_images(stdscr, state)
        elif key in (ord("o"), ord("O")):
            open_output(state)
        elif key in (ord("n"), ord("N")):
            pick_video(stdscr, state)
        elif key in (ord("d"), ord("D")):
            show_details(stdscr, state)
        elif key in (ord("q"), ord("Q")):
            return


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        curses.wrapper(app, args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
