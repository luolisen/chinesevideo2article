#!/usr/bin/env python3
"""Centralized yt-dlp acquisition layer for CV2A."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from knowledge import validate_knowledge


@dataclass
class CompletedCommand:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str


class AcquisitionError(RuntimeError):
    """A source metadata or audio acquisition failure with preserved stderr."""

    def __init__(self, stage: str, message: str, *, stderr: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.stderr = stderr


def run_command(command: list[str]) -> CompletedCommand:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    return CompletedCommand(command, result.returncode, result.stdout, result.stderr)


def _raise_if_failed(completed: CompletedCommand, stage: str) -> None:
    if completed.returncode == 0:
        return
    detail = (completed.stderr or completed.stdout).strip() or "无 stderr/stdout 输出"
    raise AcquisitionError(
        stage,
        f"外部命令失败（退出码 {completed.returncode}）：{detail}",
        stderr=completed.stderr,
    )


def _write_logs(output_dir: Path, prefix: str, completed: CompletedCommand) -> None:
    (output_dir / f"{prefix}.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / f"{prefix}.stderr.log").write_text(completed.stderr, encoding="utf-8")


def _parse_json_output(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    candidates = [text, *reversed([line.strip() for line in stdout.splitlines() if line.strip()])]
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise AcquisitionError("Source", "yt-dlp 成功但没有返回可解析的 metadata JSON")


def fetch_metadata(url: str, output_dir: Path, *, ytdlp: str = "yt-dlp") -> dict[str, Any]:
    """Ask yt-dlp for real extractor metadata without downloading media."""

    command = [ytdlp, "--no-playlist", "--dump-single-json", "--skip-download", url]
    completed = run_command(command)
    _write_logs(output_dir, "metadata", completed)
    _raise_if_failed(completed, "Source")
    try:
        return _parse_json_output(completed.stdout)
    except AcquisitionError:
        raise


def write_metadata(
    path: Path,
    source_url: str,
    extractor_metadata: dict[str, Any],
    *,
    knowledge: str | None = None,
    knowledge_origin: str | None = None,
) -> None:
    payload = {
        "schema": "cv2a.metadata.v1",
        "source_url": source_url,
        "yt_dlp": extractor_metadata,
    }
    if knowledge is not None:
        payload["knowledge"] = validate_knowledge(knowledge)
        if knowledge_origin:
            payload["knowledge_origin"] = knowledge_origin
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_metadata(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 metadata.json：{path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != "cv2a.metadata.v1":
        raise ValueError("metadata.json schema 不匹配 CV2A contract")
    if not isinstance(payload.get("source_url"), str) or not isinstance(payload.get("yt_dlp"), dict):
        raise ValueError("metadata.json 缺少 source_url 或 yt_dlp 对象")
    if "knowledge" in payload:
        try:
            validate_knowledge(payload["knowledge"])
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata.json 的 knowledge 字段无效") from exc
        if "knowledge_origin" in payload and not isinstance(payload["knowledge_origin"], str):
            raise ValueError("metadata.json 的 knowledge_origin 字段无效")
    return payload


def download_audio(url: str, output_dir: Path, *, ytdlp: str = "yt-dlp") -> Path:
    """Download only yt-dlp's best audio-only format.

    There is intentionally no video fallback in this command.  ffmpeg later
    converts the downloaded audio container to the ASR WAV contract.
    """

    template = str(output_dir / "downloaded-audio.%(ext)s")
    command = [
        ytdlp,
        "--no-playlist",
        "--format",
        "ba",
        "--output",
        template,
        "--force-overwrites",
        "--no-part",
        url,
    ]
    completed = run_command(command)
    _write_logs(output_dir, "audio-download", completed)
    _raise_if_failed(completed, "Audio")
    candidates = sorted(
        path
        for path in output_dir.glob("downloaded-audio.*")
        if path.is_file() and not path.name.endswith((".part", ".ytdl"))
    )
    if not candidates:
        raise AcquisitionError("Audio", "yt-dlp 成功但没有找到下载的 audio-only 文件")
    return candidates[-1]


def metadata_display_value(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get("yt_dlp", {}).get(key)
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None
