#!/usr/bin/env python3
"""Timestamped transcript normalization and persistence for CV2A."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


TRANSCRIPT_SCHEMA = "cv2a.transcript.v1"


def as_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} 必须是数字")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须是数字") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} 必须是有限数字")
    return number


def normalize_word(word: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "word": str(word.get("word", "")),
        "start": as_float(word.get("start", 0.0), "word.start"),
        "end": as_float(word.get("end", 0.0), "word.end"),
    }
    if word.get("probability") is not None:
        item["probability"] = as_float(word["probability"], "word.probability")
    return item


def normalize_segments(result: dict[str, Any]) -> list[dict[str, Any]]:
    raw_segments = result.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("Whisper 返回结果必须包含 segments 数组")
    segments: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {index + 1} 个 transcript segment 不是对象")
        segment: dict[str, Any] = {
            "id": int(raw.get("id", index)),
            "start": as_float(raw.get("start", 0.0), "segment.start"),
            "end": as_float(raw.get("end", 0.0), "segment.end"),
            "text": str(raw.get("text", "")).strip(),
        }
        words = raw.get("words")
        if isinstance(words, list):
            segment["words"] = [normalize_word(word) for word in words if isinstance(word, dict)]
        segments.append(segment)
    return segments


def validate_segments(segments: Any) -> list[dict[str, Any]]:
    if not isinstance(segments, list) or not segments:
        raise ValueError("transcript JSON 必须包含非空 segments 数组")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(segments):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {index + 1} 个 transcript segment 不是对象")
        if "id" not in raw or "start" not in raw or "end" not in raw or "text" not in raw:
            raise ValueError(f"第 {index + 1} 个 transcript segment 缺少字段")
        normalized.append(
            {
                **raw,
                "id": int(raw["id"]),
                "start": as_float(raw["start"], "segment.start"),
                "end": as_float(raw["end"], "segment.end"),
                "text": str(raw["text"]).strip(),
            }
        )
    return normalized


def write_transcript_text(path: Path, segments: list[dict[str, Any]]) -> None:
    lines = [
        f"[{segment['start']:08.2f} -> {segment['end']:08.2f}] {segment['text']}"
        for segment in segments
        if segment["text"]
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_transcript(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 transcript JSON：{path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("transcript JSON 顶层必须是对象")
    if payload.get("schema") != TRANSCRIPT_SCHEMA:
        raise ValueError("transcript JSON schema 不匹配 CV2A contract")
    payload["segments"] = validate_segments(payload.get("segments"))
    return payload
