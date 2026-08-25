#!/usr/bin/env python3
"""Deterministic CV2A Source metadata and YAML frontmatter helpers."""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from knowledge import KnowledgeValue, validate_knowledge


@dataclass(frozen=True)
class SourceMetadata:
    """The allow-listed metadata written to a CV2A Source note."""

    title: str
    source: str
    source_id: str | None
    author: str | None
    published: str | None
    created: str
    platform: str | None
    knowledge: KnowledgeValue = "exclude"
    topics: tuple[str, ...] = ()
    tags: tuple[str, ...] = ("source", "source/cv2a")


def _text(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    value = str(value).strip()
    return value or None


def _first_text(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = _text(metadata.get(key))
        if value is not None:
            return value
    return None


def _web_url(value: Any) -> str | None:
    text = _text(value)
    if text is None:
        return None
    parsed = urlsplit(text)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return text
    return None


def _first_web_url(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = _web_url(metadata.get(key))
        if value is not None:
            return value
    return None


def _date_from_upload_date(value: Any) -> str | None:
    text = _text(value)
    if text is None:
        return None
    for pattern in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, pattern).date().isoformat()
        except ValueError:
            continue
    return None


def _date_from_timestamp(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    if not timestamp:
        return None
    try:
        return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _published_date(metadata: dict[str, Any]) -> str | None:
    return _date_from_upload_date(metadata.get("upload_date")) or _date_from_timestamp(
        metadata.get("timestamp")
    )


def _bilibili_platform(metadata: dict[str, Any]) -> str | None:
    """Map only an explicit yt-dlp BiliBili extractor to the platform field."""

    for key in ("extractor_key", "extractor"):
        value = _text(metadata.get(key))
        if value is None:
            continue
        normalized = re.sub(r"[-_\s]", "", value).lower()
        if normalized == "bilibili":
            return "bilibili"
    return None


def extract_source_metadata(
    raw_ytdlp_metadata: dict[str, Any],
    source_url: str,
    *,
    knowledge: str = "exclude",
    created: dt.date | None = None,
) -> SourceMetadata:
    """Extract the stable, allow-listed Source fields from yt-dlp metadata.

    The source URL is used only after yt-dlp's ``webpage_url`` and
    ``original_url`` fields are absent. No raw metadata is retained in the
    returned object.
    """

    if not isinstance(raw_ytdlp_metadata, dict):
        raise ValueError("yt-dlp metadata 必须是对象")
    input_url = _web_url(source_url)
    title = _first_text(raw_ytdlp_metadata, "title", "fulltitle", "id")
    source = _first_web_url(raw_ytdlp_metadata, "webpage_url", "original_url") or input_url
    if title is None:
        raise ValueError("yt-dlp metadata 缺少 title、fulltitle 和 id，无法生成 Source 标题")
    if source is None:
        raise ValueError("缺少可验证的 Source URL")
    selected_knowledge = validate_knowledge(knowledge)

    created_date = created or dt.date.today()
    if isinstance(created_date, dt.datetime):
        created_date = created_date.date()
    elif not isinstance(created_date, dt.date):
        raise ValueError("created 必须是 datetime.date")
    return SourceMetadata(
        title=title,
        source=source,
        source_id=_first_text(raw_ytdlp_metadata, "id"),
        author=_first_text(raw_ytdlp_metadata, "uploader", "channel", "creator"),
        published=_published_date(raw_ytdlp_metadata),
        created=created_date.isoformat(),
        platform=_bilibili_platform(raw_ytdlp_metadata),
        knowledge=selected_knowledge,
    )


def _yaml_quote(value: str) -> str:
    """Render a safe YAML double-quoted scalar without a YAML dependency."""

    return json.dumps(value, ensure_ascii=False)


def render_source_frontmatter(metadata: SourceMetadata) -> str:
    """Render stable frontmatter in a fixed field order."""

    selected_knowledge = validate_knowledge(metadata.knowledge)
    lines = [
        "---",
        f"title: {_yaml_quote(metadata.title)}",
        "type: source",
        "collection: CV2A",
        "source_type: video",
    ]
    if metadata.platform is not None:
        lines.append(f"platform: {metadata.platform}")
    lines.extend(
        [
            f"source: {_yaml_quote(metadata.source)}",
        ]
    )
    if metadata.source_id is not None:
        lines.append(f"source_id: {_yaml_quote(metadata.source_id)}")
    if metadata.author is not None:
        lines.extend(["author:", f"  - {_yaml_quote(metadata.author)}"])
    if metadata.published is not None:
        lines.append(f"published: {metadata.published}")
    lines.extend(
        [
            f"created: {metadata.created}",
            "language: zh",
            f"knowledge: {selected_knowledge}",
            "status: raw",
            "topics: []",
            "tags:",
        ]
    )
    lines.extend(f"  - {_yaml_quote(tag)}" for tag in metadata.tags)
    lines.append("---")
    return "\n".join(lines)


def prepend_frontmatter(article_body: str, metadata: SourceMetadata) -> str:
    """Prefix an already assembled article body without changing that body."""

    return render_source_frontmatter(metadata) + "\n\n" + article_body


def strip_source_frontmatter(document: str) -> str:
    """Remove the frontmatter emitted by :func:`prepend_frontmatter`."""

    marker = "\n---\n\n"
    if not document.startswith("---\n"):
        raise ValueError("文档没有以 CV2A frontmatter 开始")
    closing = document.find(marker, len("---\n"))
    if closing < 0:
        raise ValueError("CV2A frontmatter 缺少结束分隔线")
    return document[closing + len(marker) :]
