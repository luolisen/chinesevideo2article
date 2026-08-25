from __future__ import annotations

import datetime as dt
import unittest

from source_metadata import (
    SourceMetadata,
    extract_source_metadata,
    prepend_frontmatter,
    render_source_frontmatter,
    strip_source_frontmatter,
)

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - the runtime dependency is optional
    yaml = None


class SourceMetadataTests(unittest.TestCase):
    def test_real_bilibili_field_mapping_and_priority(self) -> None:
        metadata = extract_source_metadata(
            {
                "title": "真实标题",
                "fulltitle": "备用完整标题",
                "id": "BV123",
                "webpage_url": "https://www.bilibili.com/video/BV123/",
                "original_url": "https://original.example/video",
                "uploader": "真实 UP 主",
                "channel": "备用频道",
                "creator": "备用作者",
                "upload_date": "20260825",
                "timestamp": 1787616000,
                "extractor_key": "BiliBili",
            },
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        self.assertEqual(metadata.title, "真实标题")
        self.assertEqual(metadata.source, "https://www.bilibili.com/video/BV123/")
        self.assertEqual(metadata.source_id, "BV123")
        self.assertEqual(metadata.author, "真实 UP 主")
        self.assertEqual(metadata.published, "2026-08-25")
        self.assertEqual(metadata.created, "2026-08-25")
        self.assertEqual(metadata.platform, "bilibili")

    def test_missing_optional_fields_fall_back_or_are_omitted(self) -> None:
        metadata = extract_source_metadata(
            {
                "fulltitle": "只有完整标题",
                "id": "BV456",
                "original_url": "https://original.example/video",
                "channel": "频道作者",
                "timestamp": int(dt.datetime(2025, 1, 2, tzinfo=dt.timezone.utc).timestamp()),
                "extractor": "Generic",
            },
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        self.assertEqual(metadata.title, "只有完整标题")
        self.assertEqual(metadata.source, "https://original.example/video")
        self.assertEqual(metadata.author, "频道作者")
        self.assertEqual(metadata.published, "2025-01-02")
        self.assertIsNone(metadata.platform)

        no_optional = extract_source_metadata(
            {"title": "标题", "id": "BV789"},
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        self.assertEqual(no_optional.source, "https://input.example/video")
        self.assertIsNone(no_optional.author)
        self.assertIsNone(no_optional.published)
        self.assertIsNone(no_optional.platform)

    def test_title_source_and_author_priority(self) -> None:
        metadata = extract_source_metadata(
            {
                "title": "标题优先",
                "fulltitle": "完整标题",
                "id": "BV000",
                "original_url": "https://original.example/video",
                "uploader": "UP 主优先",
                "channel": "频道",
                "creator": "作者",
            },
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        self.assertEqual(metadata.title, "标题优先")
        self.assertEqual(metadata.source, "https://original.example/video")
        self.assertEqual(metadata.author, "UP 主优先")

        id_title = extract_source_metadata(
            {"id": "BV001"}, "https://input.example/video", created=dt.date(2026, 8, 25)
        )
        self.assertEqual(id_title.title, "BV001")

    def test_frontmatter_is_stable_valid_yaml_and_body_is_unchanged(self) -> None:
        metadata = extract_source_metadata(
            {
                "title": '标题：含引号 "以及\n换行',
                "id": "BV-safe",
                "webpage_url": "https://www.bilibili.com/video/BV-safe?a=1&b=2",
                "uploader": "作者：甲\n乙",
                "upload_date": "20260825",
                "extractor": "BiliBili",
            },
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        frontmatter = render_source_frontmatter(metadata)
        document = prepend_frontmatter("第一段。\n\n第二段。\n", metadata)
        self.assertEqual(strip_source_frontmatter(document), "第一段。\n\n第二段。\n")
        self.assertTrue(document.startswith("---\n"))
        self.assertEqual(document.count("\n---\n"), 1)
        self.assertNotIn("cookie", frontmatter)
        self.assertNotIn("http_headers", frontmatter)
        self.assertNotIn("/Users/alan", frontmatter)
        self.assertIn("topics: []", frontmatter)
        self.assertIn("knowledge: exclude", frontmatter)
        self.assertIn("status: raw", frontmatter)
        self.assertNotIn("status: processed", frontmatter)
        self.assertIn('title: "标题：含引号 \\"以及\\n换行"', frontmatter)
        if yaml is not None:
            parsed = next(iter(yaml.safe_load_all(frontmatter + "\n")))
            self.assertEqual(parsed["title"], '标题：含引号 "以及\n换行')
            self.assertEqual(parsed["type"], "source")
            self.assertEqual(parsed["topics"], [])
            self.assertEqual(parsed["knowledge"], "exclude")
            self.assertEqual(parsed["tags"], ["source", "source/cv2a"])

        included = extract_source_metadata(
            {
                "title": "同一正文",
                "id": "BV-include",
                "webpage_url": "https://www.bilibili.com/video/BV-include",
                "extractor": "BiliBili",
            },
            "https://input.example/video",
            knowledge="include",
            created=dt.date(2026, 8, 25),
        )
        included_document = prepend_frontmatter("同一正文\n", included)
        self.assertIn("knowledge: include", included_document)
        self.assertEqual(strip_source_frontmatter(included_document), "同一正文\n")

    def test_sensitive_raw_metadata_is_not_allowlisted(self) -> None:
        metadata = extract_source_metadata(
            {
                "title": "安全测试",
                "id": "BV-safe",
                "webpage_url": "https://www.bilibili.com/video/BV-safe",
                "extractor_key": "BiliBili",
                "cookiefile": "/Users/alan/private/cookies.txt",
                "http_headers": {"Authorization": "secret-token"},
                "token": "secret-token",
                "audio_file": "/Users/alan/ChineseVideo2Article/runs/audio.webm",
            },
            "https://input.example/video",
            created=dt.date(2026, 8, 25),
        )
        rendered = render_source_frontmatter(metadata)
        for secret in ("private/cookies.txt", "Authorization", "secret-token", "audio.webm"):
            self.assertNotIn(secret, rendered)

    def test_local_path_is_not_written_as_source_url(self) -> None:
        with self.assertRaises(ValueError):
            extract_source_metadata(
                {"title": "本地路径测试", "id": "BV-local"},
                "/Users/alan/private/video.mp4",
                created=dt.date(2026, 8, 25),
            )

    def test_renderer_rejects_processed_status_like_knowledge_value(self) -> None:
        metadata = SourceMetadata(
            title="标题",
            source="https://www.bilibili.com/video/BV-test",
            source_id="BV-test",
            author=None,
            published=None,
            created="2026-08-25",
            platform="bilibili",
            knowledge="processed",  # type: ignore[arg-type]
        )
        with self.assertRaises(ValueError):
            render_source_frontmatter(metadata)


if __name__ == "__main__":
    unittest.main()
