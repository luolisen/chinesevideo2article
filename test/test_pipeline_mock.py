from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pipeline
from source_metadata import strip_source_frontmatter


class FakeWhisper:
    calls: list[dict[str, object]] = []

    @classmethod
    def transcribe(cls, audio, **kwargs):
        cls.calls.append({"audio": audio, **kwargs})
        return {
            "language": "zh",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "text": "第一段中文。", "words": []},
                {"id": 1, "start": 1.0, "end": 2.0, "text": "第二段中文。", "words": []},
            ],
        }


class FakeArticleGenerator:
    def __init__(self, model_id, *, context_tokens=None):
        self.model_id = model_id
        self.context_tokens = context_tokens

    def write_article(self, transcript_path, output_path, **kwargs):
        payload = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        output_path.write_text("第一段中文。\n\n第二段中文，提到澳大利亚打工度假签证。\n", encoding="utf-8")
        kwargs["manifest_path"].write_text(
            json.dumps(
                {
                    "schema": "cv2a.article_chunks.v1",
                    "chunk_count": 1,
                    "chunks": [{"segment_ids": [s["id"] for s in payload["segments"]]}],
                }
            ),
            encoding="utf-8",
        )
        return output_path.read_text(encoding="utf-8")


class PipelineMockTests(unittest.TestCase):
    def test_mocked_url_pipeline_creates_independent_contract_and_uses_zh(self) -> None:
        FakeWhisper.calls.clear()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            obsidian = Path(directory) / "obsidian"
            stages: list[str] = []

            def fake_fetch(url, output_dir, *, ytdlp):
                (output_dir / "metadata.stdout.log").write_text("metadata", encoding="utf-8")
                (output_dir / "metadata.stderr.log").write_text("", encoding="utf-8")
                return {"id": "BVmock", "title": "模拟视频", "duration": 2.0}

            def fake_download(url, output_dir, *, ytdlp):
                path = output_dir / "downloaded-audio.webm"
                path.write_bytes(b"audio")
                return path

            def fake_normalize(ffmpeg, source_audio, target_audio, output_dir):
                target_audio.write_bytes(b"wav")

            with patch.dict("sys.modules", {"mlx_whisper": FakeWhisper}), patch.object(
                pipeline, "fetch_metadata", side_effect=fake_fetch
            ), patch.object(pipeline, "download_audio", side_effect=fake_download), patch.object(
                pipeline, "normalize_audio", side_effect=fake_normalize
            ), patch.object(pipeline, "probe_duration", return_value=2.0), patch.object(
                pipeline, "ArticleGenerator", FakeArticleGenerator
            ):
                result = pipeline.process_url(
                    "https://www.bilibili.com/video/BVmock",
                    output_root=root,
                    article_model="fake-article-model",
                    obsidian_dir=obsidian,
                    knowledge="include",
                    knowledge_origin="interactive",
                    binaries={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"},
                    progress=lambda stage, detail: stages.append(stage),
                )

            self.assertEqual(result.run_dir.name, "模拟视频-BVmock")
            self.assertTrue((result.run_dir / "metadata.json").is_file())
            metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["knowledge"], "include")
            self.assertEqual(metadata["knowledge_origin"], "interactive")
            self.assertNotIn("knowledge", metadata["yt_dlp"])
            self.assertTrue((result.run_dir / "transcript.json").is_file())
            self.assertTrue((result.run_dir / "article.md").is_file())
            article = (result.run_dir / "article.md").read_text(encoding="utf-8")
            self.assertTrue(article.startswith("---\n"))
            self.assertIn("knowledge: include", article)
            self.assertEqual(
                strip_source_frontmatter(article),
                "第一段中文。\n\n第二段中文，提到澳大利亚打工度假签证。\n",
            )
            payload = json.loads((result.run_dir / "transcript.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["language"], "zh")
            self.assertEqual([segment["id"] for segment in payload["segments"]], [0, 1])
            manifest = json.loads((result.run_dir / "article_chunks.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["chunks"][0]["segment_ids"], [0, 1])
            self.assertTrue(FakeWhisper.calls[0]["word_timestamps"])
            self.assertEqual(FakeWhisper.calls[0]["language"], "zh")
            self.assertEqual(
                stages,
                ["Source", "Source", "Audio", "Whisper ASR", "Transcript", "Article", "Obsidian", "Done"],
            )
            mirror = obsidian.resolve() / "模拟视频.md"
            self.assertTrue(mirror.is_file())
            self.assertEqual(mirror.read_text(encoding="utf-8"), article)
            bundle = (result.run_dir / "analysis_bundle.md").read_text()
            self.assertIn(f"Obsidian mirror: `{mirror}`", bundle)
            self.assertIn("Knowledge: `include` (origin: `interactive`)", bundle)

            mirror_names_before_warning = sorted(path.name for path in obsidian.glob("*.md"))
            with patch.dict("sys.modules", {"mlx_whisper": FakeWhisper}), patch.object(
                pipeline, "fetch_metadata", side_effect=fake_fetch
            ), patch.object(pipeline, "download_audio", side_effect=fake_download), patch.object(
                pipeline, "normalize_audio", side_effect=fake_normalize
            ), patch.object(pipeline, "probe_duration", return_value=2.0), patch.object(
                pipeline, "ArticleGenerator", FakeArticleGenerator
            ), patch.object(pipeline, "mirror_article", side_effect=OSError("mirror unavailable")):
                warning = pipeline.process_url(
                    "https://www.bilibili.com/video/BVwarning",
                    output_root=root,
                    article_model="fake-article-model",
                    obsidian_dir=obsidian,
                    binaries={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"},
                )
            self.assertIsNone(warning.obsidian_path)
            self.assertEqual(warning.obsidian_error, "mirror unavailable")
            self.assertTrue((warning.run_dir / "article.md").is_file())
            self.assertEqual(
                strip_source_frontmatter((warning.run_dir / "article.md").read_text(encoding="utf-8")),
                strip_source_frontmatter(article),
            )
            bundle = (warning.run_dir / "analysis_bundle.md").read_text(encoding="utf-8")
            self.assertIn("Obsidian mirror warning: `mirror unavailable`", bundle)
            self.assertEqual(sorted(path.name for path in obsidian.glob("*.md")), mirror_names_before_warning)

            mirror_names_before_asr = sorted(path.name for path in obsidian.glob("*.md"))
            with patch.dict("sys.modules", {"mlx_whisper": FakeWhisper}), patch.object(
                pipeline, "fetch_metadata", side_effect=fake_fetch
            ), patch.object(pipeline, "download_audio", side_effect=fake_download), patch.object(
                pipeline, "normalize_audio", side_effect=fake_normalize
            ), patch.object(pipeline, "probe_duration", return_value=2.0):
                asr_only = pipeline.process_url(
                    "https://www.bilibili.com/video/BVasronly",
                    output_root=root,
                    asr_only=True,
                    article_model="fake-article-model",
                    obsidian_dir=obsidian,
                    binaries={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"},
                )
            self.assertIsNone(asr_only.article_path)
            self.assertIsNone(asr_only.obsidian_path)
            asr_metadata = json.loads((asr_only.run_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(asr_metadata["knowledge"], "exclude")
            self.assertFalse((asr_only.run_dir / "article.md").exists())
            self.assertFalse((asr_only.run_dir / "article_chunks.json").exists())
            self.assertEqual(sorted(path.name for path in obsidian.glob("*.md")), mirror_names_before_asr)

            with patch.object(pipeline, "fetch_metadata", side_effect=AssertionError("must use cache")), patch.object(
                pipeline, "download_audio", side_effect=AssertionError("must use cache")
            ), patch.object(pipeline, "ArticleGenerator", FakeArticleGenerator):
                reused = pipeline.process_url(
                    "https://www.bilibili.com/video/BVmock",
                    output_root=root,
                    force=True,
                    article_model="fake-article-model",
                    obsidian_dir=obsidian,
                    knowledge="include",
                    knowledge_origin="explicit",
                    binaries={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"},
                )
            self.assertTrue(reused.reused_transcript)
            self.assertTrue((obsidian / "模拟视频 (2).md").is_file())


if __name__ == "__main__":
    unittest.main()
