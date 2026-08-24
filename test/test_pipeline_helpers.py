from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from acquisition import write_metadata
from pipeline import _cached_transcript_matches, build_run_name, safe_filename
from transcript import TRANSCRIPT_SCHEMA


class PipelineHelperTests(unittest.TestCase):
    def test_safe_run_name_uses_real_metadata_values(self) -> None:
        metadata = {"yt_dlp": {"id": "BV123", "title": "中文 / 标题: 测试"}}
        self.assertEqual(build_run_name(metadata, "URL"), "中文 _ 标题_ 测试-BV123")
        self.assertEqual(safe_filename("  ...  ", fallback="video"), "video")

    def test_cache_requires_source_model_language_and_transcript_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            run.mkdir()
            url = "https://www.bilibili.com/video/BV123"
            write_metadata(run / "metadata.json", url, {"id": "BV123", "title": "Test"})
            payload = {
                "schema": TRANSCRIPT_SCHEMA,
                "source_url": url,
                "model": "whisper-model",
                "language": "zh",
                "duration_s": 1.0,
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "中文"}],
            }
            (run / "transcript.json").write_text(json.dumps(payload), encoding="utf-8")
            (run / "transcript.txt").write_text("[0000.00 -> 0001.00] 中文\n", encoding="utf-8")
            (run / "audio-16khz-mono.wav").write_bytes(b"wav")
            self.assertTrue(_cached_transcript_matches(run, url, "whisper-model", "zh"))
            self.assertFalse(_cached_transcript_matches(run, url, "other-model", "zh"))
            self.assertFalse(_cached_transcript_matches(run, url, "whisper-model", "en"))


if __name__ == "__main__":
    unittest.main()
