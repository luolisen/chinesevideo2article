from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import acquisition


class AcquisitionTests(unittest.TestCase):
    def test_commands_use_metadata_and_audio_only_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)

            def fake_run(command, **kwargs):
                if "--dump-single-json" in command:
                    return acquisition.subprocess.CompletedProcess(
                        command,
                        0,
                        json.dumps({"id": "BVtest", "title": "中文测试", "duration": 12.0}),
                        "",
                    )
                target = output / "downloaded-audio.webm"
                target.write_bytes(b"audio")
                return acquisition.subprocess.CompletedProcess(command, 0, "download ok", "")

            with patch.object(acquisition.subprocess, "run", side_effect=fake_run) as mocked:
                metadata = acquisition.fetch_metadata("https://www.bilibili.com/video/BVtest", output)
                audio = acquisition.download_audio("https://www.bilibili.com/video/BVtest", output)

            self.assertEqual(metadata["id"], "BVtest")
            self.assertEqual(audio.name, "downloaded-audio.webm")
            commands = [call.args[0] for call in mocked.call_args_list]
            self.assertIn("--no-playlist", commands[0])
            self.assertIn("--dump-single-json", commands[0])
            self.assertIn("--format", commands[1])
            self.assertEqual(commands[1][commands[1].index("--format") + 1], "ba")
            self.assertNotIn("-f", commands[1])
            self.assertNotIn("b/", " ".join(commands[1]))

    def test_stderr_is_written_and_returned_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            failure = acquisition.subprocess.CompletedProcess(
                ["yt-dlp"], 1, "stdout", "real yt-dlp stderr"
            )
            with patch.object(acquisition.subprocess, "run", return_value=failure):
                with self.assertRaises(acquisition.AcquisitionError) as context:
                    acquisition.fetch_metadata("URL", output)
            self.assertIn("real yt-dlp stderr", str(context.exception))
            self.assertEqual((output / "metadata.stderr.log").read_text(), "real yt-dlp stderr")

    def test_knowledge_is_project_wrapper_metadata_not_ytdlp_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            raw = {"id": "BVtest", "title": "中文测试"}
            acquisition.write_metadata(
                path,
                "https://www.bilibili.com/video/BVtest",
                raw,
                knowledge="include",
                knowledge_origin="interactive",
            )
            payload = acquisition.load_metadata(path)
            self.assertEqual(payload["knowledge"], "include")
            self.assertEqual(payload["knowledge_origin"], "interactive")
            self.assertEqual(payload["yt_dlp"], raw)
            self.assertNotIn("knowledge", payload["yt_dlp"])


if __name__ == "__main__":
    unittest.main()
