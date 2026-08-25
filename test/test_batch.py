from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from batch import format_summary, make_tasks, parse_batch_file, run_batch


class BatchTests(unittest.TestCase):
    def test_batch_file_ignores_blank_and_hash_comments_without_deduping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "urls.txt"
            path.write_text("\n# comment\nURL1\nURL1\n  URL2  \n", encoding="utf-8")
            self.assertEqual(parse_batch_file(path), ["URL1", "URL1", "URL2"])

    def test_one_failed_task_does_not_stop_following_tasks(self) -> None:
        tasks = make_tasks(["URL1", "URL2", "URL3"])
        seen: list[str] = []

        def executor(task, progress):
            seen.append(task.url)
            progress("Audio", "testing")
            if task.url == "URL2":
                error = RuntimeError("simulated yt-dlp stderr")
                error.stage = "Audio"
                raise error
            return {"url": task.url}

        summary = run_batch(tasks, executor)
        self.assertEqual(seen, ["URL1", "URL2", "URL3"])
        self.assertEqual([task.status for task in tasks], ["success", "failed", "success"])
        self.assertEqual(summary.total, 3)
        self.assertEqual(summary.success, 2)
        self.assertEqual(summary.failed, 1)
        text = format_summary(summary)
        self.assertIn("URL2", text)
        self.assertIn("stage: Audio", text)

    def test_knowledge_selection_is_attached_to_each_task(self) -> None:
        tasks = make_tasks(
            ["URL1", "URL2"],
            knowledge="include",
            knowledge_origin="explicit",
        )
        self.assertEqual([task.knowledge for task in tasks], ["include", "include"])
        self.assertEqual([task.knowledge_origin for task in tasks], ["explicit", "explicit"])

        seen: list[str] = []

        def executor(task, _progress):
            seen.append(task.knowledge)
            return task.knowledge

        run_batch(tasks, executor)
        self.assertEqual(seen, ["include", "include"])


if __name__ == "__main__":
    unittest.main()
