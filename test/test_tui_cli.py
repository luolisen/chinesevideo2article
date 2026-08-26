from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from batch import BatchTask
from knowledge import KnowledgeSelectionCancelled
import tui
from tui import (
    TuiState,
    _pipeline_command,
    ask_knowledge_curses,
    collect_urls,
    delete_selected,
    parse_args,
    run_cli,
)


class FakeScreen:
    def __init__(self, keys: list[int]) -> None:
        self.keys = iter(keys)
        self.lines: list[str] = []

    def getmaxyx(self) -> tuple[int, int]:
        return 40, 120

    def addnstr(self, _row: int, _column: int, text: str, _width: int, _attribute: int = 0) -> None:
        self.lines.append(text)

    def refresh(self) -> None:
        return None

    def getch(self) -> int:
        return next(self.keys)


class TuiCliTests(unittest.TestCase):
    def test_multiple_positional_urls_are_preserved_in_order(self) -> None:
        args = parse_args(["URL1", "URL2", "URL1"])
        self.assertEqual(collect_urls(args), ["URL1", "URL2", "URL1"])

    def test_batch_file_is_a_clear_input_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "urls.txt"
            path.write_text("# comment\nURL1\nURL2\n", encoding="utf-8")
            args = parse_args(["--batch", str(path)])
            self.assertEqual(collect_urls(args), ["URL1", "URL2"])

    def test_obsidian_dir_is_preserved_as_explicit_cli_configuration(self) -> None:
        args = parse_args(["URL", "--obsidian-dir", "/tmp/cv2a-source"])
        self.assertEqual(args.obsidian_dir, Path("/tmp/cv2a-source"))

    def test_knowledge_cli_values_are_strict_and_forwarded_to_pipeline(self) -> None:
        args = parse_args(["URL", "--knowledge", "include"])
        self.assertEqual(args.knowledge, "include")
        command = _pipeline_command(BatchTask(1, "URL", knowledge="include"), args)
        self.assertEqual(command[command.index("--knowledge") + 1], "include")
        with self.assertRaises(SystemExit):
            parse_args(["URL", "--knowledge", "maybe"])

    def test_tui_choice_is_per_task_and_cancel_does_not_create_task(self) -> None:
        self.assertEqual(ask_knowledge_curses(FakeScreen([]), "include"), ("include", "explicit"))
        screen = FakeScreen([ord("Y")])
        self.assertEqual(ask_knowledge_curses(screen), ("include", "tui-interactive"))
        cancelled_screen = FakeScreen([ord("C")])
        self.assertIsNone(ask_knowledge_curses(cancelled_screen))

        state = TuiState(
            queue=[
                BatchTask(1, "URL1", knowledge="include"),
                BatchTask(2, "URL2", knowledge="exclude"),
            ],
            selected=1,
        )
        delete_selected(state)
        self.assertEqual(len(state.queue), 1)
        self.assertEqual(state.queue[0].knowledge, "include")
        self.assertEqual(state.queue[0].index, 1)

    def test_cli_cancel_happens_before_prerequisites_or_pipeline(self) -> None:
        args = parse_args(["URL"])
        with patch(
            "tui.resolve_knowledge",
            side_effect=KnowledgeSelectionCancelled("用户取消当前任务"),
        ), patch("tui.check_prerequisites") as prerequisites, patch("tui.process_url") as process:
            self.assertEqual(run_cli(args, ["URL"]), 130)
        prerequisites.assert_not_called()
        process.assert_not_called()

    def test_noninteractive_cli_defaults_to_exclude_and_passes_it_downstream(self) -> None:
        args = parse_args(["URL"])
        with patch.object(tui.sys.stdin, "isatty", return_value=False), patch.object(
            tui.sys.stdout, "isatty", return_value=False
        ), patch("tui.check_prerequisites", return_value={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"}), patch(
            "tui.process_url", return_value=SimpleNamespace(run_dir=Path("/tmp/run"))
        ) as process:
            self.assertEqual(run_cli(args, ["URL"]), 0)
        self.assertEqual(process.call_args.kwargs["knowledge"], "exclude")
        self.assertEqual(process.call_args.kwargs["knowledge_origin"], "non-interactive-default")

    def test_single_explicit_output_is_forwarded_as_run_directory_only(self) -> None:
        args = parse_args(["URL", "--output", "/tmp/cv2a-run"])
        with patch("tui.check_prerequisites", return_value={"yt-dlp": "yt-dlp", "ffmpeg": "ffmpeg", "ffprobe": "ffprobe"}), patch(
            "tui.process_url", return_value=SimpleNamespace(run_dir=Path("/tmp/cv2a-run"))
        ) as process:
            self.assertEqual(run_cli(args, ["URL"]), 0)
        self.assertEqual(process.call_args.kwargs["output_dir"], Path("/tmp/cv2a-run"))
        self.assertIsNone(process.call_args.kwargs["output_root"])


if __name__ == "__main__":
    unittest.main()
