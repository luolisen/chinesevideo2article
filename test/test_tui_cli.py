from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tui import collect_urls, parse_args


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


if __name__ == "__main__":
    unittest.main()
