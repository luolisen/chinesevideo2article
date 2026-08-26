from __future__ import annotations

import unittest

from knowledge import (
    KNOWLEDGE_PROMPT,
    KnowledgeSelectionCancelled,
    argparse_knowledge,
    knowledge_symbol,
    resolve_knowledge,
)


class KnowledgeTests(unittest.TestCase):
    def test_explicit_selection_does_not_prompt(self) -> None:
        def fail_input() -> str:
            raise AssertionError("explicit knowledge must not prompt")

        self.assertEqual(
            resolve_knowledge("include", interactive=True, input_fn=fail_input),
            ("include", "explicit"),
        )
        self.assertEqual(argparse_knowledge("exclude"), "exclude")
        self.assertEqual(knowledge_symbol("include"), "K")
        self.assertEqual(knowledge_symbol("exclude"), "S")

    def test_interactive_y_n_c_choices(self) -> None:
        output: list[str] = []
        self.assertEqual(
            resolve_knowledge(
                None,
                interactive=True,
                input_fn=iter(["Y"]).__next__,
                output_fn=output.append,
            ),
            ("include", "interactive"),
        )
        self.assertIn(KNOWLEDGE_PROMPT, output)
        self.assertIn("是否加入知识库？", KNOWLEDGE_PROMPT)
        self.assertNotIn("MOC", KNOWLEDGE_PROMPT)
        self.assertEqual(
            resolve_knowledge(None, interactive=True, input_fn=iter(["N"]).__next__)[0],
            "exclude",
        )
        with self.assertRaises(KnowledgeSelectionCancelled):
            resolve_knowledge(None, interactive=True, input_fn=iter(["C"]).__next__)

    def test_noninteractive_missing_selection_is_safe_exclude(self) -> None:
        self.assertEqual(
            resolve_knowledge(None, interactive=False),
            ("exclude", "non-interactive-default"),
        )

    def test_invalid_selection_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_knowledge("maybe", interactive=False)


if __name__ == "__main__":
    unittest.main()
