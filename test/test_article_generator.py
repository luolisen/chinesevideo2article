from __future__ import annotations

import re
import unittest

from article_generator import (
    ArticleGenerator,
    assemble_articles,
    chunk_segments,
    clean_article,
)


def segments(count: int) -> list[dict[str, object]]:
    return [
        {"id": index, "start": float(index), "end": float(index + 1), "text": f"第{index}段包含具体信息。"}
        for index in range(count)
    ]


class FakeRuntime:
    model_id = "fake-article-model"
    runtime = "fake"
    load_elapsed_s = 0.0

    def context_length(self, explicit: int | None = None) -> int:
        return explicit or 400

    def token_count_messages(self, messages: list[dict[str, str]]) -> int:
        return len(messages[0]["content"]) // 4 + len(messages[1]["content"]) // 2

    def generate_messages(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        ids = re.findall(r"segment_id=(\d+)", messages[1]["content"])
        return "\n\n".join(f"这是第 {identifier} 段的具体整理。" for identifier in ids)


class ArticleGeneratorTests(unittest.TestCase):
    def test_chunking_keeps_every_segment_in_order(self) -> None:
        source = segments(20)
        planned = chunk_segments(source, FakeRuntime(), max_output_tokens=50, max_input_tokens=300)
        flattened = [segment for chunk in planned for segment in chunk.segments]
        self.assertEqual(flattened, source)
        self.assertGreater(len(planned), 1)
        self.assertEqual(
            [segment["id"] for chunk in planned for segment in chunk.segments],
            list(range(20)),
        )

    def test_generator_assembles_chunks_in_deterministic_order(self) -> None:
        article, chunks, parts = ArticleGenerator(runtime=FakeRuntime(), model_id="fake-article-model").generate_from_segments(
            segments(12), max_tokens=50, max_input_tokens=300
        )
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len(parts), len(chunks))
        positions = [article.index(f"第 {index} 段") for index in range(12)]
        self.assertEqual(positions, sorted(positions))

    def test_assembly_only_removes_exact_boundary_duplicate(self) -> None:
        article = assemble_articles(["第一段。\n\n第二段。", "第二段。\n\n第三段。"])
        self.assertEqual(article, "第一段。\n\n第二段。\n\n第三段。\n")

    def test_no_global_eight_paragraph_limit(self) -> None:
        parts = [f"第{i}段信息。" for i in range(12)]
        article = assemble_articles(parts)
        self.assertEqual(article.count("\n\n"), 11)

    def test_clean_article_removes_only_wrapper_and_filler(self) -> None:
        self.assertEqual(clean_article("```markdown\n嗯，第一段。\n```"), "第一段。\n")


if __name__ == "__main__":
    unittest.main()
