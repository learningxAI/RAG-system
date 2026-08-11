"""Unit tests for chunking logic. No network/API calls, safe to run anywhere."""
import unittest

from src.ingest import chunk_text


class TestChunkText(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text("", source="empty.txt"), [])

    def test_short_text_returns_single_chunk(self):
        text = "The quick brown fox jumps over the lazy dog."
        chunks = chunk_text(text, source="short.txt", chunk_size=250, overlap=50)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, text)
        self.assertEqual(chunks[0].source, "short.txt")

    def test_long_text_produces_overlapping_chunks(self):
        words = [f"word{i}" for i in range(600)]
        text = " ".join(words)
        chunks = chunk_text(text, source="long.txt", chunk_size=250, overlap=50)

        self.assertGreater(len(chunks), 1)

        # Verify overlap: the tail of chunk N should reappear at the head of chunk N+1
        first_words = chunks[0].text.split()
        second_words = chunks[1].text.split()
        overlap_region = first_words[-50:]
        self.assertEqual(overlap_region, second_words[:50])

    def test_chunk_ids_are_unique_and_ordered(self):
        words = [f"word{i}" for i in range(600)]
        text = " ".join(words)
        chunks = chunk_text(text, source="doc.txt", chunk_size=250, overlap=50)

        ids = [c.id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))


if __name__ == "__main__":
    unittest.main()
