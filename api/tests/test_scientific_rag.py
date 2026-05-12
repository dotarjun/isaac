from types import SimpleNamespace
import unittest

from app.scientific_rag import (
    build_scientific_chunks,
    citation_key,
    clean_scientific_text,
    detect_section,
    format_scientific_context,
    normalize_citation,
    split_scientific_text,
)


class ScientificRagTests(unittest.TestCase):
    def test_detects_common_scientific_sections(self):
        self.assertEqual(detect_section("2. Methods"), "Methods")
        self.assertEqual(detect_section("materials and methods"), "Methods")
        self.assertEqual(detect_section("RESULTS:"), "Results")
        self.assertIsNone(detect_section("This is a normal paragraph."))

    def test_splits_by_section_and_preserves_overlap(self):
        text = """
Abstract

This paper introduces a retrieval method.

Methods

The method has a long paragraph about embeddings, ranking, and citations.

Results

The method improves citation precision.
"""

        chunks = split_scientific_text(text, max_chars=95, overlap=25)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0][1], "Abstract")
        self.assertTrue(any(section == "Methods" for _, section in chunks))
        self.assertEqual(chunks[-1][1], "Results")

    def test_builds_chunks_with_stable_citation_metadata(self):
        doc = SimpleNamespace(
            page_content="Abstract\n\nImportant finding.\n\nConclusion\n\nFinal claim.",
            metadata={"page_number": 3, "upload_id": "upload-1"},
        )
        citation = {
            "title": "Scientific RAG for Research",
            "authors": [{"name": "Ada Lovelace"}, "Grace Hopper"],
            "year": "2026",
            "doi": "10.1234/example",
        }

        chunks = build_scientific_chunks([doc], citation, max_chars=80)

        self.assertEqual(chunks[0].metadata["citation_key"], "Lovelace2026")
        self.assertEqual(chunks[0].metadata["provenance"]["page_number"], 3)
        self.assertEqual(chunks[0].metadata["rag_source_type"], "upload")
        self.assertIn("scientific_section", chunks[0].metadata)

    def test_cleaning_preserves_standalone_section_boundaries(self):
        text = "Abstract\nImportant finding wraps\nacross lines.\nMethods\nSteps are described."

        cleaned = clean_scientific_text(text)
        chunks = split_scientific_text(cleaned, max_chars=200)

        self.assertIn("Abstract\n\nImportant finding wraps across lines.", cleaned)
        self.assertEqual(chunks[0][1], "Abstract")
        self.assertEqual(chunks[1][1], "Methods")

    def test_formats_context_with_citation_labels(self):
        doc = SimpleNamespace(
            page_content="Methods\n\nWe evaluate retrieval precision.",
            metadata={"page_number": 12},
        )
        chunks = build_scientific_chunks(
            [doc],
            {"title": "Retrieval Evaluation", "authors": ["Jane Doe"], "year": 2025},
            max_chars=200,
        )

        context = format_scientific_context(chunks)

        self.assertIn("[1] Doe2025, p. 12: Retrieval Evaluation", context)
        self.assertIn("retrieval precision", context)

    def test_normalizes_missing_citation_without_crashing(self):
        citation = normalize_citation(None)

        self.assertEqual(citation["authors"], [])
        self.assertEqual(citation_key(citation, fallback="upload"), "uploadn.d.")


if __name__ == "__main__":
    unittest.main()
