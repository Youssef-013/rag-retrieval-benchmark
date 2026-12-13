"""Focused tests using synthetic fixtures, never benchmark measurements."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from src.preprocessing import clean_text, extract_sections, prepare_corpus, save_corpus


class CleaningTests(unittest.TestCase):
    def test_unicode_accents_punctuation_and_words_are_preserved(self):
        self.assertEqual(clean_text("  E\u0301cole\u00a0:  les élèves, et l’IA !  "),
                         "École : les élèves, et l’IA !")

    def test_paragraphs_headings_and_controls(self):
        raw = "\ufeffTitre\r\n\r\n\r\n== Section ==\r\n\tUn  texte.\x00\u200b\r\n\r\nSuite."
        self.assertEqual(clean_text(raw), "Titre\n\n== Section ==\nUn texte.\n\nSuite.")

    def test_idempotence(self):
        text = "  Réseau\u00a0 neuronal\n\n\n== Détails ==\n\tLe modèle e\u200b\u0301. "
        self.assertEqual(clean_text(clean_text(text)), clean_text(text))
        self.assertIn("modèle é.", clean_text(text))
        self.assertEqual(clean_text("Un.\u2029Deux."), "Un.\n\nDeux.")

    def test_explicit_sections(self):
        text = "Titre\n\n== Histoire ==\nTexte.\n\n=== Origines ===\nSuite."
        sections = extract_sections(text)
        self.assertEqual([section["title"] for section in sections], ["Histoire", "Origines"])
        self.assertEqual([section["level"] for section in sections], [2, 3])
        self.assertEqual(text[sections[0]["start"]:sections[0]["end"]],
                         "== Histoire ==\nTexte.\n\n")
        self.assertEqual(sections[-1]["end"], len(text))


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.raw = Path(self.temporary.name) / "raw"
        self.raw.mkdir()
        self.record = {
            "id": 123, "file": "example.txt", "title": "École",
            "url": "https://example.invalid/article",
            "revision": {"id": 456}, "license": {"name": "fixture"},
            "attribution": {"text": "Synthetic fixture"},
            "sections": [{"title": "Original metadata"}],
        }
        self.manifest = {"source": "synthetic fixture", "documents": [self.record], "errors": []}
        self.write_manifest()
        (self.raw / "example.txt").write_text("  École\n\n== Cours ==\nLe  cours.\n", encoding="utf-8")

    def write_manifest(self):
        (self.raw / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_metadata_roundtrip_and_raw_immutability(self):
        originals = {path.name: path.read_bytes() for path in self.raw.iterdir()}
        metadata = deepcopy(self.record)
        corpus = prepare_corpus(self.raw, expected_count=1)
        self.assertEqual(corpus["documents"][0]["metadata"], metadata)
        self.assertEqual(corpus["document_count"], 1)
        self.assertEqual(corpus["documents"][0]["statistics"]["after"]["paragraphs"], 2)
        output = Path(self.temporary.name) / "processed" / "corpus.json"
        save_corpus(corpus, output)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), corpus)
        self.assertEqual({path.name: path.read_bytes() for path in self.raw.iterdir()}, originals)

    def test_missing_and_empty_files_are_rejected(self):
        (self.raw / "example.txt").unlink()
        with self.assertRaises(OSError):
            prepare_corpus(self.raw, expected_count=1)
        (self.raw / "example.txt").write_text(" \n", encoding="utf-8")
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw, expected_count=1)

    def test_count_duplicates_and_extra_files_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw)
        self.manifest["documents"].append(deepcopy(self.record))
        self.write_manifest()
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw, expected_count=2)
        self.manifest["documents"].pop()
        self.write_manifest()
        (self.raw / "unexpected.txt").write_text("Unexpected fixture", encoding="utf-8")
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw, expected_count=1)

    def test_outside_path_is_rejected(self):
        self.record["file"] = "../outside.txt"
        self.write_manifest()
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw, expected_count=1)

    def test_control_only_document_is_rejected_after_cleaning(self):
        (self.raw / "example.txt").write_text("\x00\u200b", encoding="utf-8")
        with self.assertRaises(ValueError):
            prepare_corpus(self.raw, expected_count=1)


if __name__ == "__main__":
    unittest.main()
