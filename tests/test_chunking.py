"""Targeted chunking tests; synthetic fixtures are not benchmark results."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.chunking import (
    ROOT, chunk_document, chunking_statistics, load_configurations,
    run_benchmark, validate_chunks, validate_configuration,
)


def configuration(method="characters", size=5, overlap=0, identifier="TEST"):
    key = "max_chars" if method == "paragraphs" else "size"
    return {"id": identifier, "method": method, key: size, "overlap": overlap}


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {
            "id": 123, "title": "École", "url": "https://example.invalid/fixture",
            "revision": {"id": 456}, "license": {"name": "synthetic fixture"},
            "attribution": {"text": "Test authors"}, "sections": [{"title": "Titre"}],
        }

    def chunks(self, text, config):
        chunks = chunk_document(text, self.metadata["id"], config, self.metadata)
        validate_chunks(text, chunks, self.metadata["id"], config, self.metadata)
        return chunks

    def test_invalid_parameters(self):
        cases = [
            None, {}, configuration(size=0), configuration(size=-1),
            configuration(size=True), configuration(size=1.5),
            configuration(overlap=-1), configuration(overlap=5),
            configuration(overlap=6), configuration(overlap=False),
            configuration(overlap=0.5), configuration(method="unknown"),
            configuration(identifier="../bad"), configuration("paragraphs", overlap=1),
        ]
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_configuration(config)

    def test_empty_texts(self):
        for method in ("characters", "words", "sentences", "paragraphs"):
            for text in ("", " \t\n "):
                with self.subTest(method=method, text=text):
                    self.assertEqual(self.chunks(text, configuration(method)), [])

    def test_exact_positions_metadata_and_full_coverage(self):
        text = "  École. Deux mots !\n\n== Titre ==\nTroisième phrase ?\n\nFin sans ponctuation.  "
        for method in ("characters", "words", "sentences", "paragraphs"):
            for overlap in ((0,) if method == "paragraphs" else (0, 1)):
                with self.subTest(method=method, overlap=overlap):
                    config = configuration(method, size=17 if method == "paragraphs" else 3,
                                           overlap=overlap)
                    chunks = self.chunks(text, config)
                    covered = set()
                    for chunk in chunks:
                        start, end = chunk["start_char"], chunk["end_char"]
                        self.assertEqual(chunk["text"], text[start:end])
                        self.assertEqual(chunk["source_metadata"], self.metadata)
                        self.assertEqual(chunk["configuration"], config)
                        self.assertEqual(chunk["char_count"], end - start)
                        self.assertEqual(chunk["word_count"], len(text[start:end].split()))
                        covered.update(range(start, end))
                    self.assertEqual(covered, set(range(len(text))))
                    self.assertEqual(len({chunk["id"] for chunk in chunks}), len(chunks))
                    if overlap == 0:
                        self.assertEqual("".join(chunk["text"] for chunk in chunks), text)

    def test_character_overlap_and_limits(self):
        chunks = self.chunks("abcdefghijk", configuration(size=5, overlap=2))
        self.assertEqual([(c["start_char"], c["end_char"]) for c in chunks],
                         [(0, 5), (3, 8), (6, 11)])
        self.assertTrue(all(chunk["char_count"] <= 5 for chunk in chunks))

    def test_word_overlap_and_limits(self):
        chunks = self.chunks("un deux trois quatre cinq", configuration("words", 3, 1))
        self.assertEqual([chunk["text"].split() for chunk in chunks],
                         [["un", "deux", "trois"], ["trois", "quatre", "cinq"]])
        self.assertTrue(all(chunk["word_count"] <= 3 for chunk in chunks))

    def test_sentence_overlap_and_final_unpunctuated_sentence(self):
        chunks = self.chunks("Un. Deux ! Trois ? Quatre. Cinq", configuration("sentences", 3, 1))
        self.assertEqual([chunk["text"] for chunk in chunks],
                         ["Un. Deux ! Trois ? ", "Trois ? Quatre. Cinq"])

    def test_no_redundant_tail_and_exact_size(self):
        cases = [
            ("characters", "abcde", 5),
            ("words", "un deux trois quatre cinq", 5),
            ("sentences", "Un. Deux. Trois. Quatre. Cinq.", 5),
        ]
        for method, text, size in cases:
            with self.subTest(method=method):
                chunks = self.chunks(text, configuration(method, size, size - 1))
                self.assertEqual(len(chunks), 1)
                self.assertEqual(chunks[0]["text"], text)
                self.assertEqual(len(self.chunks(text, configuration(method, size + 1))), 1)

    def test_paragraph_grouping(self):
        text = "Petit.\n\nCourt.\n\nAutre paragraphe."
        chunks = self.chunks(text, configuration("paragraphs", 20))
        self.assertEqual(chunks[0]["text"], "Petit.\n\nCourt.\n\n")
        self.assertEqual("".join(chunk["text"] for chunk in chunks), text)
        self.assertTrue(all(chunk["char_count"] <= 20 for chunk in chunks))

    def test_long_paragraph_prefers_sentence_then_word_then_hard_limit(self):
        config = configuration("paragraphs", 20)
        text = "A court. B court. " + "mot " * 20
        self.assertEqual(self.chunks(text, config)[0]["text"], "A court. B court. ")
        word_chunks = self.chunks("alpha beta gamma delta epsilon", config)
        self.assertEqual(word_chunks[0]["text"], "alpha beta gamma ")
        hard_chunks = self.chunks("é" * 43, config)
        self.assertEqual([chunk["char_count"] for chunk in hard_chunks], [20, 20, 3])

    def test_metadata_copies_and_distinct_document_and_configuration_ids(self):
        config = configuration()
        chunks = self.chunks("abcdefgh", config)
        chunks[0]["source_metadata"]["revision"]["id"] = 999
        chunks[0]["configuration"]["size"] = 999
        self.assertEqual(self.metadata["revision"]["id"], 456)
        self.assertEqual(chunks[1]["source_metadata"]["revision"]["id"], 456)
        self.assertEqual(config["size"], 5)
        ids = [chunk_document("abc", doc_id, configuration(identifier=identifier), {})[0]["id"]
               for doc_id in (1, "1", "a:b") for identifier in ("A", "B")]
        self.assertEqual(len(set(ids)), 6)

    def test_validator_detects_tampering(self):
        config = configuration()
        text = "abcdefgh"
        original = self.chunks(text, config)
        for field, value in (("text", "wrong"), ("start_char", 1),
                             ("source_metadata", {}), ("word_count", 123)):
            with self.subTest(field=field):
                chunks = deepcopy(original)
                chunks[0][field] = value
                with self.assertRaises(ValueError):
                    validate_chunks(text, chunks, 123, config, self.metadata)

    def test_statistics_include_tail(self):
        config = configuration(size=5)
        stats = chunking_statistics(self.chunks("abcde f", config), config)
        self.assertEqual(stats["chunk_count"], 2)
        self.assertEqual(stats["mean_characters"], 3.5)
        self.assertEqual((stats["min_characters"], stats["max_characters"]), (2, 5))
        self.assertEqual((stats["mean_words"], stats["min_words"], stats["max_words"]), (1, 1, 1))


class PipelineTests(unittest.TestCase):
    def test_thirteen_configurations_and_output_roundtrip(self):
        configurations = load_configurations(ROOT / "configs/chunking.json")
        self.assertEqual([c["id"] for c in configurations],
                         [f"{prefix}{number}" for prefix in "CWS" for number in range(1, 5)] + ["P1"])
        expected = [(200, 0), (500, 0), (500, 100), (1000, 200),
                    (50, 0), (100, 0), (100, 20), (200, 40),
                    (3, 0), (5, 0), (5, 1), (8, 2), (1000, 0)]
        self.assertEqual([(c.get("size", c.get("max_chars")), c["overlap"]) for c in configurations], expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = [{"metadata": {"id": index, "revision": {"id": index + 100},
                                       "license": {"name": "fixture"}},
                          "text": "Petit texte.\n\nAutre phrase ! " * 60,
                          "detected_sections": [{"title": "Synthetic fixture"}]}
                         for index in range(15)]
            corpus_path = root / "corpus.json"
            original = json.dumps({"documents": documents}, ensure_ascii=False).encode("utf-8")
            corpus_path.write_bytes(original)
            rows = run_benchmark(corpus_path, ROOT / "configs/chunking.json",
                                 root / "chunks", root / "statistics.csv")
            self.assertEqual(corpus_path.read_bytes(), original)
            self.assertEqual(len(rows), 13)
            all_ids = set()
            for config in configurations:
                payload = json.loads((root / "chunks" / (config["id"] + ".json")).read_text(encoding="utf-8"))
                self.assertEqual(payload["document_count"], 15)
                self.assertEqual(payload["chunk_count"], len(payload["chunks"]))
                for chunk in payload["chunks"]:
                    document = documents[chunk["document_id"]]
                    self.assertEqual(chunk["source_metadata"], document["metadata"])
                    self.assertEqual(chunk["document_sections"], document["detected_sections"])
                    self.assertNotIn(chunk["id"], all_ids)
                    all_ids.add(chunk["id"])
            with (root / "statistics.csv").open(encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 13)
            self.assertEqual([int(row["chunk_count"]) for row in csv_rows],
                             [row["chunk_count"] for row in rows])


if __name__ == "__main__":
    unittest.main()
