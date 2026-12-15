"""FAISS tests with synthetic vectors and a fake query encoder; no downloads."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import faiss
import numpy as np

from src.retrieval import Retriever, load_index, make_index, save_index, verify_index


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.asarray([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        self.chunks = [
            {"id": f"chunk-{i}", "document_id": i, "text": f"Texte {i}",
             "source_metadata": {"title": f"Source {i}", "url": f"https://example.invalid/{i}",
                                 "revision": {"id": 100+i}, "license": {"name": "fixture"}},
             "start_char": i, "end_char": i + len(f"Texte {i}")}
            for i in range(3)
        ]
        self.runtime = {"dimension": 2, "model": {"model_id": "synthetic fixture"}}
        self.settings = {"models": {"e5": {"passage_prefix": "passage: ", "query_prefix": "query: "}}}
        self.index, self.seconds = make_index(self.vectors)
        self.retriever = Retriever(self.index, self.chunks, self.runtime, self.settings, "e5")
        self.source = {"vectors": self.vectors, "ids": [chunk["id"] for chunk in self.chunks],
                       "signature": {"schema": 1, "synthetic_fixture": True}}
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "index"

    def test_index_dimension_count_metric_and_numpy_order(self):
        self.assertEqual(self.index.ntotal, 3)
        self.assertEqual(self.index.d, 2)
        self.assertEqual(self.index.metric_type, faiss.METRIC_INNER_PRODUCT)
        verify_index(self.index, self.vectors)
        results = self.retriever.search_vector(np.asarray([1, 0], dtype=np.float32))
        expected = self.vectors @ np.asarray([1, 0], dtype=np.float32)
        self.assertEqual([row["id"] for row in results], ["chunk-0", "chunk-1", "chunk-2"])
        np.testing.assert_allclose([row["score"] for row in results], expected)
        self.assertEqual([row["rank"] for row in results], [1, 2, 3])

    def test_top_k_caps_to_available_vectors(self):
        query = np.asarray([1, 0], dtype=np.float32)
        self.assertEqual(len(self.retriever.search_vector(query, 1)), 1)
        self.assertEqual(len(self.retriever.search_vector(query, 100)), 3)

    def test_invalid_k_and_queries(self):
        query = np.asarray([1, 0], dtype=np.float32)
        for k in (0, -1, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.retriever.search_vector(query, k)
        for bad in (np.asarray([1, 0], dtype=np.float64), np.ones(3, dtype=np.float32),
                    np.zeros(2, dtype=np.float32), np.asarray([np.nan, 0], dtype=np.float32)):
            with self.subTest(query=bad), self.assertRaises(ValueError):
                self.retriever.search_vector(bad)

    def test_invalid_embedding_matrices(self):
        for bad in (np.empty((0, 2), dtype=np.float32), np.ones(2, dtype=np.float32),
                    self.vectors.astype(np.float64), np.ones((2, 2), dtype=np.float32),
                    np.full((2, 2), np.nan, dtype=np.float32)):
            with self.subTest(matrix=bad), self.assertRaises(ValueError):
                make_index(bad)

    def test_returned_text_source_ids_and_positions(self):
        original = deepcopy(self.chunks)
        result = self.retriever.search_vector(np.asarray([1, 0], dtype=np.float32), 1)[0]
        self.assertEqual(result["text"], self.chunks[0]["text"])
        self.assertEqual(result["source"], self.chunks[0]["source_metadata"])
        self.assertEqual((result["start_char"], result["end_char"]), (0, 7))
        result["source"]["revision"]["id"] = 999
        self.assertEqual(self.chunks, original)

    def test_save_reload_exact_vectors_and_order(self):
        saved = save_index(self.directory, self.index, self.source, self.seconds)
        loaded, metadata = load_index(self.directory, self.source)
        self.assertEqual(metadata, saved)
        self.assertEqual(metadata["statistics"]["index_bytes"], (self.directory / "index.faiss").stat().st_size)
        np.testing.assert_array_equal(loaded.reconstruct_n(0, 3), self.vectors)

    def test_rejects_wrong_source_ids_corruption_and_metadata(self):
        save_index(self.directory, self.index, self.source, self.seconds)
        for changed in ({**self.source, "ids": self.source["ids"][::-1]},
                        {**self.source, "signature": {"changed": True}},
                        {**self.source, "vectors": self.vectors[::-1]}):
            with self.subTest(source=changed), self.assertRaises(ValueError):
                load_index(self.directory, changed)
        metadata_path = self.directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["statistics"]["ntotal"] = 999
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_index(self.directory, self.source)
        save_index(self.directory, self.index, self.source, self.seconds)
        with (self.directory / "index.faiss").open("ab") as handle:
            handle.write(b"corrupted")
        with self.assertRaises(ValueError):
            load_index(self.directory, self.source)

    def test_wrong_index_type_or_count_rejected(self):
        with self.assertRaises(ValueError):
            verify_index(faiss.IndexFlatL2(2), self.vectors)
        with self.assertRaises(ValueError):
            verify_index(faiss.IndexFlatIP(3), self.vectors)
        with self.assertRaises(ValueError):
            Retriever(self.index, self.chunks[:-1], self.runtime, self.settings, "e5")

    def test_same_query_model_and_index_reused_with_e5_query_prefix(self):
        fake = Mock()
        fake.encode.return_value = np.asarray([[1, 0]], dtype=np.float32)
        with patch("src.retrieval.load_local_model", return_value=(fake, self.runtime, 0)) as loader:
            index_identity = id(self.retriever.index)
            self.retriever.search("Première question ?")
            self.retriever.search("Deuxième question ?", 2)
            loader.assert_called_once()
            self.assertEqual(fake.encode.call_count, 2)
            self.assertEqual(fake.encode.call_args_list[0].args[0], ["query: Première question ?"])
            self.assertEqual(fake.encode.call_args_list[1].args[0], ["query: Deuxième question ?"])
            self.assertTrue(fake.encode.call_args.kwargs["normalize_embeddings"])
            self.assertEqual(fake.encode.call_args.kwargs["device"], "cpu")
            self.assertEqual(id(self.retriever.index), index_identity)

    def test_empty_question_does_not_load_model_and_incompatible_model_rejected(self):
        with patch("src.retrieval.load_local_model") as loader:
            with self.assertRaises(ValueError):
                self.retriever.search("   ")
            loader.assert_not_called()
        fake = Mock()
        with patch("src.retrieval.load_local_model", return_value=(fake, {"dimension": 3}, 0)):
            with self.assertRaises(ValueError):
                self.retriever.search("Une question")
            fake.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
