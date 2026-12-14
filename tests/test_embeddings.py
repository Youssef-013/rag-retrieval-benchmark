"""No downloads or real models: test resume, prefixes, precision and metrics."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.embeddings import (
    ROOT, PHRASES, cached_snapshot, encode_saved, get_embedding_dimension,
    load_saved_result, load_settings, measure_truncation, prepare_texts,
    validate_vectors,
)


class Mask:
    def __init__(self, counts):
        self.counts = counts

    def sum(self, dim):
        assert dim == 1
        return np.asarray(self.counts)


class FakeModel:
    """A synthetic test double, not an embedding model or experimental result."""
    max_seq_length = 6

    def __init__(self):
        self.calls = 0
        self.received = []

    def get_embedding_dimension(self):
        return 3

    def preprocess(self, texts, prompt="", processing_kwargs=None):
        counts = [len(text.split()) + 2 for text in texts]
        if not processing_kwargs:
            counts = [min(count, self.max_seq_length) for count in counts]
        return {"attention_mask": Mask(counts)}

    def encode(self, inputs, **kwargs):
        self.calls += 1
        self.received = inputs
        assert kwargs == {
            "batch_size": 16, "precision": "float32", "device": "cpu",
            "normalize_embeddings": True, "convert_to_numpy": True,
            "prompt": "", "show_progress_bar": False,
        }
        return np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), (len(inputs), 1))


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.profile = {"model_id": "fixture", "passage_prefix": "passage: ", "query_prefix": "query: "}
        self.runtime = {
            "dimension": 3, "max_tokens": 6, "model": {"revision": "synthetic"},
            "settings": {"batch_size": 16, "device": "cpu", "threads": 4,
                         "precision": "float32", "normalize_embeddings": True},
        }
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "result"
        self.texts = ["un deux", "un deux trois quatre cinq six"]
        self.ids = ["chunk-1", "chunk-2"]
        self.identity = {"corpus_sha256": "fixture", "configuration": {"id": "C1"}}

    def encode(self, identity=None, texts=None, ids=None, runtime=None):
        return encode_saved(self.path, texts or self.texts, ids or self.ids,
                            identity or self.identity, self.model,
                            runtime or self.runtime, self.profile)

    def test_e5_prefixes_and_other_model_profiles(self):
        settings = load_settings(ROOT / "configs/embeddings.json")
        self.assertEqual(prepare_texts(["Bonjour"], settings["models"]["e5"]), ["passage: Bonjour"])
        self.assertEqual(prepare_texts(["Bonjour"], settings["models"]["e5"], "query"), ["query: Bonjour"])
        for key in ("minilm", "bge_m3"):
            self.assertEqual(prepare_texts(["Bonjour"], settings["models"][key]), ["Bonjour"])
        with self.assertRaises(ValueError):
            prepare_texts([""], self.profile)
        with self.assertRaises(ValueError):
            prepare_texts(["texte"], self.profile, "invalid")

    def test_dynamic_dimension(self):
        self.assertEqual(get_embedding_dimension(self.model), 3)
        self.model.get_embedding_dimension = lambda: None
        with self.assertRaises(ValueError):
            get_embedding_dimension(self.model)

    def test_real_token_lengths_including_prefix_and_special_tokens(self):
        texts = prepare_texts(self.texts, self.profile)
        result = measure_truncation(self.model, texts, batch_size=1)
        self.assertEqual(result["truncated_chunks"], 1)
        self.assertEqual(result["truncation_rate"], 0.5)
        self.assertEqual(result["max_input_tokens"], 9)
        self.assertEqual(result["tokens_removed"], 3)
        self.assertEqual(result["mean_input_tokens"], 7)
        self.assertEqual(measure_truncation(self.model, ["un deux trois quatre"])["truncation_rate"], 0)

    def test_save_and_resume_without_second_encoding(self):
        original = self.texts.copy()
        metadata, vectors, reused = self.encode()
        self.assertFalse(reused)
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(metadata["statistics"]["vectors_bytes"], 24)
        self.assertEqual(metadata["statistics"]["npy_file_bytes"], (self.path / "embeddings.npy").stat().st_size)
        self.assertEqual(self.texts, original)
        self.assertEqual(self.model.received, prepare_texts(original, self.profile))
        again, saved, reused = self.encode()
        self.assertTrue(reused)
        self.assertEqual(self.model.calls, 1)
        self.assertEqual(metadata, again)
        np.testing.assert_array_equal(vectors, saved)

    def test_resume_rejects_changed_corpus_model_configuration_or_order(self):
        self.encode()
        changes = [
            {"identity": {**self.identity, "corpus_sha256": "changed"}},
            {"identity": {**self.identity, "configuration": {"id": "C2"}}},
            {"runtime": {**self.runtime, "model": {"revision": "changed"}}},
            {"ids": self.ids[::-1]}, {"texts": self.texts[::-1]},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.encode(**change)
        self.assertEqual(self.model.calls, 1)

    def test_corrupted_and_partial_artifacts_are_not_reused(self):
        metadata, _, _ = self.encode()
        (self.path / "embeddings.npy").write_bytes(b"corrupted")
        with self.assertRaises(ValueError):
            load_saved_result(self.path, metadata["signature"], self.ids)
        (self.path / "metadata.json").unlink()
        with self.assertRaises(OSError):
            self.encode()
        self.assertEqual(self.model.calls, 1)

    def test_bad_vectors_and_duplicate_ids(self):
        cases = [np.ones((2, 3), dtype=np.float64), np.ones((3, 3), dtype=np.float32),
                 np.zeros((2, 3), dtype=np.float32), np.full((2, 3), np.nan, dtype=np.float32)]
        for vectors in cases:
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                validate_vectors(vectors, 2, 3)
        with self.assertRaises(ValueError):
            self.encode(ids=["duplicate", "duplicate"])

    def test_exact_semantic_phrases(self):
        self.assertEqual(list(PHRASES), ["A", "B", "C"])
        self.assertEqual(PHRASES["A"], "Le machine learning permet aux machines d’apprendre à partir des données.")
        self.assertEqual(PHRASES["B"], "L’apprentissage automatique utilise des données pour apprendre des modèles.")
        self.assertEqual(PHRASES["C"], "La température du four doit être réglée à 180 degrés.")

    def test_missing_model_fails_locally(self):
        with self.assertRaises(FileNotFoundError):
            cached_snapshot(self.temporary.name, "nonexistent/model")


if __name__ == "__main__":
    unittest.main()
