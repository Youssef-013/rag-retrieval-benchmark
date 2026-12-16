"""Protocol validation tests with synthetic annotations and mocked index reads."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.experiments import (
    CATEGORIES, CONTROLLED, PRIMARY, RELEVANCE_RULE, ROOT, sha256,
    validate_indexes, validate_matrix, validate_protocol, validate_questions, verified_inputs,
)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.source = {"id": 1, "title": "Synthetic fixture", "url": "https://example.invalid/fixture",
                       "revision": {"id": 1}, "license": {"name": "fixture"},
                       "attribution": {"text": "Synthetic test data"}}
        sentences = [f"Preuve synthétique numéro {i}." for i in range(40)]
        text = "\n\n".join(sentences)
        self.corpus = {"documents": [{"metadata": self.source, "text": text}]}
        self.annotations = {
            "schema_version": 1, "language": "fr", "corpus_sha256": "fixture",
            "manual_review": {"status": "pending", "reviewer": None, "reviewed_at": None}, "questions": [],
        }
        for i in range(20):
            category = CATEGORIES[i // 5]
            refs = []
            for j in ([i, i+20] if i >= 15 else [i]):
                start = text.index(sentences[j])
                refs.append({"reference_id": f"R{i}-{j}", "document_id": 1,
                             "source": deepcopy(self.source), "text": sentences[j],
                             "start_char": start, "end_char": start+len(sentences[j])})
            self.annotations["questions"].append({
                "id": f"Q{i+1:02d}", "category": category, "question": f"Question synthétique {i} ?",
                "reference_answer": f"Réponse de test {i}.", "references": refs,
            })
        self.chunking = json.loads((ROOT / "configs/chunking.json").read_text(encoding="utf-8"))
        self.embedding = {"models": {model: {} for model in ("minilm", "e5", "bge_m3")}}
        self.retrieval = {"top_k": 5, "index_type": "IndexFlatIP", "metric": "inner_product",
                          "indexes_dir": "data/processed/indexes"}
        self.protocol = {
            "schema_version": 1, "categories": list(CATEGORIES), "controlled_variables": deepcopy(CONTROLLED),
            "primary_chunking_configurations": list(PRIMARY), "future_relevance_rule": deepcopy(RELEVANCE_RULE),
            "experiments": [],
        }
        other = [c["id"] for c in self.chunking["configurations"] if c["id"] not in PRIMARY]
        for group, chunks in (("primary", PRIMARY), ("complementary", other)):
            for chunk in chunks:
                for model in self.embedding["models"]:
                    self.protocol["experiments"].append({
                        "id": f"E{len(self.protocol['experiments'])+1:02d}", "group": group,
                        "model": model, "chunking_configuration": chunk,
                        "index_directory": f"data/processed/indexes/{model}/{chunk}",
                    })

    def test_valid_annotations_and_pending_manual_review(self):
        report = validate_questions(self.annotations, self.corpus)
        self.assertEqual(report["questions"], 20)
        self.assertEqual(report["reference_passages"], sum(
            len(q["references"]) for q in self.annotations["questions"]))
        self.assertEqual(report["categories"], {category: 5 for category in CATEGORIES})
        self.assertEqual(report["manual_review_status"], "pending")

    def test_subdivided_reference_count_is_derived_from_annotations(self):
        question = self.annotations["questions"][0]
        reference = question["references"][0]
        middle = reference["start_char"] + reference["text"].index(" numéro")
        second = deepcopy(reference)
        second.update(reference_id="SPLIT-EXTRA", start_char=middle)
        reference["end_char"] = middle
        text = self.corpus["documents"][0]["text"]
        for ref in (reference, second):
            ref["text"] = text[ref["start_char"]:ref["end_char"]]
        question["references"].append(second)
        expected = sum(len(q["references"]) for q in self.annotations["questions"])
        self.assertEqual(validate_questions(self.annotations, self.corpus)["reference_passages"], expected)

    def test_saved_ground_truth_spans_and_approved_gate_without_indexes(self):
        if not (ROOT / "data/processed/corpus.json").exists():
            self.skipTest("Local corpus required for saved-annotation validation")
        annotations = json.loads((ROOT / "data/annotations/questions.json").read_text(encoding="utf-8"))
        expected = sum(len(q["references"]) for q in annotations["questions"])
        with patch("src.experiments.validate_indexes", side_effect=AssertionError("Index access forbidden")):
            report = validate_protocol(ROOT / "configs/experiments.json", check_indexes=False, require_reviewed=True)
        self.assertEqual(report["reference_passages"], expected)
        self.assertEqual(report["manual_review_status"], "approved")
        self.assertFalse(report["manual_validation_required_before_exercise_6"])
        self.assertEqual(annotations["manual_review"]["reviewer"], "Alaoui Youssef")
        self.assertEqual(report["indexes_verified"], 0)
        self.assertEqual({q["id"] for q in annotations["questions"]}, {f"Q{i:02d}" for i in range(1, 21)})

    def test_question_count_category_and_duplicate_text(self):
        cases = []
        changed = deepcopy(self.annotations)
        changed["questions"].pop()
        cases.append(changed)
        changed = deepcopy(self.annotations)
        changed["questions"][0]["category"] = "fonctionnement"
        cases.append(changed)
        changed = deepcopy(self.annotations)
        changed["questions"][1]["question"] = "  QUESTION   SYNTHÉTIQUE 0 ?  "
        cases.append(changed)
        changed = deepcopy(self.annotations)
        changed["questions"][1]["id"] = "Q01"
        cases.append(changed)
        for annotations in cases:
            with self.subTest(annotations=annotations), self.assertRaises(ValueError):
                validate_questions(annotations, self.corpus)

    def test_wrong_document_excerpt_source_and_offsets(self):
        changes = [("document_id", 999), ("start_char", -1), ("end_char", 99999),
                   ("start_char", True), ("text", "Invented passage"), ("source", {})]
        for key, value in changes:
            annotations = deepcopy(self.annotations)
            annotations["questions"][0]["references"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_questions(annotations, self.corpus)

    def test_reference_ids_duplicates_and_chunk_independence(self):
        changes = []
        changed = deepcopy(self.annotations)
        changed["questions"][1]["references"][0]["reference_id"] = changed["questions"][0]["references"][0]["reference_id"]
        changes.append(changed)
        changed = deepcopy(self.annotations)
        copied = deepcopy(changed["questions"][0]["references"][0])
        copied["reference_id"] = "UNIQUE-BUT-SAME-SPAN"
        changed["questions"][0]["references"].append(copied)
        changes.append(changed)
        changed = deepcopy(self.annotations)
        changed["questions"][0]["references"][0]["chunk_id"] = "not-independent"
        changes.append(changed)
        for annotations in changes:
            with self.subTest(annotations=annotations), self.assertRaises(ValueError):
                validate_questions(annotations, self.corpus)

    def test_combination_requires_multiple_references_and_nonempty_answer(self):
        annotations = deepcopy(self.annotations)
        annotations["questions"][-1]["references"].pop()
        with self.assertRaises(ValueError):
            validate_questions(annotations, self.corpus)
        annotations = deepcopy(self.annotations)
        annotations["questions"][0]["reference_answer"] = " "
        with self.assertRaises(ValueError):
            validate_questions(annotations, self.corpus)

    def test_manual_gate_requires_named_review_and_timezone(self):
        with self.assertRaises(ValueError):
            validate_questions(self.annotations, self.corpus, require_reviewed=True)
        annotations = deepcopy(self.annotations)
        annotations["manual_review"]["status"] = "approved"
        with self.assertRaises(ValueError):
            validate_questions(annotations, self.corpus)
        annotations["manual_review"].update(reviewer="Synthetic reviewer", reviewed_at="2026-12-16T12:00:00")
        with self.assertRaises(ValueError):
            validate_questions(annotations, self.corpus)
        annotations["manual_review"]["reviewed_at"] += "+01:00"
        self.assertEqual(validate_questions(annotations, self.corpus, True)["manual_review_status"], "approved")

    def test_matrix_primary_complementary_and_cartesian_product(self):
        report = validate_matrix(self.protocol, self.chunking, self.embedding, self.retrieval)
        self.assertEqual(report, {"primary_experiments": 12, "complementary_experiments": 27,
                                  "total_experiments": 39})

    def test_invalid_matrix_duplicate_missing_group_and_path(self):
        cases = []
        changed = deepcopy(self.protocol)
        changed["experiments"].pop()
        cases.append(changed)
        for key,value in (("id", "E02"), ("group", "complementary"), ("model", "missing"),
                          ("index_directory", "wrong/path"), ("chunking_configuration", "C1")):
            changed = deepcopy(self.protocol)
            changed["experiments"][0][key] = value
            cases.append(changed)
        changed = deepcopy(self.protocol)
        changed["experiments"][0]["corpus"] = "per-experiment-override"
        cases.append(changed)
        for protocol in cases:
            with self.subTest(protocol=protocol), self.assertRaises(ValueError):
                validate_matrix(protocol, self.chunking, self.embedding, self.retrieval)

    def test_controlled_parameters_and_future_rule_are_frozen(self):
        for field,key,value in (("controlled_variables", "top_k", 10),
                                ("future_relevance_rule", "minimum_reference_coverage", 0.6)):
            protocol = deepcopy(self.protocol)
            protocol[field][key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_matrix(protocol, self.chunking, self.embedding, self.retrieval)

    def test_index_reads_validate_all_paths_and_dimensions_without_search(self):
        source = {"ids": ["fixture-1", "fixture-2"], "runtime": {"dimension": 3}}
        index = SimpleNamespace(ntotal=2, d=3)
        loader = Mock(return_value=source)
        reader = Mock(return_value=(index, {}))
        with patch.dict("sys.modules", {"src.retrieval": SimpleNamespace(
                load_source=loader, load_index=reader)}):
            report = validate_indexes(self.protocol, self.retrieval, ROOT)
        self.assertEqual(loader.call_count, 39)
        self.assertEqual(reader.call_count, 39)
        self.assertEqual(report["indexes_verified"], 39)
        self.assertEqual(report["indexed_vectors"], 78)
        self.assertEqual(reader.call_args_list[0].args[0], ROOT / "data/processed/indexes/minilm/C3")
        # Fake objects deliberately have no search() or encoder methods.

    def test_missing_or_wrong_index_is_rejected(self):
        source = {"ids": ["fixture"], "runtime": {"dimension": 3}}
        with patch.dict("sys.modules", {"src.retrieval": SimpleNamespace(
                load_source=Mock(return_value=source),
                load_index=Mock(side_effect=FileNotFoundError("synthetic missing index")))}):
            with self.assertRaises(FileNotFoundError):
                validate_indexes(self.protocol, self.retrieval, ROOT)
        with patch.dict("sys.modules", {"src.retrieval": SimpleNamespace(
                load_source=Mock(return_value=source),
                load_index=Mock(return_value=(SimpleNamespace(ntotal=2, d=4), {})))}):
            with self.assertRaises(ValueError):
                validate_indexes(self.protocol, self.retrieval, ROOT)

    def test_input_fingerprints_and_validation_do_not_modify_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = {"corpus": self.corpus, "questions": self.annotations, "chunking_config": self.chunking,
                    "embedding_config": self.embedding, "retrieval_config": self.retrieval}
            corpus_bytes = json.dumps(self.corpus).encode("utf-8")
            data["questions"]["corpus_sha256"] = sha256(corpus_bytes)
            protocol = deepcopy(self.protocol)
            protocol["inputs"] = {}
            for name,value in data.items():
                content = json.dumps(value).encode("utf-8")
                (root / (name + ".json")).write_bytes(content)
                protocol["inputs"][name] = {"path": name+".json", "sha256": sha256(content)}
            config = root / "protocol.json"
            config.write_text(json.dumps(protocol), encoding="utf-8")
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            report = validate_protocol(config, root, check_indexes=False)
            self.assertEqual(report["indexes_verified"], 0)
            self.assertFalse(report["retrieval_experiments_run"])
            self.assertTrue(report["manual_validation_required_before_exercise_6"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            (root / "questions.json").write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                verified_inputs(protocol, root)


if __name__ == "__main__":
    unittest.main()
