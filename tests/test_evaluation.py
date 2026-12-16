"""Focused scoring, gate and saved-run tests; no model loads or downloads."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.evaluation import (
    ROOT, context, covered_references, experiment_signature, score_results,
    search_experiment, validate_rows, validate_searches,
)


def reference(identifier="R1", document=1, start=0, end=100):
    return {"reference_id": identifier, "document_id": document,
            "start_char": start, "end_char": end}


def chunk(start=0, end=100, document=1, identifier="irrelevant-to-ground-truth"):
    return {"id": identifier, "document_id": document, "start_char": start, "end_char": end}


class MetricTests(unittest.TestCase):
    def test_no_relevant_result_or_empty_results(self):
        for results in ([], [chunk(100, 150)] * 5):
            metrics, _ = score_results(results, [reference()])
            self.assertEqual([metrics[k] for k in ("precision_at_5", "recall_at_5", "reciprocal_rank")], [0, 0, 0])

    def test_first_relevant_at_rank_one_or_five(self):
        for position in (0, 4):
            results = [chunk(200, 250) for _ in range(5)]
            results[position] = chunk()
            metrics, _ = score_results(results, [reference()])
            self.assertEqual(metrics["precision_at_5"], 0.2)
            self.assertEqual(metrics["recall_at_5"], 1)
            self.assertEqual(metrics["reciprocal_rank"], 1 / (position + 1))

    def test_overlapping_chunks_do_not_duplicate_reference_recall(self):
        metrics, matches = score_results([chunk()] * 5, [reference(), reference("R2", start=200, end=300)])
        self.assertEqual(metrics["precision_at_5"], 1)
        self.assertEqual(metrics["recall_at_5"], 0.5)
        self.assertEqual(matches, [["R1"]] * 5)

    def test_one_chunk_can_cover_multiple_references(self):
        metrics, matches = score_results([chunk(0, 300)], [reference(), reference("R2", start=200, end=300)])
        self.assertEqual(metrics["precision_at_5"], 0.2)
        self.assertEqual(metrics["recall_at_5"], 1)
        self.assertEqual(matches, [["R1", "R2"]])

    def test_other_documents_and_chunk_ids_are_not_ground_truth(self):
        metrics, _ = score_results([chunk(document=2, identifier="R1")], [reference()])
        self.assertEqual(metrics["precision_at_5"], 0)
        metrics, _ = score_results([chunk(identifier="different-id")], [reference()])
        self.assertEqual(metrics["recall_at_5"], 1)

    def test_inclusive_threshold_exclusive_end_and_no_chunk_fusion(self):
        r = reference(start=10, end=110)
        self.assertEqual(covered_references(chunk(10, 60), [r]), {"R1"})
        self.assertEqual(covered_references(chunk(10, 59), [r]), set())
        self.assertEqual(covered_references(chunk(110, 160), [r]), set())
        self.assertEqual(covered_references(chunk(0, 51), [reference(end=101)]), {"R1"})
        self.assertEqual(covered_references(chunk(0, 50), [reference(end=101)]), set())
        metrics, _ = score_results([chunk(10, 50), chunk(50, 90)], [r])
        self.assertEqual(metrics["recall_at_5"], 0)

    def test_invalid_k_and_references(self):
        for k in (0, -1, True, 5.0, "5", None):
            with self.subTest(k=k), self.assertRaises(ValueError):
                score_results([], [reference()], k)
        for refs in ([], [reference(), reference()]):
            with self.assertRaises(ValueError):
                score_results([], refs)
        with self.assertRaises(ValueError):
            covered_references(chunk(), [reference(end=0)])

    def test_mrr_is_macro_mean_over_all_questions_including_misses(self):
        values = [score_results(results, [reference()])[0]["reciprocal_rank"] for results in
                  ([chunk()], [chunk(200, 300)] * 4 + [chunk()], [])]
        self.assertAlmostEqual(sum(values) / len(values), 0.4)


class ProtocolAndResumeTests(unittest.TestCase):
    def test_pending_or_modified_ground_truth_blocks_context(self):
        with patch("src.evaluation.validate_protocol", side_effect=ValueError("approval required")) as gate:
            with self.assertRaises(ValueError):
                context()
        self.assertTrue(gate.call_args.kwargs["require_reviewed"])
        with patch("src.evaluation.verified_inputs", side_effect=ValueError("fingerprint mismatch")):
            with self.assertRaises(ValueError):
                context()

    def test_780_searches_unique_questions_and_metric_bounds(self):
        rows = [{"experiment_id": f"E{i:02d}", "question_id": f"Q{j:02d}",
                 "precision_at_5": 0.2, "recall_at_5": 0.5, "reciprocal_rank": 1 / 5}
                for i in range(1, 40) for j in range(1, 21)]
        validate_rows(rows)
        for bad in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                validate_rows(bad)
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            bad = deepcopy(rows)
            bad[0]["recall_at_5"] = value
            with self.assertRaises(ValueError):
                validate_rows(bad)

    def test_real_faiss_synthetic_vectors_trace_and_resume_tampering(self):
        import faiss
        vectors = np.eye(5, dtype=np.float32)
        chunks = [chunk(i * 100, (i + 1) * 100, identifier=f"chunk{i}") for i in range(5)]
        source = {"chunks": chunks, "vectors": vectors}
        index = faiss.IndexFlatIP(5)
        index.add(vectors)
        questions = [{"id": "Q01", "category": "fixture", "references": [reference()]}]
        ctx = {"inputs": {"questions": {"questions": questions}}}
        experiment = {"id": "E01"}
        with patch("src.evaluation.experiment_signature", return_value={"fixture": 1}):
            payload = search_experiment(ctx, experiment, source, index, vectors[:1])
            records = validate_searches(payload, ctx, experiment, source, vectors[:1])
            self.assertEqual(records[0]["metrics"]["precision_at_5"], 0.2)
            self.assertEqual(records[0]["top5"][0]["covered_reference_ids"], ["R1"])
            changed = deepcopy(payload)
            changed["signature"] = {"fixture": 2}
            with self.assertRaises(ValueError):
                validate_searches(changed, ctx, experiment, source, vectors[:1])
            changed = deepcopy(payload)
            changed["searches"][0]["metrics"]["recall_at_5"] = 0.0
            with self.assertRaises(ValueError):
                validate_searches(changed, ctx, experiment, source, vectors[:1])

    def test_saved_run_when_available(self):
        path = ROOT / "results/metrics/evaluation_results.csv"
        if not path.exists():
            self.skipTest("Real experiments not yet executed")
        import csv
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            for key in ("precision_at_5", "recall_at_5", "reciprocal_rank"):
                row[key] = float(row[key])
        validate_rows(rows)
        trace = json.loads((ROOT / "results/evaluation_top5.json").read_text(encoding="utf-8"))
        self.assertEqual(len(trace["searches"]), 780)
        self.assertEqual(sum(len(r["top5"]) for r in trace["searches"]), 3900)


if __name__ == "__main__":
    unittest.main()
