"""Saved-CSV validation and real figure generation; no retrieval dependencies."""

import csv
from hashlib import sha256
import importlib.util
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from src.analysis import FILES, FIGURES, ROOT, analyse, generate_figures, load_data, pearson


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.metrics = Path(self.temporary.name) / "metrics"
        self.metrics.mkdir()
        for name in FILES:
            shutil.copy2(ROOT / "results/metrics" / name, self.metrics / name)

    def change(self, name, transform):
        path = self.metrics / name
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        transform(rows)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_39_unique_configurations_and_12_plus_27_groups(self):
        data = load_data(self.metrics)
        rows = data["summary"]
        self.assertEqual(len(rows), 39)
        self.assertEqual(len({(r["model"], r["configuration"]) for r in rows}), 39)
        self.assertEqual(sum(r["group"] == "primary" for r in rows), 12)
        self.assertEqual(sum(r["group"] == "complementary" for r in rows), 27)
        self.assertEqual(len(data["detailed"]), 780)

    def test_missing_or_duplicate_experiments_are_rejected(self):
        self.change("evaluation_summary.csv", lambda rows: rows.append(dict(rows[0])))
        with self.assertRaises(ValueError):
            load_data(self.metrics)

    def test_metrics_outside_unit_interval_or_nonfinite_are_rejected(self):
        for value in ("-0.1", "1.01", "nan", "inf"):
            with self.subTest(value=value):
                self.change("evaluation_summary.csv", lambda rows: rows[0].update(mrr=value))
                with self.assertRaises(ValueError):
                    load_data(self.metrics)

    def test_model_configuration_and_group_correspondence(self):
        for key, value in (("model", "unknown"), ("configuration", "W3"), ("group", "complementary")):
            with self.subTest(key=key):
                source = ROOT / "results/metrics/evaluation_summary.csv"
                shutil.copy2(source, self.metrics / source.name)
                self.change(source.name, lambda rows: rows[0].update({key: value}))
                with self.assertRaises(ValueError):
                    load_data(self.metrics)

    def test_aggregation_inconsistency_is_rejected(self):
        self.change("evaluation_summary.csv", lambda rows: rows[0].update(mrr="0.5"))
        with self.assertRaisesRegex(ValueError, "aggregation"):
            load_data(self.metrics)

    def test_question_counts_and_reference_denominators(self):
        self.change("evaluation_results.csv", lambda rows: rows[0].update(question_id="Q02"))
        with self.assertRaises(ValueError):
            load_data(self.metrics)

    def test_chunk_embedding_counts_and_truncation_are_checked(self):
        self.change("embedding_statistics.csv", lambda rows: rows[0].update(truncation_rate="1"))
        with self.assertRaisesRegex(ValueError, "Truncation"):
            load_data(self.metrics)
        shutil.copy2(ROOT / "results/metrics/embedding_statistics.csv", self.metrics / "embedding_statistics.csv")
        self.change("embedding_statistics.csv", lambda rows: rows[0].update(chunk_count="1"))
        with self.assertRaises(ValueError):
            load_data(self.metrics)

    def test_query_encoding_is_separate_from_search_timing(self):
        self.change("retrieval_timings.csv", lambda rows: rows[0].update(search_mean_seconds="0.1"))
        with self.assertRaisesRegex(ValueError, "stages mixed"):
            load_data(self.metrics)

    def test_fixed_factor_tables_rankings_and_recommendation(self):
        analysis = analyse(load_data(self.metrics))
        self.assertEqual([r["configuration"] for r in analysis["chunking_e5"]], ["C3", "W3", "S3", "P1"])
        self.assertTrue(all(r["model"] == "e5" for r in analysis["chunking_e5"]))
        self.assertEqual({r["model"] for r in analysis["embedding_s3"]}, {"minilm", "e5", "bge_m3"})
        self.assertTrue(all(r["configuration"] == "S3" for r in analysis["embedding_s3"]))
        for rows in analysis["rankings"].values():
            self.assertEqual(len({r["experiment_id"] for r in rows}), 39)
            self.assertEqual([round(r["value"], 12) for r in rows], sorted((round(r["value"], 12) for r in rows), reverse=True))
        self.assertEqual(analysis["recommendation"]["experiment_id"], "E08")
        for row in analysis["overlap"]:
            self.assertEqual(row["parameters_before"]["size"], row["parameters_after"]["size"])
            self.assertGreater(row["chunks_after"], row["chunks_before"])
        for row in analysis["size_zero_overlap"]:
            self.assertEqual(row["parameters_before"]["overlap"], 0)
            self.assertEqual(row["parameters_after"]["overlap"], 0)

    def test_constant_truncation_has_undefined_correlation(self):
        self.assertIsNone(pearson([0, 0, 0], [0.5, 0.7, 0.9]))
        self.assertAlmostEqual(pearson([0, 1, 2], [1, 2, 3]), 1)
        self.assertAlmostEqual(pearson([0, 1, 2], [3, 2, 1]), -1)
        analysis = analyse(load_data(self.metrics))
        bge = next(r for r in analysis["truncation_correlations"] if r["model"] == "bge_m3")
        self.assertIsNone(bge["pearson_truncation_recall"])

    def test_loading_and_analysis_preserve_sources(self):
        before = {p.name: sha256(p.read_bytes()).hexdigest() for p in self.metrics.iterdir()}
        analysis = analyse(load_data(self.metrics))
        self.assertEqual(analysis["source_sha256"], before)
        self.assertEqual(before, {p.name: sha256(p.read_bytes()).hexdigest() for p in self.metrics.iterdir()})

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib must be installed manually; no automatic installation")
    def test_generate_five_real_pngs_and_preserve_sources(self):
        analysis = analyse(load_data(self.metrics))
        paths = generate_figures(analysis, Path(self.temporary.name) / "figures")
        self.assertEqual({p.name for p in paths}, set(FIGURES))
        for path in paths:
            raw = path.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(raw[12:16], b"IHDR")
            width, height = struct.unpack(">II", raw[16:24])
            self.assertGreaterEqual(width, 1000)
            self.assertGreaterEqual(height, 700)
            self.assertGreater(len(raw), 10_000)
        self.assertEqual(load_data(self.metrics)["source_sha256"], analysis["source_sha256"])


if __name__ == "__main__":
    unittest.main()
