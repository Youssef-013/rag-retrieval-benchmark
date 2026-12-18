"""Validate and interpret saved retrieval CSVs, without any retrieval imports."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("minilm", "e5", "bge_m3")
DIMENSIONS = {"minilm": 384, "e5": 768, "bge_m3": 1024}
METRICS = ("precision_at_5", "recall_at_5", "mrr")
FILES = ("evaluation_summary.csv", "evaluation_results.csv", "chunking_statistics.csv",
         "embedding_statistics.csv", "retrieval_timings.csv")
FIGURES = ("recall_by_chunking.png", "recall_by_embedding.png", "quality_vs_latency.png",
           "primary_metrics.png", "truncation_vs_recall.png")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)


def number(row, key, integer=False, unit_interval=False):
    try:
        value = int(row[key]) if integer else float(row[key])
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid numeric column: {key}") from error
    require(math.isfinite(value) and value >= 0, f"Negative/nonfinite {key}")
    require(not unit_interval or value <= 1, f"{key} outside [0,1]")
    row[key] = value
    return value


def unique(rows, key, expected):
    keys = [key(r) for r in rows]
    require(len(keys) == len(set(keys)) and set(keys) == set(expected), "Missing/duplicate configuration keys")


def read_sources(metrics_dir):
    sources, hashes = {}, {}
    for name in FILES:
        raw = (Path(metrics_dir) / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), "Invalid CSV header")
        rows = list(reader)
        require(rows and all(None not in r and None not in r.values() for r in rows), f"Malformed CSV: {name}")
        sources[name] = rows
    return sources, hashes


def load_data(metrics_dir=ROOT / "results/metrics", protocol_path=ROOT / "configs/experiments.json",
              chunking_path=ROOT / "configs/chunking.json"):
    """Validate joins, 780 per-question records and all saved macro aggregations."""
    try:
        sources, hashes = read_sources(metrics_dir)
        protocol_raw = Path(protocol_path).read_bytes()
        chunking_raw = Path(chunking_path).read_bytes()
        protocol = json.loads(protocol_raw.decode("utf-8"))
        chunks_config = {c["id"]: c for c in json.loads(chunking_raw.decode("utf-8"))["configurations"]}
        require(sha256(chunking_raw).hexdigest() == protocol["inputs"]["chunking_config"]["sha256"],
                "Chunking configuration differs from frozen protocol")
        experiments = {e["id"]: e for e in protocol["experiments"]}
        require(len(protocol["experiments"]) == len(experiments) == 39, "39 unique experiments required")
        require(set(experiments) == {f"E{i:02d}" for i in range(1, 40)}, "Expected E01-E39")
        require(len(chunks_config) == 13, "13 chunking configurations required")
        unique(protocol["experiments"], lambda e: (e["model"], e["chunking_configuration"]),
               ((m, c) for m in MODELS for c in chunks_config))
        for identifier, experiment in experiments.items():
            expected = "primary" if experiment["chunking_configuration"] in ("C3", "W3", "S3", "P1") else "complementary"
            require(experiment["group"] == expected, "Incorrect experimental group")
            require((int(identifier[1:]) <= 12) == (expected == "primary"), "Primary IDs must be E01-E12")

        chunks = sources["chunking_statistics.csv"]
        unique(chunks, lambda r: r["configuration"], chunks_config)
        for row in chunks:
            number(row, "chunk_count", integer=True)
            require(row["chunk_count"] > 0, "Empty chunk set")
            config = chunks_config[row["configuration"]]
            require(row["method"] == config["method"], "Chunking method mismatch")
            for unit in ("characters", "words"):
                for prefix in ("mean_", "min_", "max_"):
                    number(row, prefix + unit, integer=prefix != "mean_")
                require(0 < row["min_" + unit] <= row["mean_" + unit] <= row["max_" + unit], "Invalid chunk sizes")
            if row["method"] == "characters":
                require(row["max_characters"] <= config["size"], "Character size exceeded")
            if row["method"] == "words":
                require(row["max_words"] <= config["size"], "Word size exceeded")
            if row["method"] == "paragraphs":
                require(row["max_characters"] <= config["max_chars"], "Paragraph limit exceeded")
        chunk_lookup = {r["configuration"]: r for r in chunks}

        embeddings = sources["embedding_statistics.csv"]
        pairs = {(e["model"], e["chunking_configuration"]) for e in experiments.values()}
        unique(embeddings, lambda r: (r["model"], r["configuration"]), pairs)
        for row in embeddings:
            for key in ("chunk_count", "dimension", "max_tokens", "vectors_bytes", "npy_file_bytes", "truncated_chunks", "max_input_tokens", "tokens_removed"):
                number(row, key, integer=True)
            for key in ("encoding_seconds", "tokenization_seconds", "mean_input_tokens"):
                number(row, key)
            number(row, "truncation_rate", unit_interval=True)
            require(row["dimension"] == DIMENSIONS[row["model"]], "Embedding dimension mismatch")
            require(row["chunk_count"] == chunk_lookup[row["configuration"]]["chunk_count"], "Chunk/embedding count mismatch")
            count = row["chunk_count"]
            require(row["vectors_bytes"] == count * row["dimension"] * 4, "Float32 vector storage mismatch")
            require(row["npy_file_bytes"] >= row["vectors_bytes"], "Invalid NPY size")
            require(row["truncated_chunks"] <= count and close(row["truncation_rate"], row["truncated_chunks"] / count), "Truncation mismatch")
            require(row["max_tokens"] > 0 and row["mean_input_tokens"] <= row["max_input_tokens"], "Token count mismatch")
        for model in MODELS:
            records = [r for r in embeddings if r["model"] == model]
            require(len({r["model_id"] for r in records}) == len({r["max_tokens"] for r in records}) == 1,
                    "Model identity or context limit varies across configurations")

        summary = sources["evaluation_summary.csv"]
        unique(summary, lambda r: r["experiment_id"], experiments)
        detailed = sources["evaluation_results.csv"]
        unique(detailed, lambda r: (r["experiment_id"], r["question_id"]),
               ((e, f"Q{i:02d}") for e in experiments for i in range(1, 21)))
        for row in summary + detailed:
            experiment = experiments[row["experiment_id"]]
            require(all(row[key] == experiment[key] for key in ("model", "group")) and
                    row["configuration"] == experiment["chunking_configuration"], "Experiment/model/configuration mismatch")
            for key in ("precision_at_5", "recall_at_5"):
                number(row, key, unit_interval=True)
        questions = {}
        for row in detailed:
            number(row, "reciprocal_rank", unit_interval=True)
            number(row, "search_seconds")
            for key in ("relevant_chunks", "covered_references", "total_references"):
                number(row, key, integer=True)
            require(row["category"] in protocol["categories"], "Unexpected category")
            require(0 <= row["relevant_chunks"] <= 5 and 0 <= row["covered_references"] <= row["total_references"] and row["total_references"] > 0, "Invalid evidence counts")
            require(close(row["precision_at_5"], row["relevant_chunks"] / 5) and
                    close(row["recall_at_5"], row["covered_references"] / row["total_references"]), "Per-question metric/count mismatch")
            require(any(close(row["reciprocal_rank"], r) for r in (0, 1, 0.5, 1/3, 0.25, 0.2)), "Invalid reciprocal rank")
            require((row["relevant_chunks"] == 0) == (row["reciprocal_rank"] == 0) == (row["covered_references"] == 0), "Relevance/RR mismatch")
            descriptor = (row["category"], row["total_references"])
            require(questions.setdefault(row["question_id"], descriptor) == descriptor, "Question metadata changed across experiments")
        require(sum(value[1] for value in questions.values()) == 40, "Expected 40 reference passages")
        for row in summary:
            number(row, "mrr", unit_interval=True)
            number(row, "questions", integer=True)
            number(row, "mean_search_seconds")
            number(row, "total_search_seconds")
            records = [r for r in detailed if r["experiment_id"] == row["experiment_id"]]
            require(row["questions"] == len(records) == 20, "20 questions required")
            require(Counter(r["category"] for r in records) == {c: 5 for c in protocol["categories"]}, "Five questions per category required")
            for key, source in (("precision_at_5", "precision_at_5"), ("recall_at_5", "recall_at_5"), ("mrr", "reciprocal_rank"), ("mean_search_seconds", "search_seconds")):
                require(close(row[key], mean(r[source] for r in records)), f"Inconsistent macro aggregation: {key}")
            require(close(row["total_search_seconds"], sum(r["search_seconds"] for r in records)), "Search sum mismatch")

        timings = sources["retrieval_timings.csv"]
        unique(timings, lambda r: (r["kind"], r["model"], r["experiment_id"]),
               [("query_encoding", m, "") for m in MODELS] + [("faiss_search", e["model"], e["id"]) for e in experiments.values()])
        summary_lookup = {r["experiment_id"]: r for r in summary}
        for row in timings:
            number(row, "queries", integer=True)
            number(row, "dimension", integer=True)
            require(row["queries"] == 20 and row["dimension"] == DIMENSIONS[row["model"]], "Timing count/dimension mismatch")
            encoding_fields = ("model_load_seconds", "tokenization_seconds", "encoding_seconds")
            search_fields = ("search_total_seconds", "search_mean_seconds")
            used, blank = (encoding_fields, search_fields) if row["kind"] == "query_encoding" else (search_fields, encoding_fields)
            for key in used:
                number(row, key)
            require(all(row[key] == "" for key in blank), "Query/search timing stages mixed")
            if row["kind"] == "faiss_search":
                aggregate = summary_lookup[row["experiment_id"]]
                require(close(row["search_total_seconds"], aggregate["total_search_seconds"]) and
                        close(row["search_mean_seconds"], aggregate["mean_search_seconds"]), "Timing/summary mismatch")
        return {"summary": summary, "detailed": detailed, "chunks": chunk_lookup,
                "embeddings": {(r["model"], r["configuration"]): r for r in embeddings},
                "query_timings": {r["model"]: r for r in timings if r["kind"] == "query_encoding"},
                "chunking_configurations": chunks_config,
                "source_sha256": hashes, "protocol_sha256": sha256(protocol_raw).hexdigest()}
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing/incompatible CSV schema: {error}") from error


def pearson(xs, ys):
    mx, my = mean(xs), mean(ys)
    xx = sum((x - mx) ** 2 for x in xs)
    yy = sum((y - my) ** 2 for y in ys)
    if xx == 0 or yy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(xx * yy)


def analyse(data):
    joined = []
    for row in data["summary"]:
        embedding = data["embeddings"][(row["model"], row["configuration"])]
        chunk = data["chunks"][row["configuration"]]
        query = data["query_timings"][row["model"]]
        joined.append({**row, "chunk_count": chunk["chunk_count"], "method": chunk["method"],
                       "mean_characters": chunk["mean_characters"], "mean_words": chunk["mean_words"],
                       "dimension": embedding["dimension"], "truncation_rate": embedding["truncation_rate"],
                       "vectors_bytes": embedding["vectors_bytes"], "vectors_mib": embedding["vectors_bytes"] / 2**20,
                       "npy_file_bytes": embedding["npy_file_bytes"],
                       "corpus_encoding_seconds": embedding["encoding_seconds"],
                       "query_encoding_seconds_for_20": query["encoding_seconds"],
                       "mean_search_ms": row["mean_search_seconds"] * 1000})
    lookup = {(r["model"], r["configuration"]): r for r in joined}
    rankings = {}
    for metric in METRICS:
        ordered = sorted(joined, key=lambda r: (-round(r[metric], 12), r["experiment_id"]))
        rankings[metric] = [{"rank": 1 + sum(r[metric] > row[metric] + 1e-12 for r in joined),
                             "experiment_id": row["experiment_id"], "model": row["model"],
                             "configuration": row["configuration"], "value": row[metric]} for row in ordered]
    def contrasts(pairs, label):
        records = []
        for before, after in pairs:
            for model in MODELS:
                a, b = lookup[model, before], lookup[model, after]
                records.append({"contrast": label, "model": model, "before": before, "after": after,
                                **{f"delta_{metric}": b[metric] - a[metric] for metric in METRICS},
                                "chunks_before": a["chunk_count"], "chunks_after": b["chunk_count"],
                                "chunk_increase_percent": 100 * (b["chunk_count"] / a["chunk_count"] - 1),
                                "parameters_before": data["chunking_configurations"][before],
                                "parameters_after": data["chunking_configurations"][after]})
        return records
    correlations = []
    for model in (*MODELS, "pooled"):
        records = joined if model == "pooled" else [r for r in joined if r["model"] == model]
        correlations.append({"model": model, "n": len(records),
                             "pearson_truncation_recall": pearson([r["truncation_rate"] for r in records], [r["recall_at_5"] for r in records])})
    primary = [r for r in joined if r["group"] == "primary"]
    recommendation = max(primary, key=lambda r: (r["recall_at_5"], r["precision_at_5"], r["mrr"]))
    return {"schema_version": 1, "source_sha256": data["source_sha256"],
            "protocol_sha256": data["protocol_sha256"], "joined": joined,
            "chunking_e5": [lookup["e5", c] for c in ("C3", "W3", "S3", "P1")],
            "embedding_s3": [lookup[m, "S3"] for m in MODELS],
            "rankings": rankings, "overlap": contrasts((("C2", "C3"), ("W2", "W3"), ("S2", "S3")), "overlap_at_fixed_size"),
            "size_zero_overlap": contrasts((("C1", "C2"), ("W1", "W2"), ("S1", "S2")), "size_at_zero_overlap"),
            "size_and_overlap": contrasts((("C3", "C4"), ("W3", "W4"), ("S3", "S4")), "joint_size_and_overlap_change"),
            "truncation_correlations": correlations,
            "recommendation": {"experiment_id": recommendation["experiment_id"],
                               "rule": "Within primary experiments: prefer Recall@5, then Precision@5, then MRR; retrospective recommendation, not a preregistered decision rule."}}


def generate_figures(analysis, output_dir=ROOT / "results/figures"):
    """Portable Matplotlib only; import lazily so CSV analysis needs no plot dependency."""
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError("Matplotlib absent. CSV analysis remains available with --tables-only; no package was installed.") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {"minilm": "#0072B2", "e5": "#009E73", "bge_m3": "#D55E00"}
    markers = {"minilm": "o", "e5": "s", "bge_m3": "^"}
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "figure.constrained_layout.use": True}):
        def finish(fig, ax, name):
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Recall@5" if name != "primary_metrics.png" else "Score moyen")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            fig.savefig(output_dir / name, metadata={"Description": "Saved retrieval CSVs; no new searches"})
            plt.close(fig)
        for rows, key, title, filename in (
            (analysis["chunking_e5"], "configuration", "Recall par technique de chunking — E5 fixé", FIGURES[0]),
            (analysis["embedding_s3"], "model", "Recall par modèle d’embedding — S3 fixé", FIGURES[1]),
        ):
            fig, ax = plt.subplots(figsize=(8, 4.8))
            bars = ax.bar([r[key] for r in rows], [r["recall_at_5"] for r in rows],
                          color=[colors[r["model"]] for r in rows], width=0.6)
            ax.bar_label(bars, labels=[f"{r['recall_at_5']:.4f}" for r in rows], padding=5)
            ax.set_title(title)
            ax.set_xlabel("Configuration" if key == "configuration" else "Modèle")
            finish(fig, ax, filename)
        for xkey, xlabel, title, filename in (
            ("mean_search_ms", "Temps moyen de recherche FAISS (ms, hors encodage)", "Qualité et latence — 39 configurations", FIGURES[2]),
            ("truncation_rate", "Proportion de chunks tronqués", "Troncature et couverture — association descriptive", FIGURES[4]),
        ):
            fig, ax = plt.subplots(figsize=(9, 5.4))
            for model in MODELS:
                rows = [r for r in analysis["joined"] if r["model"] == model]
                ax.scatter([r[xkey] for r in rows], [r["recall_at_5"] for r in rows],
                           c=colors[model], marker=markers[model], label=model, s=55, alpha=0.75,
                           edgecolors="white", linewidths=0.5)
            recommended = next(r for r in analysis["joined"] if r["experiment_id"] == analysis["recommendation"]["experiment_id"])
            ax.annotate("E08 : E5/S3", (recommended[xkey], recommended["recall_at_5"]),
                        xytext=(22, 18), textcoords="offset points", fontsize=9,
                        arrowprops={"arrowstyle": "->", "color": "#333333"})
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.set_xlim(left=-0.015 if xkey == "truncation_rate" else 0)
            if xkey == "truncation_rate":
                ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(title="Modèle (13 configurations)", loc="lower right")
            finish(fig, ax, filename)
        rows = [r for r in analysis["joined"] if r["group"] == "primary"]
        fig, ax = plt.subplots(figsize=(13, 5.5))
        positions = list(range(len(rows)))
        for j, (metric, label, color) in enumerate(zip(METRICS, ("Precision@5", "Recall@5", "MRR"), ("#0072B2", "#009E73", "#CC79A7"))):
            ax.bar([x + (j - 1) * 0.25 for x in positions], [r[metric] for r in rows], width=0.24, label=label, color=color)
        ax.set_xticks(positions, [r["experiment_id"] + "\n" + r["model"] + "/" + r["configuration"] for r in rows], rotation=35, ha="right", fontsize=9)
        ax.set_title("Métriques des 12 configurations principales — 20 questions chacune", pad=46)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False)
        finish(fig, ax, FIGURES[3])
    return [output_dir / name for name in FIGURES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Validate CSVs and save tables without importing Matplotlib")
    parser.add_argument("--output", type=Path, default=ROOT / "results/analysis/analysis_summary.json")
    args = parser.parse_args()
    try:
        analysis = analyse(load_data())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("Validated 39 configurations, 780 searches, 12 primary and 27 complementary experiments.")
        print("Retrospective primary recommendation:", analysis["recommendation"]["experiment_id"])
        if not args.tables_only:
            paths = generate_figures(analysis)
            import matplotlib
            manifest = {"source_sha256": analysis["source_sha256"], "matplotlib_version": matplotlib.__version__,
                        "analysis_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                        "png_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}}
            (args.output.parent / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for path in paths:
                print("Figure:", path.name)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Analysis blocked: {error}\n")


if __name__ == "__main__":
    main()
