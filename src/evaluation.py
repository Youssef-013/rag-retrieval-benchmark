"""Offline retrieval evaluation against approved source spans; never encode chunks."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import io
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import faiss
import numpy as np

from src.embeddings import (
    ROOT, atomic_bytes, canonical, digest, encode_saved, load_local_model,
    load_saved_result, read_json, validate_vectors, write_json,
)
from src.experiments import validate_protocol, verified_inputs
from src.retrieval import load_index, load_source, project_path, validate_k


RESULT_FIELDS = (
    "experiment_id", "group", "model", "configuration", "question_id", "category",
    "precision_at_5", "recall_at_5", "reciprocal_rank", "relevant_chunks",
    "covered_references", "total_references", "search_seconds",
)
SUMMARY_FIELDS = (
    "experiment_id", "group", "model", "configuration", "questions",
    "precision_at_5", "recall_at_5", "mrr", "mean_search_seconds", "total_search_seconds",
)
TIMING_FIELDS = (
    "kind", "model", "experiment_id", "queries", "dimension", "model_load_seconds",
    "tokenization_seconds", "encoding_seconds", "search_total_seconds", "search_mean_seconds",
)


def covered_references(chunk, references):
    """Half-open source spans, inclusive 50% threshold; IDs only name references."""
    covered = set()
    for reference in references:
        if chunk["document_id"] != reference["document_id"]:
            continue
        start, end = reference["start_char"], reference["end_char"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Invalid reference span")
        overlap = max(0, min(chunk["end_char"], end) - max(chunk["start_char"], start))
        if 2 * overlap >= end - start:
            covered.add(reference["reference_id"])
    return covered


def score_results(results, references, k=5):
    validate_k(k)
    if not references or len({r["reference_id"] for r in references}) != len(references):
        raise ValueError("Nonempty, unique reference IDs required")
    matches = [covered_references(chunk, references) for chunk in results[:k]]
    union = set().union(*matches) if matches else set()
    relevant = sum(bool(match) for match in matches)
    first = next((rank for rank, match in enumerate(matches, 1) if match), None)
    return {
        "precision_at_5": relevant / k,
        "recall_at_5": len(union) / len(references),
        "reciprocal_rank": 1 / first if first else 0.0,
        "relevant_chunks": relevant, "covered_references": len(union),
        "total_references": len(references),
    }, [sorted(match) for match in matches]


def context(config_path=ROOT / "configs/evaluation.json"):
    config_path = Path(config_path).resolve()
    settings = read_json(config_path)
    if (settings["schema_version"] != 1 or type(settings["top_k"]) is not int
            or settings["top_k"] != 5 or settings["minimum_reference_coverage"] != 0.5
            or settings["threads"] != 4):
        raise ValueError("Frozen evaluation requires K=5, coverage=0.5 and 4 CPU threads")
    protocol_path = project_path(settings["protocol"])
    # Gate precedes all model loading, cached results and experimental searches.
    validate_protocol(protocol_path, check_indexes=False, require_reviewed=True)
    protocol = read_json(protocol_path)
    if [e["id"] for e in protocol["experiments"]] != [f"E{i:02d}" for i in range(1, 40)]:
        raise ValueError("Primary E01-E12 must precede complementary E13-E39")
    inputs = verified_inputs(protocol, ROOT)
    signature = {
        "schema": 1, "protocol_sha256": digest(protocol_path.read_bytes()),
        "evaluation_config_sha256": digest(config_path.read_bytes()),
        "code_sha256": {name: digest((ROOT / "src" / name).read_bytes()) for name in
                        ("evaluation.py", "experiments.py", "retrieval.py", "embeddings.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "faiss": faiss.__version__},
        "platform": platform.platform(),
    }
    return {"settings": settings, "protocol": protocol, "inputs": inputs,
            "signature": signature, "config_path": config_path}


def query_spec(ctx, model_key):
    settings = ctx["inputs"]["retrieval_config"]
    runtime = read_json(project_path(settings["embeddings_dir"]) / model_key / "run_info.json")["runtime"]
    questions = ctx["inputs"]["questions"]["questions"]
    ids = [q["id"] for q in questions]
    texts = [q["question"] for q in questions]
    data = {"kind": "approved_queries", "corpus_sha256": ctx["protocol"]["inputs"]["corpus"]["sha256"],
            "questions_sha256": ctx["protocol"]["inputs"]["questions"]["sha256"]}
    signature = {"schema": 1, "runtime": runtime, "data": data, "role": "query",
                 "texts_sha256": digest(canonical(texts)), "ids_sha256": digest(canonical(ids))}
    directory = project_path(ctx["settings"]["cache_dir"]) / "queries" / model_key
    return directory, signature, texts, ids


def saved_queries(ctx, model_key):
    directory, signature, _, ids = query_spec(ctx, model_key)
    return load_saved_result(directory, signature, ids)


def encode_queries(ctx, model_key):
    directory, signature, texts, ids = query_spec(ctx, model_key)
    if directory.exists():
        saved_queries(ctx, model_key)
        return
    settings = ctx["inputs"]["embedding_config"]
    profile = settings["models"][model_key]
    model, runtime, loading = load_local_model(settings, profile)
    if runtime != signature["runtime"]:
        raise ValueError("Query model/runtime differs from frozen corpus embeddings")
    # One encode() call for all 20 questions, internally batched at 16.
    metadata, _, _ = encode_saved(directory, texts, ids, signature["data"], model,
                                  runtime, profile, role="query")
    write_json(directory / "query_timing.json", {
        "model_load_seconds": loading,
        "metadata_sha256": digest((directory / "metadata.json").read_bytes()),
        "encoding_seconds": metadata["statistics"]["encoding_seconds"],
        "tokenization_seconds": metadata["statistics"]["tokenization_seconds"],
    })
    print(f"Queries saved: {model_key}, {len(ids)} × {runtime['dimension']}", flush=True)


def query_timing(ctx, model_key):
    directory, _, _, _ = query_spec(ctx, model_key)
    timing = read_json(directory / "query_timing.json")
    if timing["metadata_sha256"] != digest((directory / "metadata.json").read_bytes()):
        raise ValueError("Query timing provenance mismatch")
    for name in ("encoding_seconds", "tokenization_seconds", "model_load_seconds"):
        if not math.isfinite(timing[name]) or timing[name] < 0:
            raise ValueError("Invalid query timing")
    return timing


def experiment_signature(ctx, experiment):
    directory, _, _, _ = query_spec(ctx, experiment["model"])
    return {"run": ctx["signature"], "experiment": experiment,
            "index_metadata_sha256": digest((project_path(experiment["index_directory"]) / "metadata.json").read_bytes()),
            "query_metadata_sha256": digest((directory / "metadata.json").read_bytes())}


def checkpoint_path(ctx, experiment):
    return project_path(ctx["settings"]["cache_dir"]) / "searches" / (experiment["id"] + ".json")


def validate_searches(payload, ctx, experiment, source, queries):
    if payload["signature"] != experiment_signature(ctx, experiment):
        raise ValueError("Stale experiment checkpoint; use a separate cache/configuration")
    if payload["searches_sha256"] != digest(canonical(payload["searches"])):
        raise ValueError("Corrupted search checkpoint")
    questions = ctx["inputs"]["questions"]["questions"]
    records = payload["searches"]
    if len(records) != len(questions):
        raise ValueError("Incomplete experiment")
    lookup = {c["id"]: (i, c) for i, c in enumerate(source["chunks"])}
    for qi, (record, question) in enumerate(zip(records, questions)):
        results = record["top5"]
        if (record["question_id"] != question["id"] or record["category"] != question["category"]
                or len(results) != 5 or len({r["id"] for r in results}) != 5
                or not math.isfinite(record["search_seconds"]) or record["search_seconds"] < 0):
            raise ValueError("Question order, results or timing invalid")
        for rank, result in enumerate(results, 1):
            position, chunk = lookup[result["id"]]
            if result["rank"] != rank or any(result[key] != chunk[key] for key in
                                            ("document_id", "start_char", "end_char")):
                raise ValueError("Trace chunk/source alignment invalid")
            expected = float(np.dot(source["vectors"][position], queries[qi]))
            if not math.isfinite(result["score"]) or not math.isclose(result["score"], expected, abs_tol=2e-5):
                raise ValueError("Score inconsistent with saved vectors")
        if any(a["score"] < b["score"] for a, b in zip(results, results[1:])):
            raise ValueError("Scores not ranked")
        metrics, matches = score_results(results, question["references"])
        if metrics != record["metrics"] or matches != [r["covered_reference_ids"] for r in results]:
            raise ValueError("Metrics or covered references inconsistent with source spans")
    return records


def search_experiment(ctx, experiment, source, index, queries):
    records = []
    if index.ntotal < 5:
        raise ValueError("At least 5 chunks required")
    for qi, question in enumerate(ctx["inputs"]["questions"]["questions"]):
        query = np.ascontiguousarray(queries[qi:qi+1])
        start = perf_counter_ns()
        scores, positions = index.search(query, 5)
        elapsed = (perf_counter_ns() - start) / 1e9
        results = []
        for rank, (score, position) in enumerate(zip(scores[0], positions[0]), 1):
            if not 0 <= int(position) < len(source["chunks"]):
                raise ValueError("FAISS position outside chunks")
            chunk = source["chunks"][int(position)]
            results.append({"rank": rank, "score": float(score), **{key: chunk[key] for key in
                            ("id", "document_id", "start_char", "end_char")}})
        metrics, matches = score_results(results, question["references"])
        for result, covered in zip(results, matches):
            result["covered_reference_ids"] = covered
        records.append({"question_id": question["id"], "category": question["category"],
                        "search_seconds": elapsed, "metrics": metrics, "top5": results})
    return {"signature": experiment_signature(ctx, experiment), "searches": records,
            "searches_sha256": digest(canonical(records)),
            "executed_at": datetime.now(timezone.utc).isoformat()}


def validate_rows(rows):
    pairs = {(r["experiment_id"], r["question_id"]) for r in rows}
    expected = {(f"E{i:02d}", f"Q{j:02d}") for i in range(1, 40) for j in range(1, 21)}
    if len(rows) != 780 or pairs != expected:
        raise ValueError("780 distinct searches required")
    counts = Counter(r["experiment_id"] for r in rows)
    if counts != {f"E{i:02d}": 20 for i in range(1, 40)}:
        raise ValueError("20 questions per E01-E39 required")
    for row in rows:
        for name in ("precision_at_5", "recall_at_5", "reciprocal_rank"):
            value = row[name]
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Metric outside [0,1]")


def tables(ctx, experiments, query_data):
    rows, summary, timings, trace = [], [], [], []
    for model_key, (metadata, _) in query_data.items():
        time = query_timing(ctx, model_key)
        timings.append({"kind": "query_encoding", "model": model_key, "experiment_id": "",
                        "queries": 20, "dimension": metadata["statistics"]["dimension"],
                        **{key: time[key] for key in ("model_load_seconds", "tokenization_seconds", "encoding_seconds")},
                        "search_total_seconds": "", "search_mean_seconds": ""})
    for experiment, records in experiments:
        identity = {"experiment_id": experiment["id"], "group": experiment["group"],
                    "model": experiment["model"], "configuration": experiment["chunking_configuration"]}
        current = []
        for record in records:
            row = {**identity, **{key: record[key] for key in ("question_id", "category", "search_seconds")},
                   **record["metrics"]}
            rows.append(row)
            current.append(row)
            trace.append({**identity, **record})
        total = sum(r["search_seconds"] for r in current)
        summary.append({**identity, "questions": 20,
                        "precision_at_5": sum(r["precision_at_5"] for r in current) / 20,
                        "recall_at_5": sum(r["recall_at_5"] for r in current) / 20,
                        "mrr": sum(r["reciprocal_rank"] for r in current) / 20,
                        "mean_search_seconds": total / 20, "total_search_seconds": total})
        timings.append({"kind": "faiss_search", "model": experiment["model"],
                        "experiment_id": experiment["id"], "queries": 20,
                        "dimension": query_data[experiment["model"]][0]["statistics"]["dimension"],
                        "model_load_seconds": "", "tokenization_seconds": "", "encoding_seconds": "",
                        "search_total_seconds": total, "search_mean_seconds": total / 20})
    validate_rows(rows)
    return rows, summary, timings, trace


def csv_bytes(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def execute(ctx, resume_only=False):
    faiss.omp_set_num_threads(4)
    model_keys = tuple(ctx["inputs"]["embedding_config"]["models"])
    query_data = {}
    for model_key in model_keys:
        directory, _, _, _ = query_spec(ctx, model_key)
        if not directory.exists() and not resume_only:
            # Fresh processes release each model fully and isolate torch interop setup.
            subprocess.run([sys.executable, "-m", "src.evaluation", "encode-queries", "--model", model_key,
                            "--config", str(ctx["config_path"])], cwd=ROOT, check=True)
        query_data[model_key] = saved_queries(ctx, model_key)
        query_timing(ctx, model_key)
    experiments = []
    # Frozen order: all 12 primary experiments, then 27 complementary ones.
    for experiment in ctx["protocol"]["experiments"]:
        model_key = experiment["model"]
        source = load_source(ctx["inputs"]["retrieval_config"], model_key, experiment["chunking_configuration"])
        index, _ = load_index(project_path(experiment["index_directory"]), source)
        queries = query_data[model_key][1]
        if source["runtime"] != query_spec(ctx, model_key)[1]["runtime"]:
            raise ValueError("Query and index model runtimes differ")
        validate_vectors(queries, 20, index.d)
        checkpoint = checkpoint_path(ctx, experiment)
        if checkpoint.exists():
            payload = read_json(checkpoint)
        elif resume_only:
            raise FileNotFoundError(f"Missing saved experiment: {checkpoint}")
        else:
            payload = search_experiment(ctx, experiment, source, index, queries)
            validate_searches(payload, ctx, experiment, source, queries)
            write_json(checkpoint, payload)
        records = validate_searches(payload, ctx, experiment, source, queries)
        experiments.append((experiment, records))
        print(f"{experiment['id']} {model_key}/{experiment['chunking_configuration']}: 20 verified searches", flush=True)
        del source, index
        gc.collect()
    rows, summary, timings, trace = tables(ctx, experiments, query_data)
    outputs = {"results": csv_bytes(rows, RESULT_FIELDS), "summary": csv_bytes(summary, SUMMARY_FIELDS),
               "timings": csv_bytes(timings, TIMING_FIELDS),
               "trace": (json.dumps({"schema": 1, "run_signature": ctx["signature"],
                           "searches": trace}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")}
    manifest = {"signature": ctx["signature"], "search_count": len(rows), "top_k": 5,
                "query_encodings": {key: {"signature": query_spec(ctx, key)[1],
                                           "timing": query_timing(ctx, key)} for key in model_keys},
                "checkpoints": {e["id"]: digest(checkpoint_path(ctx, e).read_bytes())
                                for e in ctx["protocol"]["experiments"]},
                "artifact_sha256": {ctx["settings"][key]: digest(value) for key, value in outputs.items()}}
    if resume_only:
        for key, content in outputs.items():
            if project_path(ctx["settings"][key]).read_bytes() != content:
                raise ValueError(f"Saved output mismatch: {key}")
        if read_json(project_path(ctx["settings"]["provenance"])) != manifest:
            raise ValueError("Saved provenance mismatch")
    else:
        for key, content in outputs.items():
            atomic_bytes(project_path(ctx["settings"][key]), content)
        write_json(project_path(ctx["settings"]["provenance"]), manifest)
    print("Validated: 780 searches, 39 summaries, 3900 ranked results; metrics in [0,1].", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "validate", "encode-queries"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation.json")
    parser.add_argument("--model", choices=("minilm", "e5", "bge_m3"))
    args = parser.parse_args()
    try:
        ctx = context(args.config)
        if args.action == "encode-queries":
            if not args.model:
                raise ValueError("--model required")
            encode_queries(ctx, args.model)
        else:
            execute(ctx, resume_only=args.action == "validate")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Evaluation blocked: {error}\n")


if __name__ == "__main__":
    main()
