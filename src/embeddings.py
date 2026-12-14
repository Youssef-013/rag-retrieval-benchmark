"""Offline dense embeddings with validated resume; no retrieval or downloads."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PHRASES = {
    "A": "Le machine learning permet aux machines d’apprendre à partir des données.",
    "B": "L’apprentissage automatique utilise des données pour apprendre des modèles.",
    "C": "La température du four doit être réglée à 180 degrés.",
}
STATISTICS_FIELDS = (
    "model", "model_id", "configuration", "chunk_count", "dimension",
    "max_tokens", "encoding_seconds", "tokenization_seconds", "vectors_bytes",
    "npy_file_bytes", "truncated_chunks", "truncation_rate", "mean_input_tokens",
    "max_input_tokens", "tokens_removed", "reused",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def write_csv(path, rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def write_model_csv(path, rows, fields, model_key):
    """Update one model's metrics while preserving the other models' rows."""
    path = Path(path)
    existing = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(fields):
                raise ValueError(f"Colonnes CSV incompatibles : {path}")
            existing = [row for row in reader if row["model"] != model_key]
    write_csv(path, existing + rows, fields)


def load_settings(path):
    settings = read_json(path)
    expected = {"device": "cpu", "threads": 4, "batch_size": 16,
                "precision": "float32", "normalize_embeddings": True, "local_files_only": True}
    if any(settings.get(key) != value or type(settings.get(key)) is not type(value)
           for key, value in expected.items()):
        raise ValueError("Paramètres requis : CPU, 4 threads, batch 16, float32, normalisation, hors ligne.")
    return settings


def prepare_texts(texts, profile, role="passage"):
    if role not in ("passage", "query"):
        raise ValueError("Rôle attendu : passage ou query.")
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Les entrées doivent être des textes non vides.")
    return [profile[role + "_prefix"] + text for text in texts]


def get_embedding_dimension(model):
    dimension = model.get_embedding_dimension()
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("Dimension d'embedding invalide.")
    return dimension


def cached_snapshot(cache_dir, model_id):
    cache_dir = Path(cache_dir)
    hub = cache_dir / "hub" if (cache_dir / "hub").is_dir() else cache_dir
    repository = hub / ("models--" + model_id.replace("/", "--"))
    reference = repository / "refs" / "main"
    if reference.is_file():
        revision = reference.read_text(encoding="utf-8").strip()
        if not revision or Path(revision).name != revision:
            raise ValueError("Révision locale invalide.")
        snapshot = repository / "snapshots" / revision
    else:
        snapshots = list((repository / "snapshots").glob("*"))
        if len(snapshots) != 1:
            raise FileNotFoundError(f"Snapshot local absent ou ambigu : {model_id}")
        snapshot = snapshots[0]
    if not (snapshot / "modules.json").is_file():
        raise FileNotFoundError(f"Modèle Sentence Transformers absent du cache : {snapshot}")
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            files[path.relative_to(snapshot).as_posix()] = digest(path.read_bytes())
    return snapshot, {"model_id": model_id, "revision": snapshot.name,
                      "snapshot_sha256": digest(canonical(files)), "files": files}


def load_local_model(settings, profile):
    # Set offline flags before importing libraries that use Hugging Face Hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    snapshot, identity = cached_snapshot(settings["cache_dir"], profile["model_id"])
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(settings["threads"])
    torch.set_num_interop_threads(1)
    start = perf_counter()
    model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True,
                               trust_remote_code=False)
    model.float()
    model.eval()
    runtime = {
        "model": identity, "dimension": get_embedding_dimension(model),
        "max_tokens": int(model.max_seq_length),
        "settings": {key: settings[key] for key in (
            "device", "threads", "batch_size", "precision", "normalize_embeddings", "local_files_only")},
        "prefixes": {key: profile[key] for key in ("passage_prefix", "query_prefix")},
        "versions": {name: version(name) for name in (
            "torch", "sentence-transformers", "numpy", "transformers", "tokenizers")},
    }
    if torch.get_num_threads() != 4:
        raise ValueError("Nombre de threads CPU incorrect.")
    return model, runtime, perf_counter() - start


def measure_truncation(model, texts, batch_size=16):
    """Count real tokenizer lengths with specials, compared to model preprocessing."""
    full_lengths, used_lengths = [], []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        # Both calls use the real model tokenizer and identical input formatting.
        # Override only truncation: do not estimate token lengths from characters.
        full = model.preprocess(batch, prompt="", processing_kwargs={"text": {"truncation": False}})
        full_lengths.extend(full["attention_mask"].sum(dim=1).tolist())
        used = model.preprocess(batch, prompt="")
        used_lengths.extend(used["attention_mask"].sum(dim=1).tolist())
    if len(full_lengths) != len(texts) or any(a < b for a, b in zip(full_lengths, used_lengths)):
        raise ValueError("Mesures de tokens incohérentes.")
    if used_lengths != [min(length, model.max_seq_length) for length in full_lengths]:
        raise ValueError("La troncature réelle ne correspond pas à la limite du modèle.")
    truncated = sum(full > used for full, used in zip(full_lengths, used_lengths))
    return {
        "truncated_chunks": truncated,
        "truncation_rate": truncated / len(texts) if texts else 0.0,
        "mean_input_tokens": sum(full_lengths) / len(texts) if texts else 0.0,
        "max_input_tokens": max(full_lengths, default=0),
        "tokens_removed": sum(a - b for a, b in zip(full_lengths, used_lengths)),
    }


def validate_vectors(vectors, count, dimension):
    if vectors.dtype != np.float32 or vectors.shape != (count, dimension):
        raise ValueError("Shape ou dtype des embeddings incompatible.")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings non finis.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4, atol=1e-5):
        raise ValueError("Embeddings non normalisés ou vecteur nul.")


def load_saved_result(directory, signature, ids):
    """Reject stale, incomplete, corrupted, reordered or incompatible artifacts."""
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    if metadata["signature"] != signature:
        raise ValueError(f"Résultat incompatible (corpus/modèle/configuration) : {directory}")
    if read_json(directory / "chunk_ids.json") != ids:
        raise ValueError(f"Ordre des IDs incompatible : {directory}")
    for filename, expected in metadata["artifact_sha256"].items():
        if digest((directory / filename).read_bytes()) != expected:
            raise ValueError(f"Artefact corrompu : {directory / filename}")
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    validate_vectors(vectors, len(ids), signature["runtime"]["dimension"])
    if metadata["statistics"]["vectors_bytes"] != vectors.nbytes:
        raise ValueError("Taille des vecteurs incohérente.")
    return metadata, vectors


def encode_saved(directory, texts, ids, data_identity, model, runtime, profile, role="passage"):
    if not texts or len(texts) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Textes/IDs absents, dupliqués ou non alignés.")
    inputs = prepare_texts(texts, profile, role)
    signature = {"schema": 1, "runtime": runtime, "data": data_identity,
                 "role": role, "texts_sha256": digest(canonical(texts)),
                 "ids_sha256": digest(canonical(ids))}
    directory = Path(directory)
    artifacts = [directory / name for name in ("metadata.json", "embeddings.npy", "chunk_ids.json")]
    if any(path.exists() for path in artifacts):
        metadata, vectors = load_saved_result(directory, signature, ids)
        return metadata, vectors, True
    start = perf_counter()
    truncation = measure_truncation(model, inputs, runtime["settings"]["batch_size"])
    tokenization_seconds = perf_counter() - start
    start = perf_counter()
    vectors = model.encode(inputs, batch_size=16, precision="float32", device="cpu",
                           normalize_embeddings=True, convert_to_numpy=True,
                           prompt="", show_progress_bar=False)
    encoding_seconds = perf_counter() - start
    vectors = np.asarray(vectors, dtype=np.float32)
    validate_vectors(vectors, len(ids), runtime["dimension"])
    buffer = io.BytesIO()
    np.save(buffer, vectors, allow_pickle=False)
    npy_bytes = buffer.getvalue()
    ids_bytes = (json.dumps(ids, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    statistics = {
        "chunk_count": len(ids), "dimension": runtime["dimension"],
        "max_tokens": runtime["max_tokens"], "encoding_seconds": encoding_seconds,
        "tokenization_seconds": tokenization_seconds, "vectors_bytes": vectors.nbytes,
        "npy_file_bytes": len(npy_bytes), **truncation,
    }
    metadata = {"signature": signature, "statistics": statistics, "artifact_sha256": {
        "embeddings.npy": digest(npy_bytes), "chunk_ids.json": digest(ids_bytes)}}
    atomic_bytes(directory / "embeddings.npy", npy_bytes)
    atomic_bytes(directory / "chunk_ids.json", ids_bytes)
    # Metadata is written last: an incomplete run can never be silently reused.
    write_json(directory / "metadata.json", metadata)
    load_saved_result(directory, signature, ids)
    return metadata, vectors, False


@contextmanager
def experiment_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".running"
    handle = path.open("x", encoding="utf-8")
    try:
        handle.write(str(os.getpid()))
        handle.close()
        yield
    finally:
        handle.close()
        path.unlink(missing_ok=True)


def run_experiments(settings_path, corpus_path, chunk_config_path, chunks_dir, output_dir, metrics_dir, model_key=None):
    settings = load_settings(settings_path)
    model_key = model_key or settings["active_model"]
    if model_key not in settings["models"]:
        raise ValueError("Modèle inconnu.")
    profile = settings["models"][model_key]
    corpus_path, chunks_dir = Path(corpus_path), Path(chunks_dir)
    corpus_bytes = corpus_path.read_bytes()
    corpus_hash = digest(corpus_bytes)
    documents = json.loads(corpus_bytes.decode("utf-8"))["documents"]
    sources = {document["metadata"]["id"]: document for document in documents}
    if len(sources) != 15 or len(documents) != 15:
        raise ValueError("15 documents source uniques sont requis.")
    configurations = read_json(chunk_config_path)["configurations"]
    output_dir, metrics_dir = Path(output_dir) / model_key, Path(metrics_dir)
    # Validate all inputs before loading a model or producing any vectors.
    inputs = []
    for configuration in configurations:
        path = chunks_dir / (configuration["id"] + ".json")
        content = path.read_bytes()
        payload = json.loads(content.decode("utf-8"))
        if payload["corpus_sha256"] != corpus_hash or payload["configuration"] != configuration:
            raise ValueError(f"Chunks incompatibles avec le corpus/configuration : {path}")
        if payload["chunk_count"] != len(payload["chunks"]) or not payload["chunks"]:
            raise ValueError(f"Nombre de chunks invalide : {path}")
        if any(chunk["configuration"] != configuration for chunk in payload["chunks"]):
            raise ValueError(f"Configuration de chunk incohérente : {path}")
        for chunk in payload["chunks"]:
            source = sources[chunk["document_id"]]
            if (chunk["source_metadata"] != source["metadata"] or
                    chunk["text"] != source["text"][chunk["start_char"]:chunk["end_char"]]):
                raise ValueError(f"Chunk non conforme au corpus source : {chunk['id']}")
        inputs.append((path, content, payload))
    with experiment_lock(output_dir):
        model, runtime, load_seconds = load_local_model(settings, profile)
        print(f"Modèle chargé une fois : {profile['model_id']} ; "
              f"dimension {runtime['dimension']} ; maximum {runtime['max_tokens']} tokens.", flush=True)
        write_json(output_dir / "run_info.json", {"runtime": runtime, "model_load_seconds": load_seconds})
        rows = []
        for path, content, payload in inputs:
            identifier = payload["configuration"]["id"]
            chunks = payload["chunks"]
            data_identity = {"corpus_sha256": corpus_hash, "chunks_sha256": digest(content),
                             "configuration": payload["configuration"], "kind": "chunks"}
            metadata, _, reused = encode_saved(
                output_dir / identifier, [chunk["text"] for chunk in chunks],
                [chunk["id"] for chunk in chunks], data_identity, model, runtime, profile)
            rows.append({"model": model_key, "model_id": profile["model_id"],
                         "configuration": identifier, **metadata["statistics"], "reused": reused})
            print(f"{identifier} : {metadata['statistics']['chunk_count']} vecteurs ; "
                  f"troncature {metadata['statistics']['truncation_rate']:.2%} ; "
                  f"{'réutilisé' if reused else 'calculé'}.", flush=True)
        phrase_metadata, phrase_vectors, reused = encode_saved(
            output_dir / "semantic_similarity", list(PHRASES.values()), list(PHRASES),
            {"kind": "semantic_similarity", "phrases": PHRASES}, model, runtime, profile)
        similarities = []
        for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
            i, j = list(PHRASES).index(a), list(PHRASES).index(b)
            cosine = float(np.dot(phrase_vectors[i], phrase_vectors[j]) /
                           (np.linalg.norm(phrase_vectors[i]) * np.linalg.norm(phrase_vectors[j])))
            similarities.append({"model": model_key, "model_id": profile["model_id"],
                                 "pair": f"{a}-{b}", "sentence_a": PHRASES[a],
                                 "sentence_b": PHRASES[b], "cosine_similarity": cosine})
        if digest(corpus_path.read_bytes()) != corpus_hash:
            raise ValueError("Le corpus a changé pendant l'encodage.")
        if any(path.read_bytes() != content for path, content, _ in inputs):
            raise ValueError("Les chunks ont changé pendant l'encodage.")
        write_model_csv(metrics_dir / "embedding_statistics.csv", rows, STATISTICS_FIELDS, model_key)
        write_model_csv(metrics_dir / "semantic_similarity.csv", similarities,
                        ("model", "model_id", "pair", "sentence_a", "sentence_b", "cosine_similarity"),
                        model_key)
    return rows, similarities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/embeddings.json")
    parser.add_argument("--model", choices=("minilm", "e5", "bge_m3"), default=None)
    arguments = parser.parse_args()
    try:
        run_experiments(arguments.config, ROOT / "data/processed/corpus.json",
                        ROOT / "configs/chunking.json", ROOT / "data/processed/chunks",
                        ROOT / "data/processed/embeddings", ROOT / "results/metrics", arguments.model)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Erreur : {error}\nAucun résultat incompatible n'est réutilisé. "
                    "En cas d'artefacts incomplets, isoler le seul dossier concerné avant de relancer.\n")


if __name__ == "__main__":
    main()
