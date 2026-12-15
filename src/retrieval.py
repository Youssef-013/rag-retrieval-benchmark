"""FAISS exact dense retrieval from saved embeddings; only questions are encoded."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from src.embeddings import (
    ROOT, atomic_bytes, canonical, digest, load_local_model, load_saved_result,
    load_settings, prepare_texts, read_json, validate_vectors, write_csv, write_json,
)


STATISTICS_FIELDS = (
    "model", "model_id", "configuration", "index_type", "dimension", "ntotal",
    "indexing_seconds", "index_bytes", "faiss_version", "reused",
)


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_retrieval_settings(path=ROOT / "configs/retrieval.json"):
    settings = read_json(path)
    if settings.get("index_type") != "IndexFlatIP" or settings.get("metric") != "inner_product":
        raise ValueError("Seul IndexFlatIP avec produit scalaire est autorisé.")
    if type(settings.get("threads")) is not int or settings["threads"] <= 0:
        raise ValueError("Nombre de threads invalide.")
    validate_k(settings.get("top_k"))
    return settings


def validate_k(k):
    if type(k) is not int or k <= 0:
        raise ValueError("K doit être un entier strictement positif.")


def make_index(vectors):
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or min(vectors.shape) <= 0:
        raise ValueError("Matrice de vecteurs non vide attendue.")
    validate_vectors(vectors, vectors.shape[0], vectors.shape[1])
    start = perf_counter()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    return index, perf_counter() - start


def verify_index(index, vectors):
    if (not isinstance(index, faiss.IndexFlatIP) or index.metric_type != faiss.METRIC_INNER_PRODUCT
            or index.d != vectors.shape[1] or index.ntotal != len(vectors) or not index.is_trained):
        raise ValueError("Type, métrique, dimension ou ntotal de l'index incorrect.")
    # IndexFlat stores exact float32 vectors, in insertion order.
    if not np.array_equal(index.reconstruct_n(0, index.ntotal), vectors):
        raise ValueError("Vecteurs ou ordre de l'index incompatibles avec les embeddings.")


def load_source(settings, model_key, configuration_id):
    embedding_settings = load_settings(project_path(settings["embedding_config"]))
    if model_key not in embedding_settings["models"]:
        raise ValueError("Modèle inconnu.")
    configs = read_json(project_path(settings["chunking_config"]))["configurations"]
    configurations = {config["id"]: config for config in configs}
    if configuration_id not in configurations:
        raise ValueError("Configuration de chunking inconnue.")
    configuration = configurations[configuration_id]
    corpus_bytes = project_path(settings["corpus"]).read_bytes()
    corpus = json.loads(corpus_bytes.decode("utf-8"))
    sources = {document["metadata"]["id"]: document for document in corpus["documents"]}
    chunk_path = project_path(settings["chunks_dir"]) / (configuration_id + ".json")
    chunk_bytes = chunk_path.read_bytes()
    payload = json.loads(chunk_bytes.decode("utf-8"))
    if payload["configuration"] != configuration or payload["corpus_sha256"] != digest(corpus_bytes):
        raise ValueError("Chunks incompatibles avec le corpus ou la configuration.")
    chunks = payload["chunks"]
    ids = [chunk["id"] for chunk in chunks]
    if not chunks or len(chunks) != payload["chunk_count"] or len(set(ids)) != len(ids):
        raise ValueError("Chunks vides, nombre incohérent ou IDs dupliqués.")
    for chunk in chunks:
        source = sources[chunk["document_id"]]
        start, end = chunk["start_char"], chunk["end_char"]
        if (not 0 <= start < end <= len(source["text"]) or chunk["text"] != source["text"][start:end]
                or chunk["source_metadata"] != source["metadata"] or chunk["configuration"] != configuration):
            raise ValueError(f"Texte, positions ou métadonnées incompatibles : {chunk['id']}")
    directory = project_path(settings["embeddings_dir"]) / model_key / configuration_id
    embedding_metadata = read_json(directory / "metadata.json")
    runtime = read_json(directory.parent / "run_info.json")["runtime"]
    profile = embedding_settings["models"][model_key]
    if (runtime["model"]["model_id"] != profile["model_id"]
            or runtime["prefixes"] != {key: profile[key] for key in runtime["prefixes"]}
            or runtime["settings"] != {key: embedding_settings[key] for key in runtime["settings"]}
            or runtime["model"]["snapshot_sha256"] != digest(canonical(runtime["model"]["files"]))):
        raise ValueError("Modèle ou paramètres d'embedding incompatibles.")
    signature = {
        "schema": 1, "runtime": runtime,
        "data": {"corpus_sha256": digest(corpus_bytes), "chunks_sha256": digest(chunk_bytes),
                 "configuration": configuration, "kind": "chunks"},
        "role": "passage", "texts_sha256": digest(canonical([chunk["text"] for chunk in chunks])),
        "ids_sha256": digest(canonical(ids)),
    }
    metadata, vectors = load_saved_result(directory, signature, ids)
    if metadata != embedding_metadata or len(vectors) != len(chunks):
        raise ValueError("Métadonnées ou effectifs d'embedding incohérents.")
    if (metadata["statistics"]["dimension"] != runtime["dimension"]
            or metadata["statistics"]["chunk_count"] != len(ids)):
        raise ValueError("Dimension ou compte des métadonnées invalide.")
    index_signature = {
        "schema": 1, "model": model_key, "index_type": "IndexFlatIP", "metric": "inner_product",
        "embedding_metadata_sha256": digest((directory / "metadata.json").read_bytes()),
        "embedding_signature": signature, "faiss_version": version("faiss-cpu"),
    }
    return {"chunks": chunks, "ids": ids, "vectors": vectors, "runtime": runtime,
            "embedding_settings": embedding_settings, "signature": index_signature}


def save_index(directory, index, source, indexing_seconds):
    directory = Path(directory)
    verify_index(index, source["vectors"])
    serialized = faiss.serialize_index(index).tobytes()
    ids_bytes = (json.dumps(source["ids"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    metadata = {
        "signature": source["signature"],
        "statistics": {"dimension": index.d, "ntotal": index.ntotal,
                       "indexing_seconds": indexing_seconds, "index_bytes": len(serialized)},
        "artifact_sha256": {"index.faiss": digest(serialized), "chunk_ids.json": digest(ids_bytes)},
    }
    atomic_bytes(directory / "index.faiss", serialized)
    atomic_bytes(directory / "chunk_ids.json", ids_bytes)
    write_json(directory / "metadata.json", metadata)
    return metadata


def load_index(directory, source):
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    if metadata["signature"] != source["signature"]:
        raise ValueError("Provenance de l'index incompatible avec les embeddings.")
    if read_json(directory / "chunk_ids.json") != source["ids"]:
        raise ValueError("Ordre des IDs de l'index incompatible.")
    if set(metadata["artifact_sha256"]) != {"index.faiss", "chunk_ids.json"}:
        raise ValueError("Liste d'artefacts invalide.")
    for name, expected in metadata["artifact_sha256"].items():
        if digest((directory / name).read_bytes()) != expected:
            raise ValueError(f"Index ou IDs corrompus : {name}")
    raw = (directory / "index.faiss").read_bytes()
    index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8).copy())
    verify_index(index, source["vectors"])
    stats = metadata["statistics"]
    if stats["dimension"] != index.d or stats["ntotal"] != index.ntotal or stats["index_bytes"] != len(raw):
        raise ValueError("Statistiques de l'index incohérentes.")
    return index, metadata


def build_indexes(settings):
    """Build or verify the 3 × 13 exact indexes without loading any model."""
    faiss.omp_set_num_threads(settings["threads"])
    embedding_settings = load_settings(project_path(settings["embedding_config"]))
    configurations = read_json(project_path(settings["chunking_config"]))["configurations"]
    rows = []
    for model_key in embedding_settings["models"]:
        for configuration in configurations:
            identifier = configuration["id"]
            source = load_source(settings, model_key, identifier)
            directory = project_path(settings["indexes_dir"]) / model_key / identifier
            reused = any((directory / name).exists() for name in ("index.faiss", "metadata.json", "chunk_ids.json"))
            if reused:
                index, metadata = load_index(directory, source)
            else:
                index, seconds = make_index(source["vectors"])
                save_index(directory, index, source, seconds)
                index, metadata = load_index(directory, source)
            rows.append({
                "model": model_key, "model_id": source["runtime"]["model"]["model_id"],
                "configuration": identifier, "index_type": "IndexFlatIP",
                **metadata["statistics"], "faiss_version": version("faiss-cpu"), "reused": reused,
            })
            print(f"{model_key}/{identifier} : d={index.d}, ntotal={index.ntotal}, "
                  f"{metadata['statistics']['index_bytes']} octets ; vérifié.", flush=True)
    write_csv(project_path(settings["statistics"]), rows, STATISTICS_FIELDS)
    return rows


class Retriever:
    """Retain one index and lazily load one compatible query model per instance."""

    def __init__(self, index, chunks, runtime, embedding_settings, model_key, query_model=None):
        self.index = index
        self.chunks = chunks
        self.runtime = runtime
        self.embedding_settings = embedding_settings
        self.model_key = model_key
        self.model = query_model
        if index.ntotal != len(chunks) or index.d != runtime["dimension"]:
            raise ValueError("Index et chunks incompatibles.")

    @classmethod
    def open(cls, settings, model_key=None, configuration_id=None):
        model_key = model_key or settings["default_model"]
        configuration_id = configuration_id or settings["default_configuration"]
        faiss.omp_set_num_threads(settings["threads"])
        source = load_source(settings, model_key, configuration_id)
        directory = project_path(settings["indexes_dir"]) / model_key / configuration_id
        index, _ = load_index(directory, source)
        return cls(index, source["chunks"], source["runtime"], source["embedding_settings"], model_key)

    def search_vector(self, query, k=5):
        validate_k(k)
        query = np.asarray(query)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        validate_vectors(query, 1, self.index.d)
        if not self.index.ntotal:
            return []
        scores, positions = self.index.search(np.ascontiguousarray(query), min(k, self.index.ntotal))
        results = []
        for rank, (score, position) in enumerate(zip(scores[0], positions[0]), 1):
            if not 0 <= int(position) < len(self.chunks):
                raise ValueError("Position FAISS hors des chunks.")
            chunk = self.chunks[int(position)]
            results.append({
                "rank": rank, "score": float(score), "id": chunk["id"],
                "document_id": chunk["document_id"], "text": chunk["text"],
                "source": deepcopy(chunk["source_metadata"]),
                "start_char": chunk["start_char"], "end_char": chunk["end_char"],
            })
        return results

    def search(self, question, k=5):
        validate_k(k)
        profile = self.embedding_settings["models"][self.model_key]
        inputs = prepare_texts([question], profile, role="query")
        if self.model is None:
            model, runtime, _ = load_local_model(self.embedding_settings, profile)
            if runtime != self.runtime:
                raise ValueError("Le modèle local ne correspond pas au modèle ayant encodé l'index.")
            self.model = model
        query = self.model.encode(inputs, batch_size=16, precision="float32", device="cpu",
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  prompt="", show_progress_bar=False)
        return self.search_vector(np.asarray(query, dtype=np.float32), k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/retrieval.json")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("build", help="Construire/vérifier les 39 index, sans modèle.")
    search = actions.add_parser("search", help="Encoder uniquement les questions et rechercher.")
    search.add_argument("--model", choices=("minilm", "e5", "bge_m3"))
    search.add_argument("--configuration")
    search.add_argument("--question", required=True, action="append")
    search.add_argument("--k", type=int)
    arguments = parser.parse_args()
    try:
        settings = load_retrieval_settings(arguments.config)
        if arguments.action == "build":
            rows = build_indexes(settings)
            print(f"{len(rows)} index vérifiés ; {sum(row['ntotal'] for row in rows)} vecteurs indexés.")
        else:
            retriever = Retriever.open(settings, arguments.model, arguments.configuration)
            k = settings["top_k"] if arguments.k is None else arguments.k
            validate_k(k)
            for question in arguments.question:
                results = retriever.search(question, k)
                print(json.dumps({"model": retriever.model_key, "question": question,
                                  "k": k, "results": results}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
