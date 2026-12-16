"""Validate a frozen experimental protocol; never execute retrieval experiments."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("définition", "fonctionnement", "information précise", "combinaison d'informations")
MODELS = ("minilm", "e5", "bge_m3")
PRIMARY = ("C3", "W3", "S3", "P1")
CONTROLLED = {
    "top_k": 5, "index_type": "IndexFlatIP", "metric": "inner_product",
    "device": "cpu", "threads": 4, "batch_size": 16, "precision": "float32",
    "normalize_embeddings": True, "local_files_only": True, "query_role": "query",
}
RELEVANCE_RULE = {
    "minimum_reference_coverage": 0.5, "same_document": True,
    "offset_unit": "unicode_character", "end_exclusive": True,
    "combine_subthreshold_chunks": False,
    "recall_counting_unit": "unique_reference_ids_per_question",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def normalized_question(value):
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


def validate_questions(annotations, corpus, require_reviewed=False):
    require(annotations.get("schema_version") == 1 and annotations.get("language") == "fr",
            "Schéma ou langue des annotations invalide.")
    documents = corpus.get("documents", [])
    sources = {document["metadata"]["id"]: document for document in documents}
    require(len(sources) == len(documents) and bool(sources), "Documents source dupliqués ou absents.")
    questions = annotations.get("questions")
    require(isinstance(questions, list) and len(questions) == 20, "20 questions sont requises.")
    question_ids, texts, reference_ids, referenced_documents = set(), set(), set(), set()
    counts = Counter()
    for question in questions:
        require(isinstance(question, dict), "Question invalide.")
        identifier = question.get("id")
        require(nonempty(identifier) and identifier not in question_ids, "ID de question absent ou dupliqué.")
        require(nonempty(question.get("question")), f"Question vide : {identifier}")
        text_key = normalized_question(question["question"])
        require(text_key not in texts, f"Texte de question dupliqué : {identifier}")
        require(question.get("category") in CATEGORIES, f"Catégorie invalide : {identifier}")
        require(nonempty(question.get("reference_answer")), f"Réponse de référence vide : {identifier}")
        question_ids.add(identifier)
        texts.add(text_key)
        counts[question["category"]] += 1
        references = question.get("references")
        require(isinstance(references, list) and bool(references), f"Références absentes : {identifier}")
        if question["category"] == "combinaison d'informations":
            require(len(references) >= 2, f"Plusieurs références sont requises : {identifier}")
        spans = set()
        for reference in references:
            require(isinstance(reference, dict), "Référence invalide.")
            require(not {"chunk_id", "rank", "score", "model", "configuration"}.intersection(reference),
                    "Les références doivent être indépendantes des chunks et classements.")
            reference_id = reference.get("reference_id")
            require(nonempty(reference_id) and reference_id not in reference_ids,
                    "ID de référence absent ou dupliqué.")
            document_id = reference.get("document_id")
            require(type(document_id) in (int, str) and document_id in sources,
                    f"Document de référence inexistant : {reference_id}")
            source = sources[document_id]
            start, end = reference.get("start_char"), reference.get("end_char")
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(source["text"]),
                    f"Positions invalides : {reference_id}")
            require(nonempty(reference.get("text")) and reference["text"] == source["text"][start:end],
                    f"Extrait non exact : {reference_id}")
            require(reference.get("source") == source["metadata"],
                    f"Métadonnées source non exactes : {reference_id}")
            span = (document_id, start, end)
            require(span not in spans, f"Même passage dupliqué pour {identifier}")
            spans.add(span)
            reference_ids.add(reference_id)
            referenced_documents.add(document_id)
    require(dict(counts) == {category: 5 for category in CATEGORIES}, "Cinq questions par catégorie sont requises.")
    review = annotations.get("manual_review", {})
    require(review.get("status") in ("pending", "approved"), "Statut de révision manuelle invalide.")
    if review["status"] == "approved":
        require(nonempty(review.get("reviewer")) and nonempty(review.get("reviewed_at")),
                "Une révision approuvée exige un réviseur et une date.")
        try:
            reviewed_at = datetime.fromisoformat(review["reviewed_at"].replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("Date de révision ISO 8601 invalide.") from error
        require(reviewed_at.tzinfo is not None, "La date de révision doit indiquer un fuseau horaire.")
    if require_reviewed:
        require(review["status"] == "approved", "Validation manuelle requise avant l'exercice 6.")
    return {"questions": len(questions), "categories": dict(counts),
            "reference_passages": len(reference_ids), "referenced_documents": len(referenced_documents),
            "manual_review_status": review["status"]}


def validate_matrix(protocol, chunking, embedding, retrieval):
    require(protocol.get("schema_version") == 1, "Schéma de protocole invalide.")
    require(protocol.get("controlled_variables") == CONTROLLED, "Variables contrôlées modifiées.")
    require(protocol.get("categories") == list(CATEGORIES), "Catégories du protocole invalides.")
    require(protocol.get("primary_chunking_configurations") == list(PRIMARY), "Matrice principale invalide.")
    require(protocol.get("future_relevance_rule") == RELEVANCE_RULE, "Règle future de pertinence invalide.")
    require(retrieval["top_k"] == 5 and retrieval["index_type"] == "IndexFlatIP"
            and retrieval["metric"] == "inner_product", "Paramètres de recherche incompatibles.")
    chunks = {configuration["id"] for configuration in chunking["configurations"]}
    require(len(chunks) == len(chunking["configurations"]) == 13, "13 configurations de chunking uniques requises.")
    require(set(embedding["models"]) == set(MODELS), "Trois modèles attendus.")
    experiments = protocol.get("experiments")
    require(isinstance(experiments, list) and len(experiments) == 39, "39 expériences sont requises.")
    ids, pairs, primary, complementary = set(), set(), set(), set()
    for experiment in experiments:
        require(set(experiment) == {"id", "group", "chunking_configuration", "model", "index_directory"},
                "Champs d'expérience invalides ou surcharge de variables contrôlées.")
        identifier = experiment["id"]
        require(nonempty(identifier) and identifier not in ids, "ID d'expérience absent ou dupliqué.")
        chunk, model = experiment["chunking_configuration"], experiment["model"]
        require(chunk in chunks and model in MODELS, "Chunking ou modèle inexistant.")
        pair = (chunk, model)
        require(pair not in pairs, "Paire chunking/modèle dupliquée.")
        expected_group = "primary" if chunk in PRIMARY else "complementary"
        require(experiment["group"] == expected_group, "Groupe d'expérience incorrect.")
        expected_path = (Path(retrieval["indexes_dir"]) / model / chunk).as_posix()
        require(experiment["index_directory"] == expected_path, "Chemin d'index incompatible.")
        ids.add(identifier)
        pairs.add(pair)
        (primary if expected_group == "primary" else complementary).add(identifier)
    require(ids == {f"E{n:02d}" for n in range(1, 40)}, "IDs E01–E39 attendus.")
    require(primary == {f"E{n:02d}" for n in range(1, 13)}, "E01–E12 doivent former la matrice principale.")
    require(len(complementary) == 27, "27 expériences complémentaires requises.")
    require(pairs == {(chunk, model) for chunk in chunks for model in MODELS}, "Produit cartésien incomplet.")
    return {"primary_experiments": len(primary), "complementary_experiments": len(complementary),
            "total_experiments": len(experiments)}


def verified_inputs(protocol, root):
    expected = {"corpus", "questions", "chunking_config", "embedding_config", "retrieval_config"}
    require(set(protocol.get("inputs", {})) == expected, "Cinq entrées figées attendues.")
    result = {}
    for name, specification in protocol["inputs"].items():
        path = (root / specification["path"]).resolve()
        require(path.is_relative_to(root.resolve()), "Entrée hors du projet.")
        content = path.read_bytes()
        require(sha256(content) == specification["sha256"], f"Empreinte modifiée : {specification['path']}")
        result[name] = json.loads(content.decode("utf-8"))
    require(result["questions"]["corpus_sha256"] == protocol["inputs"]["corpus"]["sha256"],
            "Les annotations ne correspondent pas au corpus figé.")
    return result


def validate_indexes(protocol, retrieval_settings, root):
    # Read/deserialize/reconstruct only: never call search(), encode() or build().
    from src.retrieval import load_index, load_source

    dimensions, vectors = {}, 0
    for experiment in protocol["experiments"]:
        source = load_source(retrieval_settings, experiment["model"], experiment["chunking_configuration"])
        index, _ = load_index(root / experiment["index_directory"], source)
        require(index.ntotal == len(source["ids"]) and index.d == source["runtime"]["dimension"],
                f"Index incompatible : {experiment['id']}")
        model = experiment["model"]
        require(model not in dimensions or dimensions[model] == index.d, "Dimensions variables pour un modèle.")
        dimensions[model] = index.d
        vectors += index.ntotal
    return {"indexes_verified": len(protocol["experiments"]), "indexed_vectors": vectors,
            "dimensions": dimensions}


def validate_protocol(config_path=ROOT / "configs/experiments.json", root=ROOT,
                      check_indexes=True, require_reviewed=False):
    root = Path(root)
    protocol = read_json(config_path)
    inputs = verified_inputs(protocol, root)
    report = validate_questions(inputs["questions"], inputs["corpus"], require_reviewed)
    report.update(validate_matrix(protocol, inputs["chunking_config"], inputs["embedding_config"],
                                  inputs["retrieval_config"]))
    if check_indexes:
        report.update(validate_indexes(protocol, inputs["retrieval_config"], root))
    else:
        report["indexes_verified"] = 0
    report["retrieval_experiments_run"] = False
    report["manual_validation_required_before_exercise_6"] = report["manual_review_status"] != "approved"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate",))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments.json")
    parser.add_argument("--skip-indexes", action="store_true", help="Contrôles structurels seulement.")
    parser.add_argument("--require-reviewed", action="store_true", help="Exiger la validation humaine signée.")
    args = parser.parse_args()
    try:
        report = validate_protocol(args.config, check_indexes=not args.skip_indexes,
                                   require_reviewed=args.require_reviewed)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Erreur de validation : {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
