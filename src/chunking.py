"""Exact source-slice chunking and descriptive metrics; standard library only."""

import argparse
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import fmean
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# Simple heuristic: final punctuation, optional closing quotes, then whitespace.
# Abbreviations can split incorrectly; headings/lists without punctuation may merge.
SENTENCE_END = re.compile(r'''[.!?…]+[»”"’')\]]*(?:\s+|$)''')
PARAGRAPH_END = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
METRIC_FIELDS = (
    "configuration", "method", "chunk_count",
    "mean_characters", "min_characters", "max_characters",
    "mean_words", "min_words", "max_words",
)


def validate_configuration(configuration):
    if not isinstance(configuration, dict):
        raise ValueError("Une configuration doit être un objet JSON.")
    identifier = configuration.get("id")
    if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", identifier):
        raise ValueError("ID de configuration invalide.")
    method = configuration.get("method")
    if method not in ("characters", "words", "sentences", "paragraphs"):
        raise ValueError("Méthode de découpage inconnue.")
    size = configuration.get("max_chars" if method == "paragraphs" else "size")
    overlap = configuration.get("overlap")
    if type(size) is not int or size <= 0:
        raise ValueError("La taille doit être un entier strictement positif.")
    if type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Le chevauchement doit vérifier 0 <= overlap < taille.")
    if method == "paragraphs" and overlap != 0:
        raise ValueError("Le découpage par paragraphes ne permet pas de chevauchement.")


def load_configurations(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    configurations = payload.get("configurations") if isinstance(payload, dict) else None
    if not isinstance(configurations, list) or not configurations:
        raise ValueError("Liste de configurations absente ou vide.")
    identifiers = set()
    for configuration in configurations:
        validate_configuration(configuration)
        if configuration["id"] in identifiers:
            raise ValueError("ID de configuration dupliqué.")
        identifiers.add(configuration["id"])
    return configurations


def word_boundaries(text):
    """Whitespace-delimited words; boundary whitespace belongs to the left unit."""
    words = list(re.finditer(r"\S+", text))
    return [0] + [word.start() for word in words[1:]] + [len(text)]


def sentence_boundaries(text):
    """Return heuristic sentence starts, preserving all source whitespace."""
    boundaries = [0]
    for match in SENTENCE_END.finditer(text):
        if match.end() < len(text) and text[match.end():].strip():
            boundaries.append(match.end())
    return boundaries + [len(text)]


def window_spans(boundaries, size, overlap):
    count = len(boundaries) - 1
    start = 0
    while start < count:
        end = min(start + size, count)
        yield boundaries[start], boundaries[end]
        # Do not emit an overlapping suffix already covered by this last window.
        if end == count:
            break
        start += size - overlap


def paragraph_spans(text, maximum):
    """Greedily group small paragraphs and split long ones at preferred borders."""
    boundaries = [0] + [
        match.end() for match in PARAGRAPH_END.finditer(text)
        if match.end() < len(text) and text[match.end():].strip()
    ] + [len(text)]
    pieces = []
    for start, end in zip(boundaries, boundaries[1:]):
        # Find candidate borders once per paragraph, using original offsets.
        sentence_ends = [start + m.end() for m in SENTENCE_END.finditer(text[start:end])]
        word_ends = [start + m.end() for m in re.finditer(r"\s+", text[start:end])]
        while end - start > maximum:
            limit = start + maximum
            preferred = [position for position in sentence_ends if start < position <= limit]
            if not preferred:
                preferred = [position for position in word_ends if start < position <= limit]
            cut = preferred[-1] if preferred else limit
            pieces.append((start, cut))
            start = cut
        if start < end:
            pieces.append((start, end))
    grouped = []
    for start, end in pieces:
        if grouped and end - grouped[-1][0] <= maximum:
            grouped[-1] = (grouped[-1][0], end)
        else:
            grouped.append((start, end))
    return grouped


def chunk_document(text, document_id, configuration, source_metadata):
    """Return chunks whose text equals source[start_char:end_char] exactly."""
    validate_configuration(configuration)
    if not isinstance(text, str) or not isinstance(source_metadata, dict):
        raise ValueError("Texte ou métadonnées invalides.")
    if type(document_id) not in (str, int):
        raise ValueError("L'ID du document doit être une chaîne ou un entier.")
    if not text.strip():
        return []
    method = configuration["method"]
    if method == "paragraphs":
        spans = paragraph_spans(text, configuration["max_chars"])
    else:
        if method == "characters":
            # Code-point offsets, like Python string slicing; no byte offsets.
            boundaries = range(len(text) + 1)
        elif method == "words":
            boundaries = word_boundaries(text)
        else:
            boundaries = sentence_boundaries(text)
        spans = window_spans(boundaries, configuration["size"], configuration["overlap"])
    chunks = []
    for index, (start, end) in enumerate(spans, 1):
        chunk_text = text[start:end]
        chunks.append({
            "id": f"{configuration['id']}:{json.dumps(document_id, ensure_ascii=False)}:{index:06d}",
            "document_id": document_id,
            "configuration": deepcopy(configuration),
            "source_metadata": deepcopy(source_metadata),
            "text": chunk_text, "start_char": start, "end_char": end,
            "char_count": len(chunk_text), "word_count": len(chunk_text.split()),
        })
    return chunks


def validate_chunks(text, chunks, document_id, configuration, metadata):
    """Check coverage, exact offsets, metadata and absence of redundant tails."""
    if not text.strip():
        if chunks:
            raise ValueError("Un texte vide ne doit pas produire de chunks.")
        return
    if not chunks:
        raise ValueError("Un document non vide doit produire des chunks.")
    covered_end, previous_start = 0, -1
    identifiers = set()
    for chunk in chunks:
        start, end = chunk["start_char"], chunk["end_char"]
        if not (0 <= start < end <= len(text)) or start > covered_end:
            raise ValueError("Positions invalides ou trou dans la couverture.")
        if start <= previous_start or end <= covered_end:
            raise ValueError("Chunk redondant ou positions non croissantes.")
        if configuration["overlap"] == 0 and start != covered_end:
            raise ValueError("Chevauchement inattendu.")
        if chunk["text"] != text[start:end]:
            raise ValueError("Le texte ne correspond pas aux positions.")
        if chunk["char_count"] != end - start or chunk["word_count"] != len(chunk["text"].split()):
            raise ValueError("Comptages incohérents.")
        if (chunk["document_id"] != document_id or chunk["configuration"] != configuration
                or chunk["source_metadata"] != metadata or chunk["id"] in identifiers):
            raise ValueError("Identifiants, configuration ou métadonnées incohérents.")
        if configuration["method"] == "paragraphs" and end - start > configuration["max_chars"]:
            raise ValueError("Limite de caractères dépassée.")
        identifiers.add(chunk["id"])
        previous_start, covered_end = start, end
    if covered_end != len(text):
        raise ValueError("La fin du texte n'est pas couverte.")


def chunking_statistics(chunks, configuration):
    result = {"configuration": configuration["id"], "method": configuration["method"],
              "chunk_count": len(chunks)}
    for label, field in (("characters", "char_count"), ("words", "word_count")):
        values = [chunk[field] for chunk in chunks]
        result.update({
            f"mean_{label}": fmean(values) if values else 0.0,
            f"min_{label}": min(values) if values else 0,
            f"max_{label}": max(values) if values else 0,
        })
    return result


def write_atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_benchmark(corpus_path, configuration_path, output_dir, statistics_path):
    """Run descriptive chunking only; no retrieval evaluation is performed."""
    corpus_path, output_dir = Path(corpus_path).resolve(), Path(output_dir).resolve()
    statistics_path = Path(statistics_path).resolve()
    original = corpus_path.read_bytes()
    corpus = json.loads(original.decode("utf-8"))
    documents = corpus.get("documents") if isinstance(corpus, dict) else None
    if not isinstance(documents, list) or len(documents) != 15:
        raise ValueError("Le corpus nettoyé doit contenir exactement 15 documents.")
    document_ids = set()
    for document in documents:
        if not isinstance(document, dict) or not isinstance(document.get("metadata"), dict):
            raise ValueError("Métadonnées du corpus absentes.")
        identifier = document["metadata"].get("id")
        if type(identifier) not in (str, int) or (type(identifier), identifier) in document_ids:
            raise ValueError("ID de document absent, invalide ou dupliqué.")
        if not isinstance(document.get("text"), str) or not document["text"].strip():
            raise ValueError("Document nettoyé vide ou invalide.")
        document_ids.add((type(identifier), identifier))
    configurations = load_configurations(configuration_path)
    targets = [output_dir / f"{configuration['id']}.json" for configuration in configurations]
    if corpus_path in [path.resolve() for path in targets + [statistics_path]]:
        raise ValueError("Une sortie écraserait le corpus source.")
    if statistics_path in [path.resolve() for path in targets]:
        raise ValueError("Les sorties JSON et CSV doivent être distinctes.")
    rows = []
    for configuration, target in zip(configurations, targets):
        chunks = []
        for document in documents:
            metadata = deepcopy(document["metadata"])
            current = chunk_document(document["text"], metadata["id"], configuration, metadata)
            validate_chunks(document["text"], current, metadata["id"], configuration, metadata)
            # Keep preprocessing section offsets without changing source metadata.
            if "detected_sections" in document:
                for chunk in current:
                    chunk["document_sections"] = deepcopy(document["detected_sections"])
            chunks.extend(current)
        if len({chunk["id"] for chunk in chunks}) != len(chunks):
            raise ValueError("IDs de chunks dupliqués.")
        payload = {
            "configuration": configuration, "document_count": len(documents),
            "corpus_sha256": hashlib.sha256(original).hexdigest(),
            "chunk_count": len(chunks), "chunks": chunks,
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        write_atomic(target, serialized)
        if json.loads(target.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Échec de vérification : {target}")
        rows.append(chunking_statistics(chunks, configuration))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=METRIC_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(statistics_path, buffer.getvalue())
    if corpus_path.read_bytes() != original:
        raise ValueError("Le corpus source a changé pendant l'exécution.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/processed/corpus.json")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs/chunking.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/chunks")
    parser.add_argument("--statistics", type=Path, default=ROOT / "results/metrics/chunking_statistics.csv")
    arguments = parser.parse_args()
    try:
        rows = run_benchmark(arguments.corpus, arguments.configs, arguments.output_dir, arguments.statistics)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")
    for row in rows:
        print(f"{row['configuration']} : {row['chunk_count']} chunks ; "
              f"caractères moy/min/max = {row['mean_characters']:.2f}/"
              f"{row['min_characters']}/{row['max_characters']} ; "
              f"mots moy/min/max = {row['mean_words']:.2f}/{row['min_words']}/{row['max_words']}")
    print(f"{len(rows)} configurations exécutées ; positions et couverture vérifiées ; corpus inchangé.")


if __name__ == "__main__":
    main()
