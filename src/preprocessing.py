"""Prepare the UTF-8 corpus without changing raw files (standard library only)."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unicodedata


ROOT = Path(__file__).resolve().parents[1]


def clean_text(text):
    """Normalize Unicode and whitespace while retaining paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n")
    for separator in ("\u2029", "\f"):
        text = text.replace(separator, "\n\n")
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        character for character in text
        if character in "\n\t" or unicodedata.category(character) not in {"Cc", "Cf"}
    )
    # Normalize each line separately: never flatten headings or paragraphs.
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return unicodedata.normalize(
        "NFC", re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    )


def text_statistics(text):
    """Words are whitespace-delimited units, not linguistic tokens."""
    return {
        "characters": len(text),
        "bytes_utf8": len(text.encode("utf-8")),
        "words": len(text.split()),
        "paragraphs": len([part for part in re.split(r"\n\s*\n", text) if part.strip()]),
    }


def extract_sections(text):
    """Describe explicit wiki headings; offsets refer to the cleaned text."""
    pattern = re.compile(r"^(={2,6})[ \t]*(.*?)[ \t]*\1[ \t]*$", re.MULTILINE)
    headings = list(pattern.finditer(text))
    return [
        {
            "title": heading.group(2), "level": len(heading.group(1)),
            "start": heading.start(),
            "end": headings[index + 1].start() if index + 1 < len(headings) else len(text),
        }
        for index, heading in enumerate(headings)
    ]


def load_documents(raw_dir, expected_count=15):
    """Read the manifest and documents, rejecting incomplete/ambiguous input."""
    raw_dir = Path(raw_dir).resolve()
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("documents"), list):
        raise ValueError("Le manifeste doit contenir une liste 'documents'.")
    records = manifest["documents"]
    if len(records) != expected_count or manifest.get("errors"):
        raise ValueError(f"Corpus incomplet : {expected_count} documents sans erreur attendus.")
    documents, ids, filenames = [], set(), set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Entrée du manifeste invalide.")
        identifier, filename = record.get("id"), record.get("file")
        if not isinstance(identifier, (str, int)) or isinstance(identifier, bool):
            raise ValueError("ID manquant ou invalide.")
        if not isinstance(filename, str):
            raise ValueError("Nom de fichier manquant.")
        path = (raw_dir / filename).resolve()
        if path.parent != raw_dir or path.suffix.lower() != ".txt":
            raise ValueError(f"Chemin TXT hors du dossier brut ou invalide : {filename}")
        if identifier in ids or path.name in filenames:
            raise ValueError("IDs ou fichiers dupliqués dans le manifeste.")
        text = path.read_bytes().decode("utf-8")
        if not text.strip():
            raise ValueError(f"Document brut vide : {filename}")
        ids.add(identifier)
        filenames.add(path.name)
        documents.append({"metadata": deepcopy(record), "raw_text": text})
    actual_files = {path.name for path in raw_dir.glob("*.txt")}
    if actual_files != filenames:
        raise ValueError("Les TXT présents ne correspondent pas exactement au manifeste.")
    return manifest, documents


def prepare_corpus(raw_dir, expected_count=15):
    manifest, loaded = load_documents(raw_dir, expected_count)
    documents = []
    for loaded_document in loaded:
        metadata = loaded_document["metadata"]
        raw_text = loaded_document["raw_text"]
        text = clean_text(raw_text)
        if not text:
            raise ValueError(f"Document vide après nettoyage : {metadata['file']}")
        documents.append({
            "metadata": metadata,
            "text": text,
            "detected_sections": extract_sections(text),
            "statistics": {"before": text_statistics(raw_text), "after": text_statistics(text)},
        })
    totals = {
        stage: {
            key: sum(document["statistics"][stage][key] for document in documents)
            for key in ("characters", "bytes_utf8", "words", "paragraphs")
        }
        for stage in ("before", "after")
    }
    return {
        "manifest_metadata": {key: deepcopy(value) for key, value in manifest.items() if key != "documents"},
        "preprocessing": {
            "unicode_normalization": "NFC",
            "word_count_definition": "whitespace-delimited units",
            "section_offsets": "cleaned text character offsets; end exclusive; until next heading",
            "stop_words_removed": False, "stemming": False, "lemmatization": False,
        },
        "document_count": len(documents), "statistics": totals, "documents": documents,
    }


def save_corpus(corpus, output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(corpus, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "corpus.json")
    arguments = parser.parse_args()
    try:
        raw_dir = arguments.raw_dir.resolve()
        output = arguments.output.resolve()
        if output.is_relative_to(raw_dir):
            raise ValueError("La sortie ne doit pas se trouver dans data/raw.")
        corpus = prepare_corpus(raw_dir)
        save_corpus(corpus, output)
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved != corpus:
            raise ValueError("La vérification du JSON sauvegardé a échoué.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")
    print(f"Corpus vérifié : {corpus['document_count']} documents non vides.")
    for document in corpus["documents"]:
        metadata = document["metadata"]
        before = document["statistics"]["before"]["bytes_utf8"]
        after = document["statistics"]["after"]["bytes_utf8"]
        print(f"{metadata['file']} : {before} -> {after} octets UTF-8")
    print(f"Sauvegarde : {output}")


if __name__ == "__main__":
    main()
