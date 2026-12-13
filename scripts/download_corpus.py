"""Download the exercise 1 corpus using only the Python standard library.

Run from any directory: python scripts/download_corpus.py
Optional: --contact <email-or-project-URL> to add contact details to User-Agent.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API = "https://fr.wikipedia.org/w/api.php"
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "raw"
TITLES = (
    "Intelligence artificielle",
    "Apprentissage automatique",
    "Apprentissage supervisé",
    "Apprentissage non supervisé",
    "Régression linéaire",
    "Régression logistique",
    "Méthode des k plus proches voisins",
    "Arbre de décision",
    "Forêt aléatoire",
    "Machine à vecteurs de support",
    "K-means",
    "Apprentissage profond",
    "Réseau de neurones artificiels",
    "Apprentissage par renforcement",
    "Traitement automatique du langage naturel",
)


def api_request(parameters, user_agent):
    """Request JSON, retrying only temporary API/network failures."""
    parameters = {
        "format": "json", "formatversion": 2, "maxlag": 5, **parameters
    }
    request = Request(
        API + "?" + urlencode(parameters),
        headers={"User-Agent": user_agent, "Accept": "application/json"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                payload = json.load(response)
            if "error" in payload:
                error = payload["error"]
                if error.get("code") == "maxlag" and attempt < 2:
                    time.sleep(5)
                    continue
                raise ValueError(f"MediaWiki: {error}")
            if payload.get("warnings"):
                raise ValueError(f"MediaWiki warnings: {payload['warnings']}")
            return payload
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            # Respect Retry-After without silently starting a long wait.
            retry_after = error.headers.get("Retry-After", "5")
            if not retry_after.isdigit() or int(retry_after) > 30:
                raise
            time.sleep(max(1, int(retry_after)))
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("API request exhausted its retries")


def write_atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def filename(number, title):
    ascii_title = unicodedata.normalize("NFKD", title).encode(
        "ascii", "ignore"
    ).decode("ascii")
    slug = "_".join("".join(
        character.lower() if character.isalnum() else " "
        for character in ascii_title
    ).split())
    return f"{number:02d}_{slug}.txt"


def download_article(title, number, user_agent, license_info):
    payload = api_request({
        "action": "query", "titles": title, "redirects": 1,
        "prop": "extracts|info|revisions|pageprops", "inprop": "url",
        "explaintext": 1, "exsectionformat": "wiki", "exlimit": 1,
        "rvprop": "ids|timestamp", "rvlimit": 1,
        "ppprop": "disambiguation",
    }, user_agent)
    query = payload["query"]
    pages = query.get("pages", [])
    if len(pages) != 1:
        raise ValueError("Expected exactly one resolved article")
    page = pages[0]
    if "missing" in page or "invalid" in page or page.get("ns") != 0:
        raise ValueError(f"Missing or invalid article: {title}")
    if "disambiguation" in page.get("pageprops", {}):
        raise ValueError(f"Disambiguation page: {page['title']}")
    extract = page.get("extract", "")
    if not extract.strip():
        raise ValueError(f"Empty article extract: {page['title']}")
    revisions = page.get("revisions", [])
    if len(revisions) != 1 or revisions[0]["revid"] != page["lastrevid"]:
        raise ValueError("Could not establish the current revision")
    revision = revisions[0]
    # TextExtracts supplies plain text, paragraph breaks, and wiki-style headings.
    # No sentence splitting, normalization, preprocessing, or chunking is applied.
    content = page["title"] + "\n\n" + extract + "\n"
    name = filename(number, title)
    oldid_url = f"https://fr.wikipedia.org/w/index.php?oldid={revision['revid']}"
    history_url = (
        f"https://fr.wikipedia.org/w/index.php?curid={page['pageid']}&action=history"
    )
    record = {
        "id": page["pageid"], "file": name, "title": page["title"],
        "requested_title": title, "url": page["fullurl"],
        "revision": {
            "id": revision["revid"], "timestamp": revision["timestamp"],
            "url": oldid_url,
        },
        "license": license_info,
        "attribution": {
            "text": f"{page['title']} — contributeurs de Wikipédia en français",
            "authors_url": history_url, "source_url": oldid_url,
        },
        "redirects": query.get("redirects", []),
        "normalizations": query.get("normalized", []),
        "size_bytes": len(content.encode("utf-8")),
    }
    return record, content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact", default=os.environ.get("WIKIMEDIA_CONTACT", ""))
    arguments = parser.parse_args()
    user_agent = (
        "RagRetrievalBenchmark/1.0 (academic corpus collection; "
        "Master 2 ISI FSSM; Alaoui Youssef"
        + (f"; {arguments.contact}" if arguments.contact else "") + ")"
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, failures, seen_ids = [], [], set()
    try:
        site = api_request({
            "action": "query", "meta": "siteinfo", "siprop": "rightsinfo"
        }, user_agent)
        rights = site["query"]["rightsinfo"]
        license_info = {"name": rights["text"], "url": rights["url"]}
        if not all(license_info.values()):
            raise ValueError("Missing license information")
    except (OSError, ValueError, KeyError) as error:
        print(f"BLOCAGE API/réseau ou métadonnées de licence : {error}", file=sys.stderr)
        return 1

    for number, title in enumerate(TITLES, 1):
        try:
            record, content = download_article(title, number, user_agent, license_info)
            if record["id"] in seen_ids:
                raise ValueError("Duplicate article after redirect resolution")
            write_atomic(OUTPUT / record["file"], content)
            seen_ids.add(record["id"])
            records.append(record)
            print(f"OK {record['file']}: {record['size_bytes']} octets")
            for redirect in record["redirects"]:
                print(f"  Redirection : {redirect['from']} -> {redirect['to']}")
        except (OSError, ValueError, KeyError) as error:
            failures.append({"requested_title": title, "error": str(error)})
            print(f"ÉCHEC {title}: {error}", file=sys.stderr)
        time.sleep(1)

    manifest = {
        "source": API, "expected_documents": len(TITLES),
        "downloaded_documents": len(records), "documents": records,
        "errors": failures,
    }
    write_atomic(OUTPUT / "manifest.json", json.dumps(
        manifest, ensure_ascii=False, indent=2
    ) + "\n")
    files = sorted(OUTPUT.glob("*.txt"))
    empty = [path.name for path in files if not path.read_text(encoding="utf-8").strip()]
    expected = {record["file"] for record in records}
    unexpected = [path.name for path in files if path.name not in expected]
    valid = all(
        (OUTPUT / record["file"]).stat().st_size == record["size_bytes"]
        for record in records
    )
    print(f"Vérification : {len(records)}/{len(TITLES)} documents téléchargés ; "
          f"{len(files)} TXT présents ; {len(empty)} fichier(s) vide(s) ; "
          f"{sum(path.stat().st_size for path in files)} octets au total.")
    if unexpected:
        print(f"TXT hors manifeste : {unexpected}", file=sys.stderr)
    return 0 if (len(records) == len(TITLES) and not empty
                 and not unexpected and valid) else 1


if __name__ == "__main__":
    sys.exit(main())
