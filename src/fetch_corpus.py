import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from tqdm import tqdm

ARXIV_API = "http://export.arxiv.org/api/query"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "corpus.json"
TARGET = 300
BATCH_SIZE = 100

QUERIES = [
    '(ti:football OR ti:soccer) AND (all:analytics OR all:prediction OR all:performance)',
    '(ti:football OR ti:soccer) AND (all:"machine learning" OR all:"deep learning")',
    '(ti:football OR ti:soccer) AND (all:tracking OR all:tactics OR all:"player detection")',
    '(all:football OR all:soccer) AND all:"sports science"',
    '(all:football OR all:soccer) AND (all:"pass success" OR all:"expected goals" OR all:xG)',
    '(all:football OR all:soccer) AND (all:injury OR all:"physical performance" OR all:biomechanics)',
]

NS = {
    "atom": "http://www.w3.org/2005/Atom",
}


def fetch_batch(query: str, start: int, max_results: int) -> str:
    params = {
        "search_query": f"all:{query}",
        "start": start,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    resp = requests.get(ARXIV_API, params=params, timeout=30)
    resp.raise_for_status()
    return resp.text


def parse_entries(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    docs = []
    for entry in root.findall("atom:entry", NS):
        raw_id = entry.find("atom:id", NS).text
        arxiv_id = raw_id.split("/abs/")[-1].strip()
        title = entry.find("atom:title", NS).text or ""
        title = " ".join(title.split())
        abstract = entry.find("atom:summary", NS).text or ""
        abstract = " ".join(abstract.split())
        authors = [
            a.find("atom:name", NS).text
            for a in entry.findall("atom:author", NS)
            if a.find("atom:name", NS) is not None
        ]
        published = entry.find("atom:published", NS).text or "0000"
        year = int(published[:4])
        docs.append({
            "id": arxiv_id,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
        })
    return docs


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    corpus: list[dict] = []

    pbar = tqdm(total=TARGET, desc="Fetching abstracts", unit="doc")

    for query in QUERIES:
        if len(corpus) >= TARGET:
            break

        start = 0
        print(f"\nQuery: '{query}'")

        while len(corpus) < TARGET:
            remaining = TARGET - len(corpus)
            batch_size = min(BATCH_SIZE, remaining + 20)

            try:
                xml_text = fetch_batch(query, start, batch_size)
            except requests.RequestException as e:
                print(f"  Request failed: {e}. Skipping to next query.")
                break

            entries = parse_entries(xml_text)
            if not entries:
                break

            added = 0
            for doc in entries:
                if doc["id"] not in seen_ids and doc["abstract"]:
                    seen_ids.add(doc["id"])
                    corpus.append(doc)
                    pbar.update(1)
                    added += 1
                    if len(corpus) >= TARGET:
                        break

            print(f"  start={start}, fetched={len(entries)}, new={added}, total={len(corpus)}")

            if len(entries) < batch_size:
                break

            start += batch_size
            time.sleep(3)  # arXiv asks for 3s between requests

    pbar.close()

    corpus = corpus[:TARGET]
    OUTPUT_PATH.write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(corpus)} documents to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
