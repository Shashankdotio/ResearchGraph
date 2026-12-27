"""Create the curated shortlist from the local OpenAlex discovery catalog."""

import json
from pathlib import Path

from app.services.curated_corpus import build_curated_corpus


BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_ROOT / "data" / "discovery"
INPUT_PATH = DATA_DIR / "corpus_catalog.json"
OUTPUT_PATH = DATA_DIR / "curated_corpus.json"


def main() -> None:
    if not INPUT_PATH.exists():
        raise SystemExit(
            f"Discovery catalog not found: {INPUT_PATH}\n"
            "Run scripts.run_corpus_discovery first."
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        discovered_records = json.load(file)

    if not isinstance(discovered_records, list):
        raise SystemExit("Discovery catalog must contain a JSON array.")

    curated = build_curated_corpus(discovered_records)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(curated, file, indent=2, ensure_ascii=False)

    print("ResearchGraph curated corpus")
    print("----------------------------")
    print(f"Discovered records: {len(discovered_records)}")
    print(f"Shortlisted papers: {len(curated['papers'])}")
    print(f"Output: {OUTPUT_PATH}")
    print("Source verification: pending for all papers")
    print("Rights review: pending for all papers")
    print("PDF downloads: none")
    print("Redistribution approvals: none")


if __name__ == "__main__":
    main()
