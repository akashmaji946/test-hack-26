"""
Build all vector DB indexes.

Two modes:
  python build_indexes.py                  # legacy: JSON → chunk → embed → vector DB
  python build_indexes.py --medallion      # medallion: Bronze → Silver → Gold Delta + vector DB

Respects VECTOR_DB in .env:
  chroma_local  → persistent ChromaDB on disk (default)
  chroma_remote → ChromaDB client→server
  faiss         → FAISS flat files
"""

import argparse
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from core.config import ACTS, VECTOR_DB
from rag.vector_db import get_db_info


def run_legacy():
    """Legacy mode: JSON files → chunk → embed → vector DB directly."""
    from rag.chunker import chunk_act
    from rag.retriever import build_index, save_index

    print(f"Vector DB backend: {VECTOR_DB}")
    print(f"DB info: {get_db_info()}\n")

    for act_code, info in ACTS.items():
        data_dir = info["data_dir"]
        if not data_dir.exists():
            print(f"⚠  Skipping {act_code}: data dir not found at {data_dir}")
            continue

        print(f"\n{'='*60}")
        print(f"Building index for {act_code} ({info['name']})")
        print(f"  Backend: {VECTOR_DB}")
        print(f"{'='*60}")

        chunks = chunk_act(act_code)
        if not chunks:
            print(f"⚠  No chunks produced for {act_code}, skipping")
            continue

        build_index(chunks, act_code)
        save_index(act_code)
        print(f"✓  {act_code}: {len(chunks)} chunks indexed")

    print(f"\n✅ All indexes built ({VECTOR_DB}).")
    print(f"DB info: {get_db_info()}")


def run_medallion():
    """Medallion mode: Bronze → Silver → Gold Delta + vector DB."""
    from pipelines.run_all import run_bronze, run_silver, run_gold
    run_bronze()
    run_silver()
    run_gold()
    print(f"\n✅ Medallion pipeline complete ({VECTOR_DB}).")
    print(f"DB info: {get_db_info()}")


def main():
    parser = argparse.ArgumentParser(description="Build Nyaya-Sutra indexes")
    parser.add_argument("--medallion", action="store_true",
                        help="Use medallion pipeline (Bronze → Silver → Gold Delta)")
    args = parser.parse_args()

    if args.medallion:
        run_medallion()
    else:
        run_legacy()


if __name__ == "__main__":
    main()
