"""
Central configuration for Nyaya-Sutra.
Reads from environment variables (.env for local dev, Databricks env for prod).

Medallion Architecture
  bronze  – raw ingested data (scraped JSON → Delta)
  silver  – cleaned & chunked sections (Delta)
  gold    – embeddings + vector index (Delta + ChromaDB/FAISS)

All inference is CPU-only locally; on Databricks uses cluster resources.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Environment: "local" | "databricks"
# ---------------------------------------------------------------------------
ENV = os.getenv("NYAYA_ENV", "local")

# ---------------------------------------------------------------------------
# Paths (local)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Raw scraped files (pre-medallion, still used by scraper)
BRONZE_LAWS_DIR = DATA_DIR / "bronze" / "laws"

# ---------------------------------------------------------------------------
# Medallion layer paths — Delta tables
#   Local:  data/{bronze,silver,gold}/delta/...
#   Databricks: /dbfs/nyaya/{bronze,silver,gold}/...  or catalog.schema.table
# ---------------------------------------------------------------------------
_LOCAL_BRONZE = str(DATA_DIR / "bronze" / "delta" / "laws_raw")
_LOCAL_SILVER = str(DATA_DIR / "silver" / "delta" / "law_chunks")
_LOCAL_GOLD_EMB = str(DATA_DIR / "gold" / "delta" / "law_embeddings")

BRONZE_DELTA_PATH = os.getenv("BRONZE_DELTA_PATH", _LOCAL_BRONZE)
SILVER_DELTA_PATH = os.getenv("SILVER_DELTA_PATH", _LOCAL_SILVER)
GOLD_DELTA_PATH = os.getenv("GOLD_DELTA_PATH", _LOCAL_GOLD_EMB)

# Legacy gold dir (for ChromaDB / FAISS)
GOLD_DIR = DATA_DIR / "gold"
FAISS_DIR = GOLD_DIR / "faiss"

# ---------------------------------------------------------------------------
# Per-act FAISS index directories (used when VECTOR_DB=faiss)
# ---------------------------------------------------------------------------
FAISS_BNS_DIR = FAISS_DIR / "bns"
FAISS_BNSS_DIR = FAISS_DIR / "bnss"
FAISS_BSA_DIR = FAISS_DIR / "bsa"

# ---------------------------------------------------------------------------
# Vector DB provider:  "chroma_local" | "chroma_remote" | "faiss" | "databricks_vs"
# ---------------------------------------------------------------------------
VECTOR_DB = os.getenv("VECTOR_DB", "chroma_local")

# ChromaDB local (persistent on-disk database)
CHROMA_LOCAL_DIR = os.getenv("CHROMA_LOCAL_DIR", str(GOLD_DIR / "chromadb"))

# ChromaDB remote (client-server over HTTP)
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_AUTH_TOKEN = os.getenv("CHROMA_AUTH_TOKEN", "")   # optional token auth
CHROMA_SSL = os.getenv("CHROMA_SSL", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Acts registry – each act has data dir, FAISS dir, and description
# ---------------------------------------------------------------------------
ACTS = {
    "BNS": {
        "name": "Bharatiya Nyaya Sanhita, 2023",
        "data_dir": BRONZE_LAWS_DIR / "BNS",
        "faiss_dir": FAISS_BNS_DIR,
        "description": "Indian Penal Code replacement – criminal offences and punishments",
    },
    "BNSS": {
        "name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "data_dir": BRONZE_LAWS_DIR / "BNSS",
        "faiss_dir": FAISS_BNSS_DIR,
        "description": "CrPC replacement – criminal procedure, arrest, bail, trial",
    },
    "BSA": {
        "name": "Bharatiya Sakshya Adhiniyam, 2023",
        "data_dir": BRONZE_LAWS_DIR / "BSA",
        "faiss_dir": FAISS_BSA_DIR,
        "description": "Indian Evidence Act replacement – admissibility, proof, witnesses",
    },
}

# ---------------------------------------------------------------------------
# LLM provider:  "openai" | "local"
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")

# OpenAI settings (primary)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")  # for Azure / proxies

# Local LLM settings (fallback, CPU-only GGUF via llama-cpp-python)
LOCAL_LLM_PATH = os.getenv("LOCAL_LLM_PATH", "")

# ---------------------------------------------------------------------------
# Embedding provider:  "openai" | "huggingface"
# ---------------------------------------------------------------------------
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai")

# OpenAI embedding settings
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# HuggingFace local embedding (CPU-only, needs HF_TOKEN for gated models)
HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Legacy alias (used in some imports)
EMBEDDING_MODEL_NAME = HF_EMBEDDING_MODEL

# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "5"))

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# ---------------------------------------------------------------------------
# Databricks (for cloud deployment)
# ---------------------------------------------------------------------------
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
DATABRICKS_CLUSTER_ID = os.getenv("DATABRICKS_CLUSTER_ID", "")

# Unity Catalog (Databricks paid tiers — leave blank for Community Edition)
DATABRICKS_CATALOG = os.getenv("DATABRICKS_CATALOG", "")
DATABRICKS_SCHEMA = os.getenv("DATABRICKS_SCHEMA", "")

# ---------------------------------------------------------------------------
# Databricks Vector Search (used when VECTOR_DB=databricks_vs)
# ---------------------------------------------------------------------------
VS_ENDPOINT_NAME = os.getenv("VS_ENDPOINT_NAME", "nyaya_vs_endpoint")
VS_INDEX_NAME = os.getenv("VS_INDEX_NAME", "")  # e.g. main.nyaya.gold_vs_index

# Gold table in Unity Catalog that Vector Search syncs from
# Format: catalog.schema.table  e.g. main.nyaya.gold_law_embeddings
VS_SOURCE_TABLE = os.getenv("VS_SOURCE_TABLE", "")

# Embedding dimension (must match your embedding model)
VS_EMBEDDING_DIM = int(os.getenv("VS_EMBEDDING_DIM", "1536"))

# MLflow tracking
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "/nyaya-sutra")
