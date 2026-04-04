"""
Central configuration for Nyaya-Sutra.
Reads from environment variables (.env for local dev, Databricks App env for prod).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Model weights
PARAM1_MODEL_PATH = os.getenv("PARAM1_MODEL_PATH", str(PROJECT_ROOT / "models/weights/param1-2.9b-q8_0.gguf"))
AIRAVATA_MODEL_PATH = os.getenv("AIRAVATA_MODEL_PATH", str(PROJECT_ROOT / "models/weights/airavata-q8_0.gguf"))
INDICTRANS2_MODEL_PATH = os.getenv("INDICTRANS2_MODEL_PATH", str(PROJECT_ROOT / "models/weights/indictrans2-en-indic-1B-ct2"))

# FAISS indexes
FAISS_LEGAL_INDEX_PATH = os.getenv("FAISS_LEGAL_INDEX_PATH", str(PROJECT_ROOT / "data/gold/faiss/legal.index"))
FAISS_SCHEME_INDEX_PATH = os.getenv("FAISS_SCHEME_INDEX_PATH", str(PROJECT_ROOT / "data/gold/faiss/scheme.index"))

# ---------------------------------------------------------------------------
# Databricks
# ---------------------------------------------------------------------------
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
DATABRICKS_CLUSTER_ID = os.getenv("DATABRICKS_CLUSTER_ID", "")

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "/nyaya-sutra/evaluation")

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "2048"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "512"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "5"))

# ---------------------------------------------------------------------------
# Delta table names (Unity Catalog / Hive metastore)
# ---------------------------------------------------------------------------
CATALOG = os.getenv("UNITY_CATALOG", "nyaya_sutra")
BRONZE_SCHEMA = f"{CATALOG}.bronze"
SILVER_SCHEMA = f"{CATALOG}.silver"
GOLD_SCHEMA = f"{CATALOG}.gold"

TABLE_LAWS_RAW = f"{BRONZE_SCHEMA}.laws_raw"
TABLE_SCHEMES_RAW = f"{BRONZE_SCHEMA}.schemes_raw"
TABLE_IPC_BNS_RAW = f"{BRONZE_SCHEMA}.ipc_bns_raw"

TABLE_LAW_SECTIONS = f"{SILVER_SCHEMA}.law_sections"
TABLE_SCHEMES_CURATED = f"{SILVER_SCHEMA}.schemes_curated"
TABLE_IPC_BNS_MAP = f"{SILVER_SCHEMA}.ipc_bns_map"
TABLE_LEGAL_AID_RULES = f"{SILVER_SCHEMA}.legal_aid_rules"
TABLE_BB_LEGAL_QUESTIONS = f"{SILVER_SCHEMA}.bb_legal_questions"

TABLE_LAW_CHUNKS = f"{GOLD_SCHEMA}.law_chunks"
TABLE_LAW_CHUNKS_EMBEDDED = f"{GOLD_SCHEMA}.law_chunks_embedded"
