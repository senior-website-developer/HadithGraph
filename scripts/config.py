"""Shared paths, environment settings, and Neo4j connection helpers."""

from __future__ import annotations

import os
from pathlib import Path

from neo4j import Driver, GraphDatabase

WORKSPACE_DIR = Path(os.getenv("HADITHGRAPH_HOME", r"D:\HadithGraph"))
SCRIPTS_DIR = Path(__file__).resolve().parent
RAW_PDFS_DIR = WORKSPACE_DIR / "raw_pdfs"
IMAGES_DIR = WORKSPACE_DIR / "extracted_images"
OCR_TEXT_DIR = WORKSPACE_DIR / "ocr_text"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
SCHEMA_PATH = SCRIPTS_DIR / "schema.cypher"

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "pakistan")

TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

NLLB_MODEL_NAME = os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M")
BGE_MODEL_NAME = os.getenv("BGE_MODEL_NAME", "BAAI/bge-m3")
EMBEDDING_DIMS = int(os.getenv("BGE_EMBEDDING_DIMS", "1024"))

# Years of age at which direct audition (sama') is treated as historically plausible.
MIN_HEARING_AGE = int(os.getenv("HADITHGRAPH_MIN_HEARING_AGE", "15"))


def neo4j_driver(connection_timeout: float = 5.0, **kwargs) -> Driver:
    """Open a Neo4j driver using the configured URI and credentials."""
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        connection_timeout=connection_timeout,
        **kwargs,
    )


def ensure_directories() -> None:
    """Create workspace data directories if they do not exist."""
    for path in (RAW_PDFS_DIR, IMAGES_DIR, OCR_TEXT_DIR, DATASETS_DIR):
        path.mkdir(parents=True, exist_ok=True)
