import os
import torch
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# Set to "English", "Arabic", "Urdu", or None (to embed all languages)
TARGET_LANGUAGE = os.getenv("TARGET_LANGUAGE", "English")
FETCH_BATCH_SIZE = 256
ENCODE_BATCH_SIZE = 32  # Lower to 8 or 16 if running on CPU or limited VRAM

CREATE_INDEX_QUERY = f"""
CREATE VECTOR INDEX translation_embedding_idx IF NOT EXISTS
FOR (t:Translation)
ON (t.embedding)
OPTIONS {{
  indexConfig: {{
    `vector.dimensions`: {EMBEDDING_DIM},
    `vector.similarity_function`: 'cosine'
  }}
}}
"""

FETCH_QUERY = """
MATCH (t:Translation)
WHERE t.embedding IS NULL
  AND ($lang IS NULL OR t.language = $lang)
RETURN t.id AS id, t.text AS text
LIMIT $limit
"""

UPDATE_QUERY = """
UNWIND $batch AS row
MATCH (t:Translation {id: row.id})
SET t.embedding = row.embedding,
    t.embedding_model = $model_name
"""


def main() -> None:
  device = "cuda" if torch.cuda.is_available() else "cpu"
  print(f"Loading {MODEL_NAME} on {device}...")
  model = SentenceTransformer(MODEL_NAME, device=device)

  driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
  total = 0

  try:
    with driver.session(database=NEO4J_DATABASE) as session:
      session.run(CREATE_INDEX_QUERY)
      lang_param = None if not TARGET_LANGUAGE or TARGET_LANGUAGE.lower() == "all" else TARGET_LANGUAGE
      print(f"Embedding language: {lang_param or 'ALL'}")

      while True:
        records = session.run(
            FETCH_QUERY,
            lang=lang_param,
            limit=FETCH_BATCH_SIZE,
        ).data()

        if not records:
          break

        ids = [r["id"] for r in records]
        texts = [r["text"] for r in records]

        embeddings = model.encode(
            texts,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        payload = [
            {"id": tid, "embedding": emb.tolist()}
            for tid, emb in zip(ids, embeddings)
        ]

        session.run(UPDATE_QUERY, batch=payload, model_name=MODEL_NAME)
        total += len(payload)
        print(f"Embedded {total} translations...")

    print(f"Done. Total embedded in this run: {total}")
  finally:
    driver.close()


if __name__ == "__main__":
  main()