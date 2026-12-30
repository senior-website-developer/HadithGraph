import os
import sys
import torch
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "pakistan")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

MODEL_NAME = "BAAI/bge-m3"
TOP_K = 5

QUERY = """
CALL db.index.vector.queryNodes('translation_embedding_idx', $top_k, $query_embedding)
YIELD node AS t, score
MATCH (b:Book)-[:CONTAINS]->(h:Hadith)-[:HAS_TRANSLATION]->(t)
OPTIONAL MATCH (h)-[:HAS_TRANSLATION]->(ar:Translation {language: 'Arabic'})
OPTIONAL MATCH (h)-[:HAS_TRANSLATION]->(ur:Translation {language: 'Urdu'})
RETURN b.name AS book,
       h.hadithnumber AS hadithnumber,
       t.language AS matched_language,
       round(score, 4) AS score,
       left(t.text, 280) AS matched_text,
       left(ar.text, 280) AS arabic_text,
       left(ur.text, 280) AS urdu_text
ORDER BY score DESC
"""


def main() -> None:
  question = " ".join(sys.argv[1:]).strip()
  if not question:
    question = input("Enter search query: ").strip()

  device = "cuda" if torch.cuda.is_available() else "cpu"
  model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
  query_vec = model.encode(question, normalize_embeddings=True).tolist()

  driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
  try:
    with driver.session(database=NEO4J_DATABASE) as session:
      rows = session.run(QUERY, top_k=TOP_K, query_embedding=query_vec).data()
  finally:
    driver.close()

  if not rows:
    print("No results found. Make sure embed_translations_neo4j.py has embedded at least one batch.")
    return

  for i, r in enumerate(rows, 1):
    print(f"\n{'=' * 70}")
    print(f"{i}. [{r['score']}] {r['book']} #{r['hadithnumber']} (matched: {r['matched_language']})")
    print(f"   EN : {r['matched_text']}")
    if r["arabic_text"]:
      print(f"   AR : {r['arabic_text']}")
    if r["urdu_text"]:
      print(f"   UR : {r['urdu_text']}")


if __name__ == "__main__":
  main()  