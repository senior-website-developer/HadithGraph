import json
import os
from pathlib import Path
from neo4j import GraphDatabase

CLEAN_DIR = Path(__file__).resolve().parent.parent / "hadith_clean"
IN_FILE = CLEAN_DIR / "hadith_parallel.jsonl"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

BATCH_SIZE = 1000

CONSTRAINTS = [
    "CREATE CONSTRAINT book_key IF NOT EXISTS FOR (b:Book) REQUIRE b.key IS UNIQUE",
    "CREATE CONSTRAINT hadith_id IF NOT EXISTS FOR (h:Hadith) REQUIRE h.id IS UNIQUE",
    "CREATE CONSTRAINT translation_id IF NOT EXISTS FOR (t:Translation) REQUIRE t.id IS UNIQUE",
    "CREATE CONSTRAINT grade_id IF NOT EXISTS FOR (g:Grade) REQUIRE g.id IS UNIQUE",
]

UPSERT_QUERY = """
UNWIND $batch AS row
MERGE (b:Book {key: row.book_key})
SET b.name = row.book_name

MERGE (h:Hadith {id: row.id})
SET h.hadithnumber = row.hadithnumber,
    h.arabicnumber = row.arabicnumber,
    h.ref_book = row.ref_book,
    h.ref_hadith = row.ref_hadith,
    h.section_name = row.section_name

MERGE (b)-[:CONTAINS]->(h)

FOREACH (t IN row.translations_list |
  MERGE (tr:Translation {id: t.id})
  SET tr.language = t.language,
      tr.text = t.text
  MERGE (h)-[:HAS_TRANSLATION]->(tr)
)

FOREACH (g IN row.grades_list |
  MERGE (gr:Grade {id: g.id})
  SET gr.grader = g.name,
      gr.grade = g.grade
  MERGE (h)-[:HAS_GRADE]->(gr)
)
"""


def to_payload(rec: dict) -> dict:
  hid = rec["id"]
  return {
      "id": hid,
      "book_key": rec["book_key"],
      "book_name": rec["book_name"],
      "hadithnumber": rec["hadithnumber"],
      "arabicnumber": rec["arabicnumber"],
      "ref_book": rec["ref_book"],
      "ref_hadith": rec["ref_hadith"],
      "section_name": rec["section_name"],
      "translations_list": [
          {"id": f"{hid}:{lang}", "language": lang, "text": text}
          for lang, text in rec["translations"].items()
      ],
      "grades_list": [
          {
              "id": f"{g['name']}|{g['grade']}",
              "name": g["name"],
              "grade": g["grade"],
          }
          for g in rec["grades"]
      ],
  }


def main() -> None:
  driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
  total = 0

  try:
    with driver.session(database=NEO4J_DATABASE) as session:
      for cypher in CONSTRAINTS:
        session.run(cypher)

      batch = []
      with IN_FILE.open("r", encoding="utf-8") as f:
        for line in f:
          batch.append(to_payload(json.loads(line)))
          if len(batch) >= BATCH_SIZE:
            session.run(UPSERT_QUERY, batch=batch)
            total += len(batch)
            print(f"Loaded {total} hadiths...")
            batch.clear()

      if batch:
        session.run(UPSERT_QUERY, batch=batch)
        total += len(batch)

    print(f"Done. Total canonical hadiths loaded: {total}")
  finally:
    driver.close()


if __name__ == "__main__":
  main()