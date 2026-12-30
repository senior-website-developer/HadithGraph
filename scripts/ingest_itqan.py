import json
from pathlib import Path
from neo4j import GraphDatabase

DATA_DIR = Path(r"D:\HadithGraph\hadith\app\data")
NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = ("neo4j", "your_password_here")  # update with your password
BATCH_SIZE = 1000


def chunked(items, size=BATCH_SIZE):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def setup_constraints(driver):
    queries = [
        "CREATE CONSTRAINT book_id IF NOT EXISTS FOR (b:Book) REQUIRE b.id IS UNIQUE",
        "CREATE CONSTRAINT hadith_id IF NOT EXISTS FOR (h:Hadith) REQUIRE h.id IS UNIQUE",
        "CREATE CONSTRAINT rawi_id IF NOT EXISTS FOR (r:Rawi) REQUIRE r.id IS UNIQUE",
    ]
    with driver.session() as session:
        for q in queries:
            session.run(q)


def ingest_books(driver):
    data = json.loads((DATA_DIR / "books.json").read_text(encoding="utf-8"))
    rows = []

    for tradition, categories in data.items():  # 'sunni', 'shia'
        if not isinstance(categories, dict):
            continue
        for category, book_list in categories.items():
            if not isinstance(book_list, list):
                continue
            for b in book_list:
                if not isinstance(b, dict) or not b.get("id"):
                    continue
                rows.append({
                    "id": str(b["id"]),
                    "name_en": b.get("name_en", ""),
                    "name_ar": b.get("name_ar", ""),
                    "author": b.get("author", ""),
                    "died": b.get("died"),
                    "graded": bool(b.get("graded", False)),
                    "tradition": tradition,
                    "category": category,
                })

    cypher = """
    UNWIND $rows AS row
    MERGE (b:Book {id: row.id})
    SET b.name_en = row.name_en,
        b.name_ar = row.name_ar,
        b.author = row.author,
        b.died = row.died,
        b.graded = row.graded,
        b.tradition = row.tradition,
        b.category = row.category
    """
    with driver.session() as session:
        for batch in chunked(rows):
            session.run(cypher, rows=batch)
    print(f"Loaded {len(rows)} :Book nodes.")


def ingest_narrators_and_profiles(driver):
    grades_data = json.loads((DATA_DIR / "narrator_grades.json").read_text(encoding="utf-8"))
    profiles = grades_data.get("narrator_profiles", {})

    rows = []
    for key, p in profiles.items():
        if not isinstance(p, dict):
            continue
        rows.append({
            "id": key,
            "name_en": p.get("name_en", key),
            "name_ar": p.get("name_ar", ""),
            "total": p.get("total", 0),
            "grade_en": p.get("grade_en", "unknown"),
            "grade_ar": p.get("grade_ar", ""),
            "color": p.get("color", ""),
            "places": str(p.get("places", "")),
            "birth": str(p.get("birth", "")),
            "death": str(p.get("death", "")),
        })

    cypher = """
    UNWIND $rows AS row
    MERGE (r:Rawi {id: row.id})
    SET r.name_en = row.name_en,
        r.name_ar = row.name_ar,
        r.total_hadiths = row.total,
        r.grade_en = row.grade_en,
        r.grade_ar = row.grade_ar,
        r.color = row.color,
        r.places = row.places,
        r.birth = row.birth,
        r.death = row.death
    """
    with driver.session() as session:
        for batch in chunked(rows):
            session.run(cypher, rows=batch)
    print(f"Loaded {len(rows)} :Rawi nodes from narrator_grades.json.")


def ingest_sunni_hadiths(driver):
    sunni_dir = DATA_DIR / "sunni"
    hadith_rows = []

    for book_dir in sorted(p for p in sunni_dir.iterdir() if p.is_dir()):
        book_id = book_dir.name
        for json_file in sorted(book_dir.glob("*.json")):
            if json_file.name == "index.json":
                continue

            data = json.loads(json_file.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                continue

            chapter = json_file.stem
            for h in data:
                if not isinstance(h, dict):
                    continue
                h_num = str(h.get("idInBook") or h.get("id") or "")
                # Include chapter in id because idInBook resets per chapter file
                unique_id = f"{book_id}:{chapter}:{h_num}"

                eng = h.get("english", {})
                if isinstance(eng, dict):
                    narrator_en = eng.get("narrator", "")
                    text_en = eng.get("text", "")
                else:
                    narrator_en = ""
                    text_en = str(eng)

                hadith_rows.append({
                    "id": unique_id,
                    "book_id": book_id,
                    "chapter": chapter,
                    "number": h_num,
                    "text_ar": h.get("arabic", ""),
                    "narrator_en": narrator_en,
                    "text_en": text_en,
                })

    cypher = """
    UNWIND $rows AS row
    MERGE (b:Book {id: row.book_id})
    MERGE (h:Hadith {id: row.id})
    SET h.chapter = row.chapter,
        h.number = row.number,
        h.text_ar = row.text_ar,
        h.narrator_en = row.narrator_en,
        h.text_en = row.text_en
    MERGE (h)-[:IN_BOOK]->(b)
    """
    with driver.session() as session:
        for batch in chunked(hadith_rows, size=500):
            session.run(cypher, rows=batch)
    print(f"Loaded {len(hadith_rows)} :Hadith nodes and :IN_BOOK links.")


def ingest_isnad_graph(driver):
    isnad_data = json.loads((DATA_DIR / "isnad_graph.json").read_text(encoding="utf-8"))

    node_rows = []
    edge_rows = []

    for book_id, graph in isnad_data.items():
        if not isinstance(graph, dict):
            continue

        for n in graph.get("nodes", []):
            if not isinstance(n, dict) or not n.get("id"):
                continue
            node_rows.append({
                "id": str(n["id"]),
                "name_ar": str(n.get("real_name") or n["id"]),
                "name_en": str(n.get("name_en", "")),
                "count": n.get("count", 0),
                "grade_en": str(n.get("grade_en", "unknown")),
                "grade_ar": str(n.get("grade_ar", "")),
                "color": str(n.get("color", "")),
                "death": str(n.get("death", "")),
                "places": str(n.get("places", "")),
            })

        links = graph.get("edges") or graph.get("links") or []
        for e in links:
            if not isinstance(e, dict):
                continue
            src = e.get("source") or e.get("from")
            tgt = e.get("target") or e.get("to")
            if not src or not tgt:
                continue
            edge_rows.append({
                "book_id": book_id,
                "source": str(src),
                "target": str(tgt),
                "weight": e.get("weight") or e.get("count") or 1,
            })

    node_cypher = """
    UNWIND $rows AS row
    MERGE (r:Rawi {id: row.id})
    SET r.name_ar = CASE WHEN row.name_ar <> '' THEN row.name_ar ELSE r.name_ar END,
        r.name_en = CASE WHEN row.name_en <> '' THEN row.name_en ELSE r.name_en END,
        r.grade_en = CASE WHEN row.grade_en <> 'unknown' THEN row.grade_en ELSE coalesce(r.grade_en, 'unknown') END,
        r.grade_ar = CASE WHEN row.grade_ar <> '' THEN row.grade_ar ELSE r.grade_ar END,
        r.death = CASE WHEN row.death <> '' THEN row.death ELSE r.death END,
        r.places = CASE WHEN row.places <> '' THEN row.places ELSE r.places END,
        r.color = CASE WHEN row.color <> '' THEN row.color ELSE r.color END
    """
    edge_cypher = """
    UNWIND $rows AS row
    MERGE (a:Rawi {id: row.source})
    MERGE (b:Rawi {id: row.target})
    MERGE (a)-[rel:TRANSMITTED_TO {book_id: row.book_id}]->(b)
    SET rel.weight = row.weight
    """

    with driver.session() as session:
        for batch in chunked(node_rows):
            session.run(node_cypher, rows=batch)
        for batch in chunked(edge_rows):
            session.run(edge_cypher, rows=batch)

    print(f"Merged {len(node_rows)} :Rawi entries and {len(edge_rows)} :TRANSMITTED_TO edges from isnad_graph.json.")


def main():
    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver:
        setup_constraints(driver)
        ingest_books(driver)
        ingest_narrators_and_profiles(driver)
        ingest_sunni_hadiths(driver)
        ingest_isnad_graph(driver)
    print("Done!")


if __name__ == "__main__":
    main()