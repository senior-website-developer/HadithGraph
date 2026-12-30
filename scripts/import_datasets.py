"""Bulk-import open-source Hadith and Quran JSON datasets into Neo4j."""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable

import httpx
from neo4j import GraphDatabase

from config import DATASETS_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from enrich_rawis import lookup_rawi_profile
from parse_isnad import extract_rawi_chain, split_sanad_matn

HADITH_CDN_BASE = "https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions"
QURAN_CDN_BASE = "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions"

COLLECTION_CATALOG = {
    "nawawi": {
        "title": "Forty Hadith Nawawi",
        "author": "Imam al-Nawawi",
        "ara": "ara-nawawi",
        "eng": "eng-nawawi",
        "urd": None,
    },
    "bukhari": {
        "title": "Sahih al-Bukhari",
        "author": "Imam al-Bukhari",
        "ara": "ara-bukhari",
        "eng": "eng-bukhari",
        "urd": "urd-bukhari",
    },
    "muslim": {
        "title": "Sahih Muslim",
        "author": "Imam Muslim",
        "ara": "ara-muslim",
        "eng": "eng-muslim",
        "urd": "urd-muslim",
    },
    "abudawud": {
        "title": "Sunan Abi Dawud",
        "author": "Imam Abu Dawud",
        "ara": "ara-abudawud",
        "eng": "eng-abudawud",
        "urd": "urd-abudawud",
    },
    "tirmidhi": {
        "title": "Jami' at-Tirmidhi",
        "author": "Imam at-Tirmidhi",
        "ara": "ara-tirmidhi",
        "eng": "eng-tirmidhi",
        "urd": "urd-tirmidhi",
    },
}

ProgressCB = Callable[[dict[str, Any]], None]


def _fetch_json_cached(url: str, cache_rel: str, force_refresh: bool = False) -> dict[str, Any] | None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATASETS_DIR / cache_rel
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(url)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()

    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _extract_grade(hadith_obj: dict[str, Any], default_grade: str = "") -> str:
    grades = hadith_obj.get("grades") or []
    if isinstance(grades, list) and grades:
        first = grades[0]
        if isinstance(first, dict):
            return str(first.get("grade") or first.get("name") or default_grade).strip()
        return str(first).strip()
    return default_grade


def import_hadith_collection(
    collection: str = "nawawi",
    section: int | None = None,
    limit: int | None = None,
    include_urdu: bool = True,
    progress_cb: ProgressCB | None = None,
) -> dict[str, Any]:
    """Download, parse Isnad/Matn, enrich Rawis, and ingest a Hadith collection or section into Neo4j."""
    key = collection.strip().lower()
    if key not in COLLECTION_CATALOG:
        raise ValueError(f"Unsupported collection '{collection}'. Choose from: {list(COLLECTION_CATALOG)}")

    meta = COLLECTION_CATALOG[key]
    suffix = f"/sections/{section}.min.json" if section is not None else ".min.json"
    cache_tag = f"sec_{section}" if section is not None else "full"

    if progress_cb:
        progress_cb({"stage": "download", "current": 0, "total": 3, "message": f"Fetching {key} ({cache_tag})..."})

    ara_data = _fetch_json_cached(f"{HADITH_CDN_BASE}/{meta['ara']}{suffix}", f"hadith/{key}_{cache_tag}_ara.json")
    eng_data = _fetch_json_cached(f"{HADITH_CDN_BASE}/{meta['eng']}{suffix}", f"hadith/{key}_{cache_tag}_eng.json")
    urd_data = None
    if include_urdu and meta.get("urd"):
        urd_data = _fetch_json_cached(
            f"{HADITH_CDN_BASE}/{meta['urd']}{suffix}", f"hadith/{key}_{cache_tag}_urd.json"
        )

    if not eng_data and not ara_data:
        raise RuntimeError(f"Could not fetch dataset for {key} ({cache_tag}).")

    base_data = eng_data or ara_data
    meta_block = base_data.get("metadata") or {}
    sections_map: dict[str, str] = {}
    if isinstance(meta_block.get("sections"), dict):
        sections_map = {str(k): str(v) for k, v in meta_block["sections"].items()}
    elif isinstance(base_data.get("sections"), dict):
        sections_map = {str(k): str(v) for k, v in base_data["sections"].items()}
    elif section is not None:
        sec_name = meta_block.get("section_name") or (
            next(iter((meta_block.get("section") or {}).values()), f"Section {section}")
            if isinstance(meta_block.get("section"), dict)
            else f"Section {section}"
        )
        sections_map[str(section)] = str(sec_name)

    ara_by_num = {
        str(h.get("hadithnumber")): h for h in ((ara_data or {}).get("hadiths") or []) if h.get("hadithnumber") is not None
    }
    eng_by_num = {
        str(h.get("hadithnumber")): h for h in ((eng_data or {}).get("hadiths") or []) if h.get("hadithnumber") is not None
    }
    urd_by_num = {
        str(h.get("hadithnumber")): h for h in ((urd_data or {}).get("hadiths") or []) if h.get("hadithnumber") is not None
    }

    raw_list = base_data.get("hadiths") or []
    if limit is not None and limit > 0:
        raw_list = raw_list[:limit]

    default_grade = "Sahih" if key in ("bukhari", "muslim") else ""
    chapters_dict: dict[str, dict[str, Any]] = {}
    hadith_rows: list[dict[str, Any]] = []
    rawi_nodes: dict[str, dict[str, Any]] = {}
    narrated_edges: set[tuple[str, str]] = set()
    transmitted_edges: list[tuple[str, str]] = []

    if progress_cb:
        progress_cb({"stage": "parse", "current": 1, "total": 3, "message": f"Parsing {len(raw_list)} Hadiths..."})

    for item in raw_list:
        h_num = item.get("hadithnumber")
        if h_num is None:
            continue
        num_key = str(h_num)
        ar_obj = ara_by_num.get(num_key, {})
        en_obj = eng_by_num.get(num_key, {})
        ur_obj = urd_by_num.get(num_key, {})

        ar_text = str(ar_obj.get("text") or "").strip()
        en_text = str(en_obj.get("text") or "").strip()
        ur_text = str(ur_obj.get("text") or "").strip()
        if not (ar_text or en_text):
            continue

        ref = item.get("reference") or en_obj.get("reference") or ar_obj.get("reference") or {}
        sec_num = str(ref.get("book") or section or 1)
        chapter_title = sections_map.get(sec_num) or f"Book {sec_num}"
        chapter_uid = f"{key}_ch_{sec_num}"
        chapters_dict[chapter_uid] = {
            "uid": chapter_uid,
            "book_title": meta["title"],
            "number": int(sec_num) if sec_num.isdigit() else sec_num,
            "title": chapter_title,
        }

        split_res = split_sanad_matn(ar_text, en_text)
        grade = _extract_grade(en_obj) or _extract_grade(ar_obj) or default_grade or "Ungraded"
        hadith_uid = f"{key}_{num_key}".replace(".", "_")

        hadith_rows.append(
            {
                "uid": hadith_uid,
                "number": h_num,
                "book_title": meta["title"],
                "chapter_uid": chapter_uid,
                "grade": grade,
                "sanad_text": split_res["sanad_text"],
                "arabic_text": split_res["matn_text"] or ar_text,
                "english_text": split_res["english_matn"] or en_text,
                "urdu_text": ur_text,
            }
        )

        chain = extract_rawi_chain(split_res["sanad_text"], split_res["english_narrator"])
        resolved_uids: list[str] = []
        for rawi in chain:
            profile = lookup_rawi_profile(rawi["name"])
            uid = profile["canonical_uid"] if profile and profile.get("canonical_uid") else rawi["uid"]
            resolved_uids.append(uid)
            if uid not in rawi_nodes:
                rawi_nodes[uid] = {
                    "uid": uid,
                    "name": profile["name"] if profile else rawi["name"],
                    "arabic_name": (profile or {}).get("arabic_name") or (rawi["name"] if not rawi["name"].isascii() else ""),
                    "kunya": (profile or {}).get("kunya", ""),
                    "tabaqah": (profile or {}).get("tabaqah", ""),
                    "death_year_ah": (profile or {}).get("death_year_ah"),
                    "reliability": (profile or {}).get("reliability", "Unknown"),
                    "reliability_reason": (profile or {}).get("reliability_reason", ""),
                }

        for idx in range(len(resolved_uids)):
            if idx > 0 and resolved_uids[idx - 1] != resolved_uids[idx]:
                narrated_edges.add((resolved_uids[idx - 1], resolved_uids[idx]))
        if resolved_uids:
            transmitted_edges.append((resolved_uids[-1], hadith_uid))

    if progress_cb:
        progress_cb(
            {"stage": "neo4j", "current": 2, "total": 3, "message": f"Writing {len(hadith_rows)} Hadiths & {len(rawi_nodes)} Rawis to Neo4j..."}
        )

    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD), connection_timeout=5.0) as driver:
        with driver.session() as session:
            session.run(
                """
                MERGE (b:Book {title: $title})
                SET b.uid = coalesce(b.uid, $uid),
                    b.author = coalesce(b.author, $author),
                    b.source = 'hadith-api'
                """,
                title=meta["title"],
                uid=f"book_{key}",
                author=meta["author"],
            )

            if chapters_dict:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (b:Book {title: row.book_title})
                    MERGE (c:Chapter {uid: row.uid})
                    SET c.number = row.number,
                        c.title = row.title,
                        c.book_title = row.book_title
                    MERGE (c)-[:CHAPTER_OF]->(b)
                    """,
                    rows=list(chapters_dict.values()),
                )

            if hadith_rows:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (b:Book {title: row.book_title})
                    MATCH (c:Chapter {uid: row.chapter_uid})
                    MERGE (h:Hadith {uid: row.uid})
                    SET h.number = row.number,
                        h.grade = row.grade,
                        h.sanad_text = CASE WHEN row.sanad_text <> '' THEN row.sanad_text ELSE h.sanad_text END,
                        h.arabic_text = CASE WHEN row.arabic_text <> '' THEN row.arabic_text ELSE h.arabic_text END,
                        h.english_text = CASE WHEN row.english_text <> '' THEN row.english_text ELSE h.english_text END,
                        h.urdu_text = CASE WHEN row.urdu_text <> '' THEN row.urdu_text ELSE coalesce(h.urdu_text, '') END
                    MERGE (h)-[:RECORDED_IN]->(b)
                    MERGE (h)-[:IN_CHAPTER]->(c)
                    """,
                    rows=hadith_rows,
                )

            if rawi_nodes:
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (r:Rawi {uid: row.uid})
                    SET r.name = coalesce(r.name, row.name),
                        r.arabic_name = CASE WHEN row.arabic_name <> '' THEN coalesce(r.arabic_name, row.arabic_name) ELSE r.arabic_name END,
                        r.kunya = CASE WHEN row.kunya <> '' THEN coalesce(r.kunya, row.kunya) ELSE r.kunya END,
                        r.tabaqah = CASE WHEN row.tabaqah <> '' THEN coalesce(r.tabaqah, row.tabaqah) ELSE r.tabaqah END,
                        r.rank = CASE WHEN row.tabaqah <> '' THEN coalesce(r.rank, row.tabaqah) ELSE r.rank END,
                        r.death_year_ah = coalesce(r.death_year_ah, row.death_year_ah),
                        r.reliability = CASE WHEN r.reliability IS NULL OR r.reliability = 'Unknown' THEN row.reliability ELSE r.reliability END,
                        r.reliability_reason = CASE WHEN (r.reliability_reason IS NULL OR r.reliability_reason = '') AND row.reliability_reason <> '' THEN row.reliability_reason ELSE r.reliability_reason END
                    """,
                    rows=list(rawi_nodes.values()),
                )

            if narrated_edges:
                session.run(
                    """
                    UNWIND $edges AS e
                    MATCH (r1:Rawi {uid: e.from}), (r2:Rawi {uid: e.to})
                    MERGE (r1)-[:NARRATED_TO]->(r2)
                    """,
                    edges=[{"from": a, "to": b} for a, b in narrated_edges],
                )

            if transmitted_edges:
                session.run(
                    """
                    UNWIND $edges AS e
                    MATCH (r:Rawi {uid: e.rawi}), (h:Hadith {uid: e.hadith})
                    MERGE (r)-[:TRANSMITTED]->(h)
                    """,
                    edges=[{"rawi": r, "hadith": h} for r, h in transmitted_edges],
                )

    result = {
        "collection": key,
        "book_title": meta["title"],
        "chapters": len(chapters_dict),
        "hadiths": len(hadith_rows),
        "rawis": len(rawi_nodes),
    }
    if progress_cb:
        progress_cb(
            {
                "stage": "done",
                "current": 3,
                "total": 3,
                "message": f"Imported {len(hadith_rows)} Hadiths, {len(chapters_dict)} Chapters, and {len(rawi_nodes)} Rawis for {meta['title']}.",
            }
        )
    return result


def import_quran_surahs(
    surahs: list[int] | None = None,
    progress_cb: ProgressCB | None = None,
) -> dict[str, Any]:
    """Import Quran Ayahs (Arabic + English + Urdu) into Neo4j (:Surah and :Ayah nodes)."""
    target_surahs = surahs or [1, 98, 112, 113, 114]
    ayah_rows: list[dict[str, Any]] = []
    surah_rows: list[dict[str, Any]] = []

    for idx, s_num in enumerate(target_surahs, start=1):
        ar_json = _fetch_json_cached(f"{QURAN_CDN_BASE}/ara-quran-uthmani/{s_num}.min.json", f"quran/ara_{s_num}.json")
        en_json = _fetch_json_cached(f"{QURAN_CDN_BASE}/eng-sahih/{s_num}.min.json", f"quran/eng_{s_num}.json")
        ur_json = _fetch_json_cached(f"{QURAN_CDN_BASE}/urd-jalandhry/{s_num}.min.json", f"quran/urd_{s_num}.json")

        ar_verses = {v["verse"]: v["text"] for v in ((ar_json or {}).get("chapter") or [])}
        en_verses = {v["verse"]: v["text"] for v in ((en_json or {}).get("chapter") or [])}
        ur_verses = {v["verse"]: v["text"] for v in ((ur_json or {}).get("chapter") or [])}

        if not ar_verses:
            continue

        surah_rows.append({"number": s_num, "uid": f"surah_{s_num}"})
        for v_num, ar_txt in ar_verses.items():
            ayah_rows.append(
                {
                    "uid": f"quran_{s_num}_{v_num}",
                    "surah": s_num,
                    "ayah": v_num,
                    "arabic_text": ar_txt,
                    "english_text": en_verses.get(v_num, ""),
                    "urdu_text": ur_verses.get(v_num, ""),
                }
            )
        if progress_cb:
            progress_cb(
                {"stage": "download", "current": idx, "total": len(target_surahs), "message": f"Fetched Surah {s_num} ({idx}/{len(target_surahs)})"}
            )

    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD), connection_timeout=5.0) as driver:
        with driver.session() as session:
            if surah_rows:
                session.run(
                    "UNWIND $rows AS row MERGE (s:Surah {number: row.number}) SET s.uid = row.uid",
                    rows=surah_rows,
                )
            if ayah_rows:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (s:Surah {number: row.surah})
                    MERGE (a:Ayah {uid: row.uid})
                    SET a.surah = row.surah,
                        a.ayah = row.ayah,
                        a.arabic_text = row.arabic_text,
                        a.english_text = row.english_text,
                        a.urdu_text = row.urdu_text
                    MERGE (a)-[:IN_SURAH]->(s)
                    """,
                    rows=ayah_rows,
                )

    result = {"surahs": len(surah_rows), "ayahs": len(ayah_rows)}
    if progress_cb:
        progress_cb(
            {"stage": "done", "current": len(target_surahs), "total": len(target_surahs), "message": f"Imported {len(ayah_rows)} Quran Ayahs across {len(surah_rows)} Surahs."}
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Import open-source Hadith & Quran JSON datasets into Neo4j.")
    parser.add_argument("--collection", default="nawawi", choices=list(COLLECTION_CATALOG), help="Hadith collection key")
    parser.add_argument("--section", type=int, help="Optional section/book number (e.g. 1 for Bukhari Revelation)")
    parser.add_argument("--limit", type=int, help="Optional max number of Hadiths to import")
    parser.add_argument("--quran", action="store_true", help="Also import Quran Surahs")
    parser.add_argument("--surahs", default="1,98,112,113,114", help="Comma-separated Surah numbers or 'all'")
    args = parser.parse_args()

    def _log(info: dict[str, Any]) -> None:
        print(f"[{info['stage']}] {info['message']}")

    res = import_hadith_collection(
        collection=args.collection,
        section=args.section,
        limit=args.limit,
        progress_cb=_log,
    )
    print("Hadith import summary:", res)

    if args.quran:
        if args.surahs.strip().lower() == "all":
            surah_list = list(range(1, 115))
        else:
            surah_list = [int(x.strip()) for x in args.surahs.split(",") if x.strip().isdigit()]
        q_res = import_quran_surahs(surah_list, progress_cb=_log)
        print("Quran import summary:", q_res)


if __name__ == "__main__":
    main()
