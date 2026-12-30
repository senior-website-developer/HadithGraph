"""Narrator biography ingestion and historical checks on direct transmission.

Findings describe what the recorded dates and places allow. They are not grades
and they are not rulings. A missing date stays unknown. A shared city is evidence
of proximity in the biographical record, not proof that two people met.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config import DATASETS_DIR, MIN_HEARING_AGE, neo4j_driver
from enrich_rawis import lookup_rawi_profile
from parse_isnad import make_rawi_uid, normalize_arabic

BIOGRAPHY_FILE = DATASETS_DIR / "rijal_biographies.json"

# Classical dictionaries this loader knows how to attach as :Book sources.
RIJAL_SOURCES = {
    "tahdhib": {
        "uid": "book_tahdhib_al_tahdhib",
        "title": "Tahdhib al-Tahdhib",
        "author": "Ibn Hajar al-Asqalani",
        "publication_era": "9th century AH",
    },
    "siyar": {
        "uid": "book_siyar_alam_al_nubala",
        "title": "Siyar A'lam al-Nubala",
        "author": "al-Dhahabi",
        "publication_era": "8th century AH",
    },
    "taqrib": {
        "uid": "book_taqrib_al_tahdhib",
        "title": "Taqrib al-Tahdhib",
        "author": "Ibn Hajar al-Asqalani",
        "publication_era": "9th century AH",
    },
    "mizan": {
        "uid": "book_mizan_al_itidal",
        "title": "Mizan al-I'tidal",
        "author": "al-Dhahabi",
        "publication_era": "8th century AH",
    },
}


def _year(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _places(rawi: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    birth = str(rawi.get("birth_place") or "").strip().lower()
    if birth:
        found.add(birth)
    lived = rawi.get("places_lived") or []
    if isinstance(lived, str):
        lived = [part.strip() for part in lived.split(",") if part.strip()]
    for place in lived:
        token = str(place).strip().lower()
        if token:
            found.add(token)
    return found


def assess_lifespan_overlap(
    teacher: dict[str, Any],
    student: dict[str, Any],
    min_hearing_age: int = MIN_HEARING_AGE,
) -> dict[str, Any]:
    """Check whether the student could have heard the teacher while both were alive.

    ``teacher`` is the earlier narrator on ``(:Rawi)-[:NARRATED_TO]->(:Rawi)``.
    Years are Hijri integers. Pre-Hijri births use negative numbers.
    """
    teacher_birth = _year(teacher.get("birth_year", teacher.get("birth_year_ah")))
    teacher_death = _year(teacher.get("death_year", teacher.get("death_year_ah")))
    student_birth = _year(student.get("birth_year", student.get("birth_year_ah")))
    student_death = _year(student.get("death_year", student.get("death_year_ah")))

    base = {
        "teacher_birth": teacher_birth,
        "teacher_death": teacher_death,
        "student_birth": student_birth,
        "student_death": student_death,
        "min_hearing_age": min_hearing_age,
    }

    if teacher_death is not None and student_birth is not None:
        if teacher_death < student_birth:
            return {
                **base,
                "finding": "lifespan_gap",
                "direct_sama_historically_possible": False,
                "detail": (
                    f"Teacher death year {teacher_death} AH is before student birth year "
                    f"{student_birth} AH, so their recorded lifespans do not overlap."
                ),
            }
        age_at_teacher_death = teacher_death - student_birth
        if age_at_teacher_death < min_hearing_age:
            return {
                **base,
                "finding": "hearing_age_shortfall",
                "direct_sama_historically_possible": False,
                "student_age_at_teacher_death": age_at_teacher_death,
                "detail": (
                    f"Recorded dates put the student at about {age_at_teacher_death} "
                    f"when the teacher died, under the {min_hearing_age}-year hearing-age threshold."
                ),
            }
        return {
            **base,
            "finding": "overlap_supports_hearing",
            "direct_sama_historically_possible": True,
            "student_age_at_teacher_death": age_at_teacher_death,
            "detail": (
                f"Recorded dates overlap. The student would have been about "
                f"{age_at_teacher_death} when the teacher died."
            ),
        }

    if (
        teacher_birth is not None
        and student_death is not None
        and student_death < teacher_birth + min_hearing_age
    ):
        return {
            **base,
            "finding": "lifespan_gap",
            "direct_sama_historically_possible": False,
            "detail": (
                f"Student death year {student_death} AH falls before the teacher "
                f"(born {teacher_birth} AH) reached hearing age."
            ),
        }

    if teacher_death is not None and student_death is not None and student_birth is None:
        # Death-only comparison cannot prove a meeting. A very large gap is reported as a caution.
        gap = student_death - teacher_death
        if gap > 120:
            return {
                **base,
                "finding": "lifespan_gap",
                "direct_sama_historically_possible": False,
                "death_year_gap": gap,
                "detail": (
                    f"Student death is {gap} years after teacher death, beyond a plausible "
                    "direct-hearing window when birth years are missing."
                ),
            }
        return {
            **base,
            "finding": "insufficient_dates",
            "direct_sama_historically_possible": None,
            "death_year_gap": gap,
            "detail": (
                "Only death years are recorded. That is not enough to confirm or deny "
                "direct hearing; birth years are missing."
            ),
        }

    return {
        **base,
        "finding": "insufficient_dates",
        "direct_sama_historically_possible": None,
        "detail": "Birth or death years are missing, so lifespan overlap cannot be decided.",
    }


def assess_geography(teacher: dict[str, Any], student: dict[str, Any]) -> dict[str, Any]:
    """Compare recorded residences. Travel was common, so a mismatch is a caution."""
    teacher_places = _places(teacher)
    student_places = _places(student)
    if not teacher_places or not student_places:
        return {
            "finding": "geography_unknown",
            "shared_places": [],
            "detail": "One or both narrators have no recorded birth place or residences.",
        }
    shared = sorted(teacher_places & student_places)
    if shared:
        return {
            "finding": "geography_attested",
            "shared_places": shared,
            "detail": "Biographical records list a shared locality: " + ", ".join(shared) + ".",
        }
    return {
        "finding": "no_shared_locality_recorded",
        "shared_places": [],
        "teacher_places": sorted(teacher_places),
        "student_places": sorted(student_places),
        "detail": (
            "No shared locality is recorded. That does not by itself rule out travel "
            "or a meeting elsewhere."
        ),
    }


def verify_narration_link(teacher: dict[str, Any], student: dict[str, Any]) -> dict[str, Any]:
    """Combine lifespan and geography into one historical-possibility report."""
    lifespan = assess_lifespan_overlap(teacher, student)
    geography = assess_geography(teacher, student)
    possible = lifespan["direct_sama_historically_possible"]
    notes = [lifespan["detail"], geography["detail"]]
    notes.append(
        "This report records whether the dates and places make direct audition historically "
        "possible. It does not grade the narrator or rule on the report."
    )
    return {
        "teacher_uid": teacher.get("uid"),
        "student_uid": student.get("uid"),
        "finding": lifespan["finding"],
        "direct_sama_historically_possible": possible,
        "lifespan": lifespan,
        "geography": geography,
        "geography_caution": geography["finding"] == "no_shared_locality_recorded",
        "notes": " ".join(notes),
    }


def _jarh_text(notes: Any) -> str:
    if notes is None:
        return ""
    if isinstance(notes, str):
        return notes.strip()
    if isinstance(notes, list):
        parts: list[str] = []
        for item in notes:
            if isinstance(item, str):
                parts.append(item.strip())
            elif isinstance(item, dict):
                critic = item.get("critic") or "Unattributed"
                source = item.get("source") or ""
                evaluation = item.get("evaluation") or ""
                wording = item.get("wording") or ""
                parts.append(
                    f"{critic}"
                    + (f" ({source})" if source else "")
                    + f": {evaluation}. {wording}".strip()
                )
        return "\n".join(part for part in parts if part)
    return str(notes)


def _resolve_uid(entry: dict[str, Any]) -> str:
    if entry.get("uid"):
        return str(entry["uid"])
    profile = lookup_rawi_profile(str(entry.get("name") or entry.get("arabic_name") or ""))
    if profile and profile.get("canonical_uid"):
        return str(profile["canonical_uid"])
    return make_rawi_uid(str(entry.get("full_name") or entry.get("name") or entry.get("arabic_name") or "unknown"))


def _source_book(ref: Any) -> dict[str, str] | None:
    if isinstance(ref, str):
        key = ref.strip().lower()
        if key in RIJAL_SOURCES:
            return dict(RIJAL_SOURCES[key])
        return {"uid": f"book_{normalize_arabic(ref)[:40] or 'rijal_source'}", "title": ref, "author": "", "publication_era": ""}
    if isinstance(ref, dict) and ref.get("title"):
        title = str(ref["title"])
        return {
            "uid": str(ref.get("uid") or f"book_{normalize_arabic(title)[:40]}"),
            "title": title,
            "author": str(ref.get("author") or ""),
            "publication_era": str(ref.get("publication_era") or ""),
        }
    return None


def load_biography_records(path: Any = None) -> list[dict[str, Any]]:
    """Read rijal biography JSON. Missing file yields an empty list."""
    source = path or BIOGRAPHY_FILE
    file_path = source if isinstance(source, Path) else Path(source)
    if not file_path.exists():
        return []
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("rawis") or payload.get("narrators") or []
    if not isinstance(payload, list):
        raise ValueError(f"Biography file must be a list or {{rawis: [...]}}: {file_path}")
    return payload


def ingest_biographies(records: list[dict[str, Any]] | None = None, path: Any = None) -> dict[str, int]:
    """Upsert narrator histories and TAUGHT / MENTIONED_IN links."""
    rows = records if records is not None else load_biography_records(path)
    rawi_rows: list[dict[str, Any]] = []
    taught_edges: list[dict[str, str]] = []
    book_rows: dict[str, dict[str, str]] = {}
    mentioned: list[dict[str, str]] = []

    for entry in rows:
        uid = _resolve_uid(entry)
        places = entry.get("places_lived") or []
        if isinstance(places, str):
            places = [part.strip() for part in places.split(",") if part.strip()]
        jarh = _jarh_text(entry.get("jarh_wa_tadil_notes") or entry.get("reliability_reason"))
        rawi_rows.append(
            {
                "uid": uid,
                "name": entry.get("name") or "",
                "full_name": entry.get("full_name") or entry.get("name") or "",
                "arabic_name": entry.get("arabic_name") or "",
                "kunya": entry.get("kunya") or "",
                "laqab": entry.get("laqab") or "",
                "tribe": entry.get("tribe") or "",
                "father": entry.get("father") or "",
                "birth_year": _year(entry.get("birth_year", entry.get("birth_year_ah"))),
                "death_year": _year(entry.get("death_year", entry.get("death_year_ah"))),
                "birth_place": entry.get("birth_place") or "",
                "places_lived": places,
                "rank": entry.get("rank") or entry.get("tabaqah") or "",
                "reliability": entry.get("reliability") or "",
                "jarh_wa_tadil_notes": jarh,
                "biography_summary": entry.get("biography_summary") or "",
            }
        )
        for other in entry.get("students") or entry.get("taught") or []:
            other_uid = other if isinstance(other, str) else _resolve_uid(other)
            if other_uid and other_uid != uid:
                taught_edges.append({"teacher": uid, "student": other_uid})
        for source in entry.get("mentioned_in") or []:
            book = _source_book(source)
            if not book:
                continue
            book_rows[book["uid"]] = book
            mentioned.append({"rawi": uid, "book": book["uid"]})

    with neo4j_driver() as driver:
        with driver.session() as session:
            if rawi_rows:
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (r:Rawi {uid: row.uid})
                    SET r.name = CASE WHEN row.name <> '' THEN row.name ELSE r.name END,
                        r.full_name = CASE WHEN row.full_name <> '' THEN row.full_name ELSE r.full_name END,
                        r.arabic_name = CASE WHEN row.arabic_name <> '' THEN row.arabic_name ELSE r.arabic_name END,
                        r.kunya = CASE WHEN row.kunya <> '' THEN row.kunya ELSE r.kunya END,
                        r.laqab = CASE WHEN row.laqab <> '' THEN row.laqab ELSE r.laqab END,
                        r.tribe = CASE WHEN row.tribe <> '' THEN row.tribe ELSE r.tribe END,
                        r.father = CASE WHEN row.father <> '' THEN row.father ELSE r.father END,
                        r.birth_year = coalesce(row.birth_year, r.birth_year),
                        r.death_year = coalesce(row.death_year, r.death_year),
                        r.birth_year_ah = coalesce(row.birth_year, r.birth_year_ah),
                        r.death_year_ah = coalesce(row.death_year, r.death_year_ah),
                        r.birth_place = CASE WHEN row.birth_place <> '' THEN row.birth_place ELSE r.birth_place END,
                        r.places_lived = CASE WHEN size(row.places_lived) > 0 THEN row.places_lived ELSE r.places_lived END,
                        r.rank = CASE WHEN row.rank <> '' THEN row.rank ELSE r.rank END,
                        r.tabaqah = CASE WHEN row.rank <> '' THEN coalesce(r.tabaqah, row.rank) ELSE r.tabaqah END,
                        r.reliability = CASE WHEN row.reliability <> '' THEN row.reliability ELSE r.reliability END,
                        r.jarh_wa_tadil_notes = CASE WHEN row.jarh_wa_tadil_notes <> '' THEN row.jarh_wa_tadil_notes ELSE r.jarh_wa_tadil_notes END,
                        r.biography_summary = CASE WHEN row.biography_summary <> '' THEN row.biography_summary ELSE r.biography_summary END
                    """,
                    rows=rawi_rows,
                )
            if book_rows:
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (b:Book {uid: row.uid})
                    SET b.title = row.title,
                        b.author = row.author,
                        b.publication_era = row.publication_era
                    """,
                    rows=list(book_rows.values()),
                )
            if mentioned:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (r:Rawi {uid: row.rawi}), (b:Book {uid: row.book})
                    MERGE (r)-[:MENTIONED_IN]->(b)
                    """,
                    rows=mentioned,
                )
            linked = 0
            if taught_edges:
                result = session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (teacher:Rawi {uid: row.teacher}), (student:Rawi {uid: row.student})
                    MERGE (teacher)-[:TAUGHT]->(student)
                    RETURN count(*) AS linked
                    """,
                    rows=taught_edges,
                )
                linked = result.single()["linked"]

    return {
        "rawis": len(rawi_rows),
        "books": len(book_rows),
        "mentioned_in": len(mentioned),
        "taught_links": linked,
    }


def _rawi_from_node(props: dict[str, Any]) -> dict[str, Any]:
    data = dict(props)
    data.setdefault("birth_year", data.get("birth_year_ah"))
    data.setdefault("death_year", data.get("death_year_ah"))
    return data


def verify_narrated_links(write_back: bool = True, limit: int | None = None) -> list[dict[str, Any]]:
    """Check every ``NARRATED_TO`` edge and optionally store the finding on the relationship."""
    query = """
        MATCH (teacher:Rawi)-[rel:NARRATED_TO]->(student:Rawi)
        RETURN properties(teacher) AS teacher, properties(student) AS student
    """
    if limit:
        query += f" LIMIT {int(limit)}"

    reports: list[dict[str, Any]] = []
    with neo4j_driver() as driver:
        with driver.session() as session:
            for record in session.run(query):
                teacher = _rawi_from_node(record["teacher"] or {})
                student = _rawi_from_node(record["student"] or {})
                report = verify_narration_link(teacher, student)
                reports.append(report)

            if write_back and reports:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (teacher:Rawi {uid: row.teacher_uid})-[rel:NARRATED_TO]->(student:Rawi {uid: row.student_uid})
                    SET rel.lifespan_finding = row.finding,
                        rel.sama_possible = row.possible,
                        rel.geography_finding = row.geography_finding,
                        rel.verification_note = row.notes
                    """,
                    rows=[
                        {
                            "teacher_uid": item["teacher_uid"],
                            "student_uid": item["student_uid"],
                            "finding": item["finding"],
                            "possible": item["direct_sama_historically_possible"],
                            "geography_finding": item["geography"]["finding"],
                            "notes": item["notes"],
                        }
                        for item in reports
                        if item.get("teacher_uid") and item.get("student_uid")
                    ],
                )
    return reports


def _self_check() -> None:
    gap = verify_narration_link(
        {"uid": "t", "death_year": 23, "birth_place": "Makkah", "places_lived": ["Madinah"]},
        {"uid": "s", "birth_year": 100, "death_year": 150, "birth_place": "Baghdad", "places_lived": ["Kufa"]},
    )
    assert gap["finding"] == "lifespan_gap"
    assert gap["direct_sama_historically_possible"] is False
    assert gap["geography_caution"] is True

    overlap = verify_narration_link(
        {"uid": "t", "birth_year": 20, "death_year": 90, "places_lived": ["Madinah"]},
        {"uid": "s", "birth_year": 60, "death_year": 140, "places_lived": ["Madinah", "Kufa"]},
    )
    assert overlap["finding"] == "overlap_supports_hearing"
    assert overlap["direct_sama_historically_possible"] is True
    assert overlap["geography"]["finding"] == "geography_attested"

    unknown = assess_lifespan_overlap({"death_year": 80}, {"death_year": 110})
    assert unknown["finding"] == "insufficient_dates"
    assert unknown["direct_sama_historically_possible"] is None

    short = assess_lifespan_overlap({"death_year": 23}, {"birth_year": 20, "death_year": 90})
    assert short["finding"] == "hearing_age_shortfall"
    print("rijal self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest rijal biographies and verify narration links.")
    parser.add_argument("--file", help="Biography JSON path (default: datasets/rijal_biographies.json)")
    parser.add_argument("--verify", action="store_true", help="Check NARRATED_TO lifespan and geography")
    parser.add_argument("--no-write", action="store_true", help="Print verification without storing it")
    parser.add_argument("--self-check", action="store_true", help="Run offline lifespan/geography checks")
    args = parser.parse_args()

    if args.self_check:
        _self_check()
        return

    if args.file or BIOGRAPHY_FILE.exists():
        summary = ingest_biographies(path=args.file)
        print("Biography ingest:", summary)
    elif not args.verify:
        print(f"No biography file at {BIOGRAPHY_FILE}. Pass --file or --verify.")

    if args.verify:
        reports = verify_narrated_links(write_back=not args.no_write)
        counts: dict[str, int] = {}
        for item in reports:
            counts[item["finding"]] = counts.get(item["finding"], 0) + 1
        print(f"Checked {len(reports)} NARRATED_TO links:", counts)


if __name__ == "__main__":
    main()
