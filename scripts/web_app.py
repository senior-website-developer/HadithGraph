"""Web interface for uploading PDF books, running OCR + GPU translation, and saving to Neo4j."""

from __future__ import annotations

import os
import socket
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pymupdf as fitz
import torch
import uvicorn
from neo4j import GraphDatabase
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from enrich_rawis import enrich_all_neo4j_rawis
from import_datasets import (
    COLLECTION_CATALOG,
    import_hadith_collection,
    import_quran_surahs,
)
from lexicon_prep import lookup_word_meanings
from ocr_translate import (
    IMAGES_DIR,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    RAW_PDFS_DIR,
    TESSERACT_CMD,
    ensure_directories,
    process_pdf_book,
)

TEMPLATES_DIR = SCRIPTS_DIR / "templates"

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_task(job_id: str, fn, kwargs: dict[str, Any]) -> None:
    def _on_progress(info: dict[str, Any]) -> None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if not job:
                return
            job["stage"] = info.get("stage", job["stage"])
            job["current"] = info.get("current", job["current"])
            job["total"] = info.get("total", job["total"])
            job["message"] = info.get("message", job["message"])
            job["updated_at"] = _now_iso()

    with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "running"
        _JOBS[job_id]["updated_at"] = _now_iso()

    try:
        result = fn(**kwargs, progress_cb=_on_progress)
        with _JOBS_LOCK:
            summary_msg = _JOBS[job_id]["message"]
            if isinstance(result, dict) and "book" in result and "pages" in result:
                summary_msg = f"Saved '{result['book']['title']}' ({len(result['pages'])} pages) to Neo4j."
            _JOBS[job_id].update(
                {
                    "status": "completed",
                    "stage": "done",
                    "message": summary_msg,
                    "result": result if isinstance(result, dict) else {"result": str(result)},
                    "updated_at": _now_iso(),
                }
            )
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "failed",
                    "stage": "error",
                    "message": str(exc),
                    "error": str(exc),
                    "updated_at": _now_iso(),
                }
            )


def _enqueue_job(label: str, kwargs: dict[str, Any], fn=process_pdf_book) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job_record = {
        "job_id": job_id,
        "label": label,
        "status": "queued",
        "stage": "queued",
        "current": 0,
        "total": 1,
        "message": f"Queued {label}",
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "result": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job_record

    thread = threading.Thread(target=_run_task, args=(job_id, fn, kwargs), daemon=True)
    thread.start()
    return job_record


def _safe_pdf_destination(filename: str) -> Path:
    base_name = Path(filename).name.strip() or f"upload_{uuid.uuid4().hex[:6]}.pdf"
    if not base_name.lower().endswith(".pdf"):
        base_name = f"{base_name}.pdf"
    dest = (RAW_PDFS_DIR / base_name).resolve()
    if dest.parent != RAW_PDFS_DIR.resolve():
        raise ValueError("Invalid PDF filename")
    return dest


def _list_raw_pdfs() -> list[dict[str, Any]]:
    ensure_directories()
    items: list[dict[str, Any]] = []
    for pdf in sorted(RAW_PDFS_DIR.glob("*.pdf")):
        page_count = None
        try:
            with fitz.open(str(pdf)) as doc:
                page_count = len(doc)
        except Exception:
            page_count = None
        stat = pdf.stat()
        items.append(
            {
                "file_name": pdf.name,
                "path": str(pdf),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "pages": page_count,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )
    return items


def _neo4j_tcp_reachable(uri: str, timeout: float = 1.5) -> bool:
    parsed = urlparse(uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 7687
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _neo4j_driver():
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        connection_timeout=3.0,
        max_transaction_retry_time=3.0,
    )


def _reliability_color(label: str | None) -> str:
    val = (label or "").strip().lower()
    if any(k in val for k in ("thiqah", "sahih", "trustworthy", "reliable", "strong")):
        return "green"
    if any(k in val for k in ("saduq", "hasan", "truthful", "fair", "acceptable")):
        return "amber"
    if any(
        k in val
        for k in ("da'if", "daif", "za'if", "zaif", "zaheef", "weak", "naqis", "matruk", "mawdu", "fabricated", "issue")
    ):
        return "red"
    return "gray"


def _neo4j_summary() -> dict[str, Any]:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return {
            "connected": False,
            "uri": NEO4J_URI,
            "error": "Neo4j port unreachable",
            "labels": {},
        }
    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                records = session.run(
                    "MATCH (n) UNWIND labels(n) AS lbl RETURN lbl AS label, count(*) AS count ORDER BY lbl"
                )
                counts = {r["label"]: r["count"] for r in records}
        return {"connected": True, "uri": NEO4J_URI, "labels": counts}
    except Exception as exc:
        return {"connected": False, "uri": NEO4J_URI, "error": str(exc), "labels": {}}


async def index_page(request: Request) -> HTMLResponse:
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def api_status(request: Request) -> JSONResponse:
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return JSONResponse(
        {
            "gpu": {"cuda": cuda_ok, "name": gpu_name},
            "tesseract": {
                "path": TESSERACT_CMD,
                "exists": Path(TESSERACT_CMD).exists(),
            },
            "neo4j": _neo4j_summary(),
            "raw_pdfs": _list_raw_pdfs(),
        }
    )


async def api_upload(request: Request) -> JSONResponse:
    ensure_directories()
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "No PDF file provided."}, status_code=400)

    raw_bytes = await upload.read()
    if not raw_bytes:
        return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)

    dest_path = _safe_pdf_destination(getattr(upload, "filename", "book.pdf"))
    dest_path.write_bytes(raw_bytes)

    process_now = str(form.get("process_now", "true")).lower() == "true"
    if not process_now:
        return JSONResponse(
            {
                "uploaded": True,
                "file_name": dest_path.name,
                "pdf_path": str(dest_path),
                "job": None,
            }
        )

    title = str(form.get("title", "")).strip() or dest_path.stem
    author = str(form.get("author", "")).strip()
    ocr_lang = str(form.get("ocr_lang", "ara")).strip() or "ara"
    targets_raw = str(form.get("targets", "eng")).strip()
    targets = [t.strip() for t in targets_raw.split(",") if t.strip()]
    dpi = int(str(form.get("dpi", "300")).strip() or "300")
    pages = str(form.get("pages", "all")).strip() or "all"
    use_embedded = str(form.get("use_embedded", "false")).lower() == "true"

    job = _enqueue_job(
        title,
        {
            "pdf_path": dest_path,
            "title": title,
            "author": author,
            "ocr_lang": ocr_lang,
            "target_langs": targets,
            "dpi": dpi,
            "page_spec": pages,
            "use_embedded_text": use_embedded,
            "save_to_neo4j": True,
        },
    )
    return JSONResponse(
        {
            "uploaded": True,
            "file_name": dest_path.name,
            "pdf_path": str(dest_path),
            "job": job,
        }
    )


async def api_process_existing(request: Request) -> JSONResponse:
    payload = await request.json()
    file_name = str(payload.get("file_name", "")).strip()
    if not file_name:
        return JSONResponse({"error": "file_name is required."}, status_code=400)

    pdf_path = (RAW_PDFS_DIR / Path(file_name).name).resolve()
    if pdf_path.parent != RAW_PDFS_DIR.resolve() or not pdf_path.exists():
        return JSONResponse({"error": f"PDF not found: {file_name}"}, status_code=404)

    title = str(payload.get("title", "")).strip() or pdf_path.stem
    author = str(payload.get("author", "")).strip()
    ocr_lang = str(payload.get("ocr_lang", "ara")).strip() or "ara"
    targets_raw = str(payload.get("targets", "eng")).strip()
    targets = [t.strip() for t in targets_raw.split(",") if t.strip()]
    dpi = int(payload.get("dpi", 300) or 300)
    pages = str(payload.get("pages", "all")).strip() or "all"
    use_embedded = bool(payload.get("use_embedded", False))

    job = _enqueue_job(
        title,
        {
            "pdf_path": pdf_path,
            "title": title,
            "author": author,
            "ocr_lang": ocr_lang,
            "target_langs": targets,
            "dpi": dpi,
            "page_spec": pages,
            "use_embedded_text": use_embedded,
            "save_to_neo4j": True,
        },
    )
    return JSONResponse({"job": job})


async def api_jobs(request: Request) -> JSONResponse:
    with _JOBS_LOCK:
        jobs = sorted(
            _JOBS.values(), key=lambda j: j["created_at"], reverse=True
        )[:25]
    return JSONResponse({"jobs": jobs})


async def api_job_detail(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse({"job": job})


async def api_books(request: Request) -> JSONResponse:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable", "books": []}, status_code=503)
    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                result = session.run(
                    """
                    MATCH (b:Book)
                    OPTIONAL MATCH (p:BookPage)-[:PART_OF]->(b)
                    OPTIONAL MATCH (h:Hadith)-[:RECORDED_IN]->(b)
                    RETURN b.title AS title,
                           b.uid AS uid,
                           b.slug AS slug,
                           b.author AS author,
                           b.ocr_language AS ocr_language,
                           b.total_pages AS total_pages,
                           b.updated_at AS updated_at,
                           count(DISTINCT p) AS page_nodes,
                           count(DISTINCT h) AS hadith_nodes
                    ORDER BY b.title
                    """
                )
                books = [dict(record) for record in result]
        return JSONResponse({"books": books})
    except Exception as exc:
        return JSONResponse({"error": str(exc), "books": []}, status_code=500)


async def api_book_pages(request: Request) -> JSONResponse:
    title = request.query_params.get("title", "").strip()
    if not title:
        return JSONResponse({"error": "Query parameter 'title' is required."}, status_code=400)
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable"}, status_code=503)

    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                book_rec = session.run(
                    "MATCH (b:Book {title: $title}) RETURN properties(b) AS book",
                    title=title,
                ).single()
                if not book_rec:
                    return JSONResponse({"error": "Book not found"}, status_code=404)

                pages_res = session.run(
                    """
                    MATCH (p:BookPage)-[:PART_OF]->(b:Book {title: $title})
                    RETURN p.uid AS uid,
                           p.page_number AS page_number,
                           p.original_text AS original_text,
                           p.english_text AS english_text,
                           p.urdu_text AS urdu_text,
                           p.image_path AS image_path,
                           p.ocr_method AS ocr_method,
                           p.char_count AS char_count
                    ORDER BY p.page_number ASC
                    """,
                    title=title,
                )
                pages = []
                images_root = IMAGES_DIR.resolve()
                for rec in pages_res:
                    item = dict(rec)
                    img_rel = ""
                    if item.get("image_path"):
                        try:
                            rel = Path(item["image_path"]).resolve().relative_to(images_root)
                            img_rel = f"/files/images/{rel.as_posix()}"
                        except Exception:
                            img_rel = ""
                    item["image_url"] = img_rel
                    pages.append(item)

        return JSONResponse({"book": book_rec["book"], "pages": pages})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def api_hadiths(request: Request) -> JSONResponse:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable", "hadiths": []}, status_code=503)

    book_filter = request.query_params.get("book", "").strip()
    chapter_filter = request.query_params.get("chapter_uid", "").strip()
    grade_filter = request.query_params.get("grade", "").strip().lower()
    rawi_filter = request.query_params.get("rawi_uid", "").strip()
    search_q = request.query_params.get("q", "").strip().lower()
    limit = max(1, min(300, int(request.query_params.get("limit", "100") or "100")))

    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                rawi_counts = {
                    rec["uid"]: rec["cnt"]
                    for rec in session.run(
                        """
                        MATCH (r:Rawi)
                        OPTIONAL MATCH (r)-[:NARRATED_TO*0..]->(:Rawi)-[:TRANSMITTED]->(h:Hadith)
                        RETURN r.uid AS uid, count(DISTINCT h) AS cnt
                        """
                    )
                }

                records = session.run(
                    """
                    MATCH (h:Hadith)
                    OPTIONAL MATCH (h)-[:RECORDED_IN]->(b:Book)
                    OPTIONAL MATCH (h)-[:IN_CHAPTER]->(c:Chapter)
                    OPTIONAL MATCH (h)-[:HAS_TOPIC]->(t:Topic)
                    OPTIONAL MATCH (h)-[:EXPLAINS]->(a:Ayah)
                    WITH h, b, c,
                         collect(DISTINCT t.name) AS topics,
                         collect(DISTINCT {uid: a.uid, surah: a.surah, ayah: a.ayah, arabic_text: a.arabic_text}) AS ayahs
                    OPTIONAL MATCH path = (start:Rawi)-[:NARRATED_TO*0..]->(:Rawi)-[:TRANSMITTED]->(h)
                    WHERE NOT ()-[:NARRATED_TO]->(start)
                    WITH h, b, c, topics, ayahs,
                         collect(DISTINCT [n IN nodes(path) WHERE 'Rawi' IN labels(n) | properties(n)]) AS rawi_chains
                    RETURN properties(h) AS hadith,
                           b.title AS book_title,
                           c.uid AS chapter_uid,
                           c.number AS chapter_number,
                           c.title AS chapter_title,
                           topics,
                           ayahs,
                           rawi_chains
                    ORDER BY coalesce(b.title, ''), coalesce(h.number, 0), h.uid
                    """
                )

                hadiths: list[dict[str, Any]] = []
                for rec in records:
                    h = dict(rec["hadith"] or {})
                    book_title = rec["book_title"] or ""
                    chapter_uid = rec["chapter_uid"] or ""
                    if book_filter and book_title.lower() != book_filter.lower():
                        continue
                    if chapter_filter and chapter_uid != chapter_filter:
                        continue
                    grade = h.get("grade") or ""
                    if grade_filter and grade.lower() != grade_filter:
                        continue

                    chains: list[list[dict[str, Any]]] = []
                    all_rawi_uids: set[str] = set()
                    for chain in rec["rawi_chains"] or []:
                        if not chain:
                            continue
                        enriched_chain = []
                        for node in chain:
                            uid = node.get("uid", "")
                            all_rawi_uids.add(uid)
                            rel_status = node.get("reliability") or "Unknown"
                            enriched_chain.append(
                                {
                                    "uid": uid,
                                    "name": node.get("name") or uid,
                                    "arabic_name": node.get("arabic_name") or "",
                                    "kunya": node.get("kunya") or "",
                                    "father": node.get("father") or "",
                                    "tribe": node.get("tribe") or "",
                                    "rank": node.get("rank") or "",
                                    "tabaqah": node.get("tabaqah") or node.get("rank") or "",
                                    "death_year_ah": node.get("death_year_ah"),
                                    "reliability": rel_status,
                                    "reliability_reason": node.get("reliability_reason") or "",
                                    "color": _reliability_color(rel_status),
                                    "hadith_count": rawi_counts.get(uid, 0),
                                }
                            )
                        chains.append(enriched_chain)

                    if rawi_filter and rawi_filter not in all_rawi_uids:
                        continue

                    matn_ar = h.get("matn_text") or h.get("arabic_text") or ""
                    en_txt = h.get("english_text") or ""
                    ur_txt = h.get("urdu_text") or ""
                    if search_q:
                        haystack = " ".join([matn_ar, en_txt, ur_txt, book_title, h.get("uid", "")]).lower()
                        if search_q not in haystack:
                            continue

                    ayahs = [a for a in (rec["ayahs"] or []) if a.get("uid")]
                    hadiths.append(
                        {
                            "uid": h.get("uid", ""),
                            "number": h.get("number"),
                            "book_title": book_title,
                            "chapter_uid": chapter_uid,
                            "chapter_number": rec["chapter_number"],
                            "chapter_title": rec["chapter_title"] or "",
                            "grade": grade or "Ungraded",
                            "grade_color": _reliability_color(grade),
                            "grade_reason": h.get("grade_reason") or "",
                            "sanad_text": h.get("sanad_text") or "",
                            "arabic_text": matn_ar,
                            "english_text": en_txt,
                            "urdu_text": ur_txt,
                            "topics": [t for t in (rec["topics"] or []) if t],
                            "ayahs": ayahs,
                            "isnad_chains": chains,
                        }
                    )
                    if len(hadiths) >= limit:
                        break

        return JSONResponse({"hadiths": hadiths})
    except Exception as exc:
        return JSONResponse({"error": str(exc), "hadiths": []}, status_code=500)


async def api_rawis(request: Request) -> JSONResponse:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable", "rawis": []}, status_code=503)

    search_q = request.query_params.get("q", "").strip().lower()
    color_filter = request.query_params.get("color", "").strip().lower()

    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                records = session.run(
                    """
                    MATCH (r:Rawi)
                    OPTIONAL MATCH (r)-[:NARRATED_TO*0..]->(:Rawi)-[:TRANSMITTED]->(h:Hadith)
                    OPTIONAL MATCH (h)-[:RECORDED_IN]->(b:Book)
                    WITH r,
                         collect(DISTINCT CASE WHEN h IS NOT NULL THEN {
                             uid: h.uid,
                             number: h.number,
                             grade: h.grade,
                             book_title: b.title,
                             preview: left(coalesce(h.english_text, h.arabic_text, ''), 120)
                         } END) AS hadiths
                    RETURN properties(r) AS rawi,
                           [x IN hadiths WHERE x IS NOT NULL] AS hadiths
                    """
                )

                rawis: list[dict[str, Any]] = []
                for rec in records:
                    node = dict(rec["rawi"] or {})
                    hadith_list = rec["hadiths"] or []
                    rel_status = node.get("reliability") or "Unknown"
                    color = _reliability_color(rel_status)
                    if color_filter and color != color_filter:
                        continue
                    name = node.get("name") or node.get("uid", "")
                    if search_q:
                        haystack = " ".join(
                            [name, node.get("kunya", ""), node.get("tribe", ""), node.get("rank", ""), rel_status]
                        ).lower()
                        if search_q not in haystack:
                            continue
                    rawis.append(
                        {
                            "uid": node.get("uid", ""),
                            "name": name,
                            "kunya": node.get("kunya") or "",
                            "father": node.get("father") or "",
                            "tribe": node.get("tribe") or "",
                            "rank": node.get("rank") or "",
                            "tabaqah": node.get("tabaqah") or node.get("rank") or "",
                            "death_year_ah": node.get("death_year_ah"),
                            "reliability": rel_status,
                            "reliability_reason": node.get("reliability_reason") or "",
                            "color": color,
                            "hadith_count": len(hadith_list),
                            "hadiths": hadith_list,
                        }
                    )

        rawis.sort(key=lambda r: (-r["hadith_count"], r["name"]))
        return JSONResponse({"rawis": rawis})
    except Exception as exc:
        return JSONResponse({"error": str(exc), "rawis": []}, status_code=500)


async def api_seed_demo(request: Request) -> JSONResponse:
    """Insert 2 multi-grade demo Hadiths sharing narrators so learners can test Green/Amber/Red trees."""
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable"}, status_code=503)

    demo_items = [
        {
            "book": "Sahih al-Bukhari",
            "uid": "demo_bukhari_hasan_example",
            "number": 52,
            "grade": "Hasan",
            "grade_reason": "Chain contains a Saduq (truthful) narrator with slight memory variation, supported by corroborating chains.",
            "sanad_text": "Umar ibn al-Khattab -> Alqamah ibn Waqqas -> Muhammad ibn Ibrahim -> Example Saduq Narrator",
            "arabic_text": "إِنَّ فِي الْجَسَدِ مُضْغَةً إِذَا صَلَحَتْ صَلَحَ الْجَسَدُ كُلُّهُ",
            "english_text": "Verily, in the body there is a morsel of flesh; if it is sound, the whole body is sound.",
            "urdu_text": "بے شک جسم میں گوشت کا ایک ٹکڑا ہے، اگر وہ درست ہو جائے تو پورا جسم درست ہو جاتا ہے۔",
            "topics": ["Purity of Heart"],
            "isnad": [
                {"uid": "rawi_umar", "name": "Umar ibn al-Khattab", "rank": "Sahabi", "reliability": "Thiqah", "reliability_reason": "Companion of the Prophet (PBUH); all Sahabah are deemed upright (Udool)."},
                {"uid": "rawi_alqamah", "name": "Alqamah ibn Waqqas", "rank": "Tabi'i", "reliability": "Thiqah", "reliability_reason": "Senior Madinan Tabi'i, unanimously graded trustworthy by hadith critics."},
                {"uid": "demo_rawi_saduq", "name": "Sample Saduq Narrator", "kunya": "Abu Salih", "rank": "Atba' al-Tabi'in", "reliability": "Saduq", "reliability_reason": "Truthful in speech, but scholars noted minor imprecision in memorization (Saduq yahim)."},
            ],
        },
        {
            "book": "Kitab al-Ilal (Demo)",
            "uid": "demo_weak_isnad_example",
            "number": 101,
            "grade": "Da'if",
            "grade_reason": "Chain includes a narrator graded weak (Da'if) due to poor retention and uncorroborated reports.",
            "sanad_text": "Umar ibn al-Khattab -> Sample Weak Narrator -> Sample Unknown Link",
            "arabic_text": "اطْلُبُوا الْعِلْمَ وَلَوْ بِالصِّينِ",
            "english_text": "Seek knowledge even if it be in China. (Demo weak-chain illustration)",
            "urdu_text": "علم حاصل کرو خواہ تمہیں چین ہی جانا پڑے۔ (کمزور سند کی مثال)",
            "topics": ["Seeking Knowledge"],
            "isnad": [
                {"uid": "rawi_umar", "name": "Umar ibn al-Khattab", "rank": "Sahabi", "reliability": "Thiqah", "reliability_reason": "Companion of the Prophet (PBUH); unanimously reliable."},
                {"uid": "demo_rawi_daif", "name": "Abu Atikah Tarif ibn Salman (Demo)", "kunya": "Abu Atikah", "rank": "Tabi'i", "reliability": "Da'if", "reliability_reason": "Graded Da'if (weak) by al-Bukhari and al-Nasa'i due to severe errors in transmission."},
                {"uid": "demo_rawi_naqis", "name": "Sample Majhul Narrator (Demo)", "rank": "Later Transmitter", "reliability": "Naqis / Majhul", "reliability_reason": "Narrator identity and precision are unverified (Majhul al-Hal), causing an interruption/defect in the chain."},
            ],
        },
    ]

    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                for item in demo_items:
                    session.run(
                        """
                        MERGE (b:Book {title: $book})
                        MERGE (h:Hadith {uid: $uid})
                        SET h.number = $number,
                            h.grade = $grade,
                            h.grade_reason = $grade_reason,
                            h.sanad_text = $sanad_text,
                            h.arabic_text = $arabic_text,
                            h.english_text = $english_text,
                            h.urdu_text = $urdu_text
                        MERGE (h)-[:RECORDED_IN]->(b)
                        """,
                        **item,
                    )
                    for topic in item["topics"]:
                        session.run(
                            "MATCH (h:Hadith {uid: $uid}) MERGE (t:Topic {name: $topic}) MERGE (h)-[:HAS_TOPIC]->(t)",
                            uid=item["uid"],
                            topic=topic,
                        )
                    chain = item["isnad"]
                    for idx, rawi in enumerate(chain):
                        session.run(
                            """
                            MERGE (r:Rawi {uid: $uid})
                            SET r.name = coalesce(r.name, $name),
                                r.kunya = coalesce(r.kunya, $kunya),
                                r.rank = coalesce(r.rank, $rank),
                                r.reliability = coalesce(r.reliability, $reliability),
                                r.reliability_reason = coalesce(r.reliability_reason, $reliability_reason)
                            """,
                            uid=rawi["uid"],
                            name=rawi["name"],
                            kunya=rawi.get("kunya", ""),
                            rank=rawi.get("rank", ""),
                            reliability=rawi.get("reliability", ""),
                            reliability_reason=rawi.get("reliability_reason", ""),
                        )
                        if idx > 0:
                            session.run(
                                "MATCH (r1:Rawi {uid: $p}), (r2:Rawi {uid: $c}) MERGE (r1)-[:NARRATED_TO]->(r2)",
                                p=chain[idx - 1]["uid"],
                                c=rawi["uid"],
                            )
                    session.run(
                        "MATCH (r:Rawi {uid: $last}), (h:Hadith {uid: $uid}) MERGE (r)-[:TRANSMITTED]->(h)",
                        last=chain[-1]["uid"],
                        uid=item["uid"],
                    )
        return JSONResponse({"seeded": len(demo_items)})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def api_chapters(request: Request) -> JSONResponse:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable", "chapters": []}, status_code=503)

    book_filter = request.query_params.get("book", "").strip()
    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                res = session.run(
                    """
                    MATCH (c:Chapter)-[:CHAPTER_OF]->(b:Book)
                    OPTIONAL MATCH (h:Hadith)-[:IN_CHAPTER]->(c)
                    RETURN c.uid AS uid,
                           c.number AS number,
                           c.title AS title,
                           b.title AS book_title,
                           count(DISTINCT h) AS hadith_count
                    ORDER BY b.title, c.number
                    """
                )
                chapters = [
                    dict(r)
                    for r in res
                    if not book_filter or (r["book_title"] or "").lower() == book_filter.lower()
                ]
        return JSONResponse({"chapters": chapters})
    except Exception as exc:
        return JSONResponse({"error": str(exc), "chapters": []}, status_code=500)


async def api_graph_network(request: Request) -> JSONResponse:
    """Return Rawi-to-Rawi and Rawi-to-Hadith subgraph for interactive canvas visualization."""
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable", "nodes": [], "links": []}, status_code=503)

    limit = max(10, min(200, int(request.query_params.get("limit", "60") or "60")))
    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                rawi_rows = session.run(
                    """
                    MATCH (r:Rawi)
                    OPTIONAL MATCH (r)-[:NARRATED_TO*0..]->(:Rawi)-[:TRANSMITTED]->(h:Hadith)
                    WITH r, count(DISTINCT h) AS hadith_count
                    RETURN r.uid AS uid, r.name AS name, r.reliability AS reliability,
                           r.tabaqah AS tabaqah, hadith_count
                    ORDER BY hadith_count DESC, r.name
                    LIMIT $limit
                    """,
                    limit=limit,
                )
                nodes_map: dict[str, dict[str, Any]] = {}
                rawi_uids: list[str] = []
                for r in rawi_rows:
                    uid = r["uid"]
                    rawi_uids.append(uid)
                    nodes_map[uid] = {
                        "id": uid,
                        "label": r["name"] or uid,
                        "kind": "Rawi",
                        "color": _reliability_color(r["reliability"]),
                        "reliability": r["reliability"] or "Unknown",
                        "hadith_count": r["hadith_count"],
                    }

                links: list[dict[str, str]] = []
                if rawi_uids:
                    rel_rows = session.run(
                        """
                        MATCH (r1:Rawi)-[:NARRATED_TO]->(r2:Rawi)
                        WHERE r1.uid IN $uids AND r2.uid IN $uids
                        RETURN r1.uid AS src, r2.uid AS dst, 'NARRATED_TO' AS type
                        LIMIT 200
                        """,
                        uids=rawi_uids,
                    )
                    for r in rel_rows:
                        links.append({"source": r["src"], "target": r["dst"], "type": r["type"]})

                    tx_rows = session.run(
                        """
                        MATCH (r:Rawi)-[:TRANSMITTED]->(h:Hadith)
                        WHERE r.uid IN $uids
                        RETURN r.uid AS src, h.uid AS hadith_uid, h.number AS num, h.grade AS grade
                        LIMIT 60
                        """,
                        uids=rawi_uids,
                    )
                    for r in tx_rows:
                        h_uid = r["hadith_uid"]
                        if h_uid not in nodes_map:
                            nodes_map[h_uid] = {
                                "id": h_uid,
                                "label": f"#{r['num']}" if r["num"] else h_uid,
                                "kind": "Hadith",
                                "color": "blue",
                                "grade": r["grade"] or "Ungraded",
                                "hadith_count": 1,
                            }
                        links.append({"source": r["src"], "target": h_uid, "type": "TRANSMITTED"})

        return JSONResponse({"nodes": list(nodes_map.values()), "links": links})
    except Exception as exc:
        return JSONResponse({"error": str(exc), "nodes": [], "links": []}, status_code=500)


async def api_import_dataset(request: Request) -> JSONResponse:
    payload = await request.json()
    kind = str(payload.get("kind", "hadith")).strip().lower()
    if kind == "quran":
        surahs_raw = str(payload.get("surahs", "1,98,112,113,114")).strip()
        if surahs_raw.lower() == "all":
            surah_list = list(range(1, 115))
        else:
            surah_list = [int(x.strip()) for x in surahs_raw.split(",") if x.strip().isdigit()]
        job = _enqueue_job(
            f"Quran Import ({len(surah_list)} Surahs)",
            {"surahs": surah_list},
            fn=import_quran_surahs,
        )
        return JSONResponse({"job": job})

    collection = str(payload.get("collection", "nawawi")).strip().lower()
    if collection not in COLLECTION_CATALOG:
        return JSONResponse({"error": f"Unknown collection: {collection}"}, status_code=400)

    sec_val = payload.get("section")
    section = int(sec_val) if sec_val not in (None, "", "all") else None
    lim_val = payload.get("limit")
    limit = int(lim_val) if lim_val not in (None, "", 0) else None

    label = f"Import {COLLECTION_CATALOG[collection]['title']}" + (f" (Section {section})" if section else "")
    job = _enqueue_job(
        label,
        {"collection": collection, "section": section, "limit": limit, "include_urdu": True},
        fn=import_hadith_collection,
    )
    return JSONResponse({"job": job})


async def api_enrich_rawis(request: Request) -> JSONResponse:
    if not _neo4j_tcp_reachable(NEO4J_URI):
        return JSONResponse({"error": "Neo4j port unreachable"}, status_code=503)
    try:
        res = enrich_all_neo4j_rawis(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def api_word_lookup(request: Request) -> JSONResponse:
    word = request.query_params.get("w", "").strip()
    if not word:
        return JSONResponse({"error": "Query parameter 'w' is required."}, status_code=400)
    return JSONResponse(lookup_word_meanings(word))


async def serve_image(request: Request):
    rel_path = request.path_params["path"]
    target = (IMAGES_DIR / rel_path).resolve()
    if IMAGES_DIR.resolve() not in target.parents or not target.is_file():
        return JSONResponse({"error": "Image not found"}, status_code=404)
    return FileResponse(str(target))


routes = [
    Route("/", index_page, methods=["GET"]),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/upload", api_upload, methods=["POST"]),
    Route("/api/process", api_process_existing, methods=["POST"]),
    Route("/api/jobs", api_jobs, methods=["GET"]),
    Route("/api/jobs/{job_id}", api_job_detail, methods=["GET"]),
    Route("/api/books", api_books, methods=["GET"]),
    Route("/api/book-pages", api_book_pages, methods=["GET"]),
    Route("/api/chapters", api_chapters, methods=["GET"]),
    Route("/api/hadiths", api_hadiths, methods=["GET"]),
    Route("/api/rawis", api_rawis, methods=["GET"]),
    Route("/api/graph-network", api_graph_network, methods=["GET"]),
    Route("/api/import-dataset", api_import_dataset, methods=["POST"]),
    Route("/api/enrich-rawis", api_enrich_rawis, methods=["POST"]),
    Route("/api/word-lookup", api_word_lookup, methods=["GET"]),
    Route("/api/seed-demo", api_seed_demo, methods=["POST"]),
    Route("/files/images/{path:path}", serve_image, methods=["GET"]),
]

app = Starlette(debug=False, routes=routes)


def main() -> None:
    ensure_directories()
    host = os.getenv("HADITHGRAPH_HOST", "127.0.0.1")
    port = int(os.getenv("HADITHGRAPH_PORT", "8000"))
    print(f"HadithGraph Book Studio running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
