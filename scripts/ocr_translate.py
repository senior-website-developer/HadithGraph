"""PDF-to-OCR, local GPU NLLB-200 translation, and Neo4j book ingestion pipeline."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz
import pytesseract
import torch
from neo4j import GraphDatabase
from PIL import Image

from config import (
    IMAGES_DIR,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    NLLB_MODEL_NAME,
    OCR_TEXT_DIR,
    RAW_PDFS_DIR,
    TESSERACT_CMD,
    ensure_directories,
)

if Path(TESSERACT_CMD).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

TESS_TO_NLLB = {
    "ara": "arb_Arab",
    "urd": "urd_Arab",
    "eng": "eng_Latn",
    "ara+urd": "arb_Arab",
    "urd+ara": "urd_Arab",
}

TARGET_TO_NLLB = {
    "eng": "eng_Latn",
    "english": "eng_Latn",
    "eng_Latn": "eng_Latn",
    "urd": "urd_Arab",
    "urdu": "urd_Arab",
    "urd_Arab": "urd_Arab",
    "ara": "arb_Arab",
    "arabic": "arb_Arab",
    "arb_Arab": "arb_Arab",
}

ProgressCallback = Callable[[dict[str, Any]], None]


def clean_ocr_text(text: str) -> str:
    """Collapse excess whitespace while preserving Arabic/Urdu script."""
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def slugify_name(name: str) -> str:
    """Return a filesystem- and Neo4j-safe slug with deterministic hash suffix if needed."""
    stem = Path(name).stem.strip()
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
    if ascii_part:
        return f"{ascii_part[:48]}_{digest}"
    return f"book_{digest}"


def parse_page_range(page_spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page specification (e.g. 'all', '1-5', '1,3,5-7') to 0-based indices."""
    if total_pages <= 0:
        return []
    if not page_spec or page_spec.strip().lower() in ("all", "*"):
        return list(range(total_pages))

    indices: set[int] = set()
    for part in page_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            start = max(1, int(bounds[0].strip()))
            end = min(total_pages, int(bounds[1].strip()))
            if start <= end:
                indices.update(range(start - 1, end))
        else:
            page_num = int(token)
            if 1 <= page_num <= total_pages:
                indices.add(page_num - 1)
    return sorted(indices)


class NLLBTranslator:
    """Lazy-loading NLLB-200 translator tuned for 4GB VRAM (GTX 1650)."""

    def __init__(self, model_name: str = NLLB_MODEL_NAME) -> None:
        self.model_name = model_name
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model = model.to(device=self._device, dtype=self._dtype)
        self._model.eval()

    def unload(self) -> None:
        """Release model from GPU/CPU memory."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _split_chunks(self, text: str, max_tokens: int = 340) -> list[str]:
        """Split text by lines/sentences so each chunk stays safely within model limits."""
        paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        if not paragraphs:
            return []

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            token_count = len(self._tokenizer.encode(para, add_special_tokens=False))
            if token_count <= max_tokens:
                if current_tokens + token_count > max_tokens and current:
                    chunks.append("\n".join(current))
                    current = [para]
                    current_tokens = token_count
                else:
                    current.append(para)
                    current_tokens += token_count
            else:
                if current:
                    chunks.append("\n".join(current))
                    current = []
                    current_tokens = 0
                sentences = re.split(r"(?<=[.!?\u061f\u06d4])\s+", para)
                sent_buf: list[str] = []
                sent_tokens = 0
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue
                    sc = len(self._tokenizer.encode(sent, add_special_tokens=False))
                    if sent_tokens + sc > max_tokens and sent_buf:
                        chunks.append(" ".join(sent_buf))
                        sent_buf = [sent]
                        sent_tokens = sc
                    else:
                        sent_buf.append(sent)
                        sent_tokens += sc
                if sent_buf:
                    chunks.append(" ".join(sent_buf))

        if current:
            chunks.append("\n".join(current))
        return chunks

    def translate(self, text: str, src_nllb: str, tgt_nllb: str) -> str:
        """Translate text from src_nllb code to tgt_nllb code."""
        cleaned = (text or "").strip()
        if not cleaned or src_nllb == tgt_nllb:
            return cleaned

        with self._lock:
            self._ensure_loaded()
            self._tokenizer.src_lang = src_nllb
            forced_bos_id = self._tokenizer.convert_tokens_to_ids(tgt_nllb)
            chunks = self._split_chunks(cleaned)
            outputs: list[str] = []

            for chunk in chunks:
                inputs = self._tokenizer(
                    chunk,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                ).to(self._device)
                with torch.inference_mode():
                    generated = self._model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos_id,
                        max_new_tokens=450,
                        num_beams=2,
                    )
                decoded = self._tokenizer.batch_decode(
                    generated, skip_special_tokens=True
                )[0].strip()
                if decoded:
                    outputs.append(decoded)

            if self._device == "cuda":
                torch.cuda.empty_cache()
            return "\n".join(outputs)


_SHARED_TRANSLATOR = NLLBTranslator()


def get_translator() -> NLLBTranslator:
    """Return process-wide lazy translator instance."""
    return _SHARED_TRANSLATOR


def render_and_ocr_pdf(
    pdf_path: Path,
    book_slug: str,
    ocr_lang: str = "ara",
    dpi: int = 300,
    page_spec: str | None = None,
    use_embedded_text: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Render PDF pages to PNG and extract text via PyMuPDF/Tesseract."""
    ensure_directories()
    book_img_dir = IMAGES_DIR / book_slug
    book_txt_dir = OCR_TEXT_DIR / book_slug
    book_img_dir.mkdir(parents=True, exist_ok=True)
    book_txt_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    page_indices = parse_page_range(page_spec, total_pages)
    if not page_indices:
        doc.close()
        return total_pages, []

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[dict[str, Any]] = []

    try:
        for pos, page_idx in enumerate(page_indices, start=1):
            page_num = page_idx + 1
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY, alpha=False)
            img_path = book_img_dir / f"page_{page_num:04d}.png"
            pix.save(str(img_path))

            extracted = ""
            ocr_method = f"tesseract:{ocr_lang}"
            if use_embedded_text:
                embedded = clean_ocr_text(page.get_text("text") or "")
                if len(embedded) >= 20:
                    extracted = embedded
                    ocr_method = "pymupdf:embedded"

            if not extracted:
                with Image.open(img_path) as img:
                    raw_ocr = pytesseract.image_to_string(
                        img, lang=ocr_lang, config="--psm 6"
                    )
                extracted = clean_ocr_text(raw_ocr)

            txt_path = book_txt_dir / f"page_{page_num:04d}.txt"
            txt_path.write_text(extracted, encoding="utf-8")

            pages.append(
                {
                    "page_number": page_num,
                    "image_path": str(img_path),
                    "image_rel": f"/files/images/{book_slug}/page_{page_num:04d}.png",
                    "ocr_text_path": str(txt_path),
                    "original_text": extracted,
                    "english_text": "",
                    "urdu_text": "",
                    "ocr_method": ocr_method,
                    "char_count": len(extracted),
                }
            )

            if progress_cb:
                progress_cb(
                    {
                        "stage": "ocr",
                        "current": pos,
                        "total": len(page_indices),
                        "page_number": page_num,
                        "message": f"OCR page {page_num} ({pos}/{len(page_indices)})",
                    }
                )
    finally:
        doc.close()

    return total_pages, pages


def ingest_book_to_neo4j(
    book_meta: dict[str, Any],
    pages: list[dict[str, Any]],
    uri: str = NEO4J_URI,
    user: str = NEO4J_USER,
    password: str = NEO4J_PASSWORD,
) -> dict[str, Any]:
    """Upsert a Book node and linked BookPage nodes into Neo4j."""
    now_iso = datetime.now(timezone.utc).isoformat()

    def _write_tx(tx) -> None:
        tx.run(
            """
            MERGE (b:Book {title: $title})
            SET b.uid = coalesce(b.uid, $uid),
                b.slug = $slug,
                b.author = $author,
                b.source_language = $source_language,
                b.ocr_language = $ocr_language,
                b.file_name = $file_name,
                b.pdf_path = $pdf_path,
                b.total_pages = $total_pages,
                b.processed_pages = $processed_pages,
                b.updated_at = $updated_at,
                b.created_at = coalesce(b.created_at, $updated_at)
            """,
            title=book_meta["title"],
            uid=book_meta["uid"],
            slug=book_meta["slug"],
            author=book_meta.get("author", ""),
            source_language=book_meta.get("source_language", ""),
            ocr_language=book_meta.get("ocr_language", ""),
            file_name=book_meta["file_name"],
            pdf_path=book_meta["pdf_path"],
            total_pages=book_meta["total_pages"],
            processed_pages=len(pages),
            updated_at=now_iso,
        )

        prev_uid: str | None = None
        for page in pages:
            page_uid = f"{book_meta['uid']}_p{page['page_number']:04d}"
            tx.run(
                """
                MATCH (b:Book {title: $book_title})
                MERGE (p:BookPage {uid: $page_uid})
                SET p.book_uid = $book_uid,
                    p.book_title = $book_title,
                    p.page_number = $page_number,
                    p.image_path = $image_path,
                    p.source_image = $image_path,
                    p.ocr_text_path = $ocr_text_path,
                    p.original_text = $original_text,
                    p.arabic_text = CASE
                        WHEN $ocr_language STARTS WITH 'ara' THEN $original_text
                        ELSE coalesce(p.arabic_text, '')
                    END,
                    p.english_text = $english_text,
                    p.urdu_text = CASE
                        WHEN $ocr_language STARTS WITH 'urd' AND $urdu_text = '' THEN $original_text
                        ELSE $urdu_text
                    END,
                    p.ocr_method = $ocr_method,
                    p.char_count = $char_count,
                    p.updated_at = $updated_at
                MERGE (p)-[:PART_OF]->(b)
                """,
                book_title=book_meta["title"],
                book_uid=book_meta["uid"],
                page_uid=page_uid,
                page_number=page["page_number"],
                image_path=page["image_path"],
                ocr_text_path=page["ocr_text_path"],
                original_text=page["original_text"],
                english_text=page.get("english_text", ""),
                urdu_text=page.get("urdu_text", ""),
                ocr_method=page.get("ocr_method", ""),
                char_count=page["char_count"],
                updated_at=now_iso,
                ocr_language=book_meta.get("ocr_language") or "",
            )
            if prev_uid is not None:
                tx.run(
                    """
                    MATCH (p1:BookPage {uid: $prev_uid}), (p2:BookPage {uid: $curr_uid})
                    MERGE (p1)-[:NEXT_PAGE]->(p2)
                    """,
                    prev_uid=prev_uid,
                    curr_uid=page_uid,
                )
            prev_uid = page_uid

    with GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5.0) as driver:
        with driver.session() as session:
            session.execute_write(_write_tx)

    return {"book_uid": book_meta["uid"], "title": book_meta["title"], "pages_saved": len(pages)}


def process_pdf_book(
    pdf_path: str | Path,
    title: str | None = None,
    author: str = "",
    ocr_lang: str = "ara",
    target_langs: list[str] | None = None,
    dpi: int = 300,
    page_spec: str | None = "all",
    use_embedded_text: bool = False,
    save_to_neo4j: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """End-to-end PDF -> PNG -> OCR -> NLLB translation -> Neo4j ingestion."""
    ensure_directories()
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    book_title = (title or "").strip() or pdf_file.stem
    book_slug = slugify_name(book_title)
    book_uid = f"book_{book_slug}"

    if progress_cb:
        progress_cb(
            {
                "stage": "starting",
                "current": 0,
                "total": 1,
                "message": f"Opening {pdf_file.name}...",
            }
        )

    total_pages, pages = render_and_ocr_pdf(
        pdf_path=pdf_file,
        book_slug=book_slug,
        ocr_lang=ocr_lang,
        dpi=dpi,
        page_spec=page_spec,
        use_embedded_text=use_embedded_text,
        progress_cb=progress_cb,
    )

    normalized_targets: list[str] = []
    for t in target_langs or []:
        t_clean = t.strip()
        if not t_clean or t_clean.lower() == "none":
            continue
        code = TARGET_TO_NLLB.get(t_clean, TARGET_TO_NLLB.get(t_clean.lower()))
        if code and code not in normalized_targets:
            normalized_targets.append(code)

    src_nllb = TESS_TO_NLLB.get(ocr_lang, "arb_Arab")

    if normalized_targets and pages:
        translator = get_translator()
        if progress_cb:
            progress_cb(
                {
                    "stage": "loading_model",
                    "current": 0,
                    "total": len(pages),
                    "message": f"Loading {NLLB_MODEL_NAME} on {translator._device}...",
                }
            )
        for idx, page in enumerate(pages, start=1):
            text = page["original_text"]
            if "eng_Latn" in normalized_targets and text:
                page["english_text"] = translator.translate(text, src_nllb, "eng_Latn")
            if "urd_Arab" in normalized_targets and text:
                if src_nllb == "urd_Arab":
                    page["urdu_text"] = text
                else:
                    page["urdu_text"] = translator.translate(text, src_nllb, "urd_Arab")

            if progress_cb:
                progress_cb(
                    {
                        "stage": "translate",
                        "current": idx,
                        "total": len(pages),
                        "page_number": page["page_number"],
                        "message": f"Translated page {page['page_number']} ({idx}/{len(pages)})",
                    }
                )

    book_meta = {
        "uid": book_uid,
        "slug": book_slug,
        "title": book_title,
        "author": author.strip(),
        "source_language": src_nllb,
        "ocr_language": ocr_lang,
        "file_name": pdf_file.name,
        "pdf_path": str(pdf_file),
        "total_pages": total_pages,
        "processed_pages": len(pages),
    }

    manifest_path = OCR_TEXT_DIR / book_slug / "book_manifest.json"
    manifest_path.write_text(
        json.dumps({"book": book_meta, "pages": pages}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    neo4j_result = None
    if save_to_neo4j and pages:
        if progress_cb:
            progress_cb(
                {
                    "stage": "neo4j",
                    "current": len(pages),
                    "total": len(pages),
                    "message": f"Saving {len(pages)} pages to Neo4j...",
                }
            )
        neo4j_result = ingest_book_to_neo4j(book_meta, pages)

    result = {
        "book": book_meta,
        "pages": pages,
        "manifest_path": str(manifest_path),
        "neo4j": neo4j_result,
    }

    if progress_cb:
        progress_cb(
            {
                "stage": "done",
                "current": len(pages),
                "total": len(pages),
                "message": f"Completed '{book_title}' ({len(pages)} pages)",
            }
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PDF-to-OCR (Tesseract), local GPU NLLB-200 translation, and Neo4j book ingestion."
    )
    parser.add_argument(
        "--pdf",
        help="Path or filename in raw_pdfs. If omitted, processes all PDFs in D:\\HadithGraph\\raw_pdfs.",
    )
    parser.add_argument("--title", help="Book title override (default: PDF filename stem)")
    parser.add_argument("--author", default="", help="Book author")
    parser.add_argument(
        "--lang",
        default="ara",
        choices=["ara", "urd", "ara+urd", "urd+ara", "eng"],
        help="Tesseract OCR language pack",
    )
    parser.add_argument(
        "--targets",
        default="eng",
        help="Comma-separated translation targets: eng, urd, or none (default: eng)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI (default: 300)")
    parser.add_argument(
        "--pages",
        default="all",
        help="1-based page range such as '1-5' or 'all' (default: all)",
    )
    parser.add_argument(
        "--use-embedded",
        action="store_true",
        help="Use embedded PDF text when available before falling back to Tesseract OCR",
    )
    parser.add_argument(
        "--no-neo4j",
        action="store_true",
        help="Skip Neo4j ingestion (write local PNG/TXT/JSON only)",
    )
    args = parser.parse_args()

    ensure_directories()
    if args.pdf:
        candidate = Path(args.pdf)
        if not candidate.exists():
            candidate = RAW_PDFS_DIR / args.pdf
        pdf_files = [candidate]
    else:
        pdf_files = sorted(RAW_PDFS_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {RAW_PDFS_DIR}")
        return

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    def _print_progress(info: dict[str, Any]) -> None:
        print(f"[{info['stage']}] {info['message']}")

    for pdf_file in pdf_files:
        res = process_pdf_book(
            pdf_path=pdf_file,
            title=args.title if args.pdf else None,
            author=args.author,
            ocr_lang=args.lang,
            target_langs=targets,
            dpi=args.dpi,
            page_spec=args.pages,
            use_embedded_text=args.use_embedded,
            save_to_neo4j=not args.no_neo4j,
            progress_cb=_print_progress,
        )
        print(
            f"Done: {res['book']['title']} -> {len(res['pages'])} pages | manifest: {res['manifest_path']}"
        )


if __name__ == "__main__":
    main()
