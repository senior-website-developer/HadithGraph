"""PDF extraction, OCR, local translation, and Neo4j persistence.

This module is the pipeline entry point from the project blueprint. Page rendering,
Tesseract OCR, and NLLB-200 translation live in ``ocr_translate`` and are called
from here so GPU memory is released at the end of each book.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from config import RAW_PDFS_DIR, SCHEMA_PATH, ensure_directories, neo4j_driver
from ocr_translate import get_translator, process_pdf_book


def release_gpu_memory() -> None:
    """Unload the translator and clear cached CUDA memory."""
    get_translator().unload()
    try:
        from embeddings import release_gpu_memory as release_embedding_cache

        release_embedding_cache()
    except Exception:
        pass


def apply_schema(path: Path | None = None) -> dict[str, Any]:
    """Run schema.cypher. A statement that this Neo4j edition rejects is reported and skipped."""
    schema_file = path or SCHEMA_PATH
    statements = [
        part.strip()
        for part in schema_file.read_text(encoding="utf-8").split(";")
        if part.strip() and not part.strip().startswith("//")
    ]
    applied: list[str] = []
    skipped: list[dict[str, str]] = []
    with neo4j_driver() as driver:
        with driver.session() as session:
            for statement in statements:
                # Drop full-line comments so a leading comment does not hide the Cypher.
                lines = [line for line in statement.splitlines() if not line.strip().startswith("//")]
                cypher = "\n".join(lines).strip()
                if not cypher:
                    continue
                try:
                    session.run(cypher)
                    applied.append(cypher.splitlines()[0][:120])
                except Exception as exc:
                    skipped.append({"statement": cypher.splitlines()[0][:120], "error": str(exc)})
    return {"applied": applied, "skipped": skipped}


def ingest_pdf(
    pdf_path: str | Path,
    title: str | None = None,
    author: str = "",
    ocr_lang: str = "ara",
    target_langs: list[str] | None = None,
    dpi: int = 300,
    page_spec: str | None = "all",
    use_embedded_text: bool = False,
    save_to_neo4j: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """Run PDF -> image -> OCR -> NLLB translation -> Book / BookPage writes."""
    try:
        return process_pdf_book(
            pdf_path=pdf_path,
            title=title,
            author=author,
            ocr_lang=ocr_lang,
            target_langs=target_langs,
            dpi=dpi,
            page_spec=page_spec,
            use_embedded_text=use_embedded_text,
            save_to_neo4j=save_to_neo4j,
            progress_cb=progress_cb,
        )
    finally:
        release_gpu_memory()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the Neo4j schema and ingest PDFs (OCR, NLLB-200, BookPage nodes)."
    )
    parser.add_argument("--schema", action="store_true", help="Create uid constraints and text/vector indexes")
    parser.add_argument("--pdf", help="PDF path or file name inside raw_pdfs")
    parser.add_argument("--title", help="Book title override")
    parser.add_argument("--author", default="", help="Book author")
    parser.add_argument("--lang", default="ara", choices=["ara", "urd", "ara+urd", "urd+ara", "eng"])
    parser.add_argument("--targets", default="eng", help="Comma-separated targets: eng, urd, or none")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--pages", default="all")
    parser.add_argument("--use-embedded", action="store_true")
    parser.add_argument("--no-neo4j", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    if args.schema:
        result = apply_schema()
        print(f"Schema statements applied: {len(result['applied'])}")
        for item in result["skipped"]:
            print(f"Skipped: {item['statement']} :: {item['error']}")

    if not args.pdf and not args.schema:
        pdf_files = sorted(RAW_PDFS_DIR.glob("*.pdf"))
    elif args.pdf:
        candidate = Path(args.pdf)
        pdf_files = [candidate if candidate.exists() else RAW_PDFS_DIR / args.pdf]
    else:
        pdf_files = []

    targets = [part.strip() for part in args.targets.split(",") if part.strip()]

    def _log(info: dict[str, Any]) -> None:
        print(f"[{info['stage']}] {info['message']}")

    for pdf_file in pdf_files:
        result = ingest_pdf(
            pdf_path=pdf_file,
            title=args.title,
            author=args.author,
            ocr_lang=args.lang,
            target_langs=targets,
            dpi=args.dpi,
            page_spec=args.pages,
            use_embedded_text=args.use_embedded,
            save_to_neo4j=not args.no_neo4j,
            progress_cb=_log,
        )
        print(f"Done: {result['book']['title']} -> {len(result['pages'])} pages")


if __name__ == "__main__":
    main()
