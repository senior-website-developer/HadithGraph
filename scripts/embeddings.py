"""BAAI/bge-m3 dense embeddings for semantic (mafhoom) Hadith retrieval.

Vectors are L2-normalized CLS embeddings. Similarity is cosine, which equals the
dot product after normalization. The model is loaded on first use and GPU memory
is released between batches.
"""

from __future__ import annotations

import argparse
import gc
import threading
from typing import Any

import numpy as np
import torch

from config import BGE_MODEL_NAME, EMBEDDING_DIMS, neo4j_driver

_LOCK = threading.Lock()
_TOKENIZER = None
_MODEL = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def release_gpu_memory() -> None:
    """Drop cached CUDA blocks after a batch."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_model():
    global _TOKENIZER, _MODEL
    if _MODEL is not None and _TOKENIZER is not None:
        return _TOKENIZER, _MODEL
    from transformers import AutoModel, AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
    model = AutoModel.from_pretrained(BGE_MODEL_NAME)
    dtype = torch.float16 if _DEVICE == "cuda" else torch.float32
    _MODEL = model.to(device=_DEVICE, dtype=dtype)
    _MODEL.eval()
    return _TOKENIZER, _MODEL


def unload_model() -> None:
    """Release the embedding model from memory."""
    global _TOKENIZER, _MODEL
    with _LOCK:
        _TOKENIZER = None
        _MODEL = None
        release_gpu_memory()


def encode_texts(texts: list[str], batch_size: int = 4, max_length: int = 512) -> np.ndarray:
    """Return a float32 array of shape (n, 1024), one normalized vector per text."""
    cleaned = [(text or "").strip() for text in texts]
    if not cleaned:
        return np.zeros((0, EMBEDDING_DIMS), dtype=np.float32)

    vectors: list[np.ndarray] = []
    with _LOCK:
        tokenizer, model = _ensure_model()
        for start in range(0, len(cleaned), batch_size):
            batch = cleaned[start : start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(_DEVICE)
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state[:, 0]
                hidden = torch.nn.functional.normalize(hidden.float(), p=2, dim=1)
            vectors.append(hidden.detach().cpu().numpy().astype(np.float32))
            del inputs, hidden
            if _DEVICE == "cuda":
                torch.cuda.empty_cache()

    return np.vstack(vectors)


def _cosine_topk(query: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    if matrix.size == 0:
        return []
    scores = matrix @ query
    k = min(k, scores.shape[0])
    # argpartition then sort the short head so ties stay stable enough for retrieval.
    index = np.argpartition(-scores, k - 1)[:k]
    ordered = index[np.argsort(-scores[index])]
    return [(int(i), float(scores[i])) for i in ordered]


def store_hadith_embeddings(
    limit: int | None = None,
    batch_size: int = 4,
    only_missing: bool = True,
) -> dict[str, int]:
    """Encode Hadith text and write ``embedding`` plus ``embedding_model`` onto each node."""
    where = "WHERE h.embedding IS NULL" if only_missing else ""
    limit_clause = f"LIMIT {int(limit)}" if limit else ""
    with neo4j_driver() as driver:
        with driver.session() as session:
            rows = list(
                session.run(
                    f"""
                    MATCH (h:Hadith)
                    {where}
                    RETURN h.uid AS uid,
                           coalesce(h.arabic_text, '') AS arabic_text,
                           coalesce(h.english_text, '') AS english_text,
                           coalesce(h.urdu_text, '') AS urdu_text
                    {limit_clause}
                    """
                )
            )

    pending = []
    for row in rows:
        text = "\n".join(
            part for part in (row["arabic_text"], row["english_text"], row["urdu_text"]) if part.strip()
        ).strip()
        if text:
            pending.append({"uid": row["uid"], "text": text})

    stored = 0
    with neo4j_driver() as driver:
        with driver.session() as session:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                matrix = encode_texts([item["text"] for item in chunk], batch_size=batch_size)
                payload = [
                    {"uid": item["uid"], "embedding": vector.tolist()}
                    for item, vector in zip(chunk, matrix)
                ]
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (h:Hadith {uid: row.uid})
                    SET h.embedding = row.embedding,
                        h.embedding_model = $model
                    """,
                    rows=payload,
                    model=BGE_MODEL_NAME,
                )
                stored += len(payload)
                release_gpu_memory()

    return {"candidates": len(rows), "embedded": stored, "model": BGE_MODEL_NAME}


def search_similar(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Embed ``query`` and return the top-k Hadith nodes by cosine similarity."""
    if k < 1:
        raise ValueError("k must be at least 1")
    query_vec = encode_texts([query])[0]

    with neo4j_driver() as driver:
        with driver.session() as session:
            try:
                records = list(
                    session.run(
                        """
                        CALL db.index.vector.queryNodes('hadith_embedding', $k, $vector)
                        YIELD node, score
                        RETURN node.uid AS uid,
                               node.number AS number,
                               node.grade AS grade,
                               node.arabic_text AS arabic_text,
                               node.english_text AS english_text,
                               node.urdu_text AS urdu_text,
                               score
                        """,
                        k=k,
                        vector=query_vec.tolist(),
                    )
                )
                if records:
                    return [_hit(record, float(record["score"])) for record in records]
            except Exception:
                records = []

            stored = list(
                session.run(
                    """
                    MATCH (h:Hadith)
                    WHERE h.embedding IS NOT NULL
                    RETURN h.uid AS uid,
                           h.number AS number,
                           h.grade AS grade,
                           h.arabic_text AS arabic_text,
                           h.english_text AS english_text,
                           h.urdu_text AS urdu_text,
                           h.embedding AS embedding
                    """
                )
            )

    if not stored:
        return []
    matrix = np.asarray([row["embedding"] for row in stored], dtype=np.float32)
    hits = []
    for index, score in _cosine_topk(query_vec, matrix, k):
        hits.append(_hit(stored[index], score))
    return hits


def _hit(row: Any, score: float) -> dict[str, Any]:
    return {
        "uid": row["uid"],
        "number": row["number"],
        "grade": row["grade"],
        "arabic_text": row["arabic_text"] or "",
        "english_text": row["english_text"] or "",
        "urdu_text": row["urdu_text"] or "",
        "score": round(score, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed Hadith text with BAAI/bge-m3 and search by cosine similarity.")
    parser.add_argument("--index", action="store_true", help="Compute and store embeddings")
    parser.add_argument("--limit", type=int, help="Maximum Hadith nodes to embed")
    parser.add_argument("--rebuild", action="store_true", help="Re-embed nodes that already have a vector")
    parser.add_argument("--query", help="Natural-language or Arabic query")
    parser.add_argument("-k", type=int, default=5, help="Number of neighbors to return")
    args = parser.parse_args()

    if args.index:
        print(store_hadith_embeddings(limit=args.limit, only_missing=not args.rebuild))
    if args.query:
        for hit in search_similar(args.query, k=args.k):
            preview = (hit["english_text"] or hit["arabic_text"])[:140].replace("\n", " ")
            print(f"{hit['score']:.4f}  {hit['uid']}  {preview}")
    if not args.index and not args.query:
        parser.print_help()


if __name__ == "__main__":
    main()
