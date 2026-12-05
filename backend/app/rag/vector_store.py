"""ChromaDB persistent vector store with semantic chunking and SQLite lexical fallback."""

from __future__ import annotations

import json
import math
import re
import uuid
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import numpy as np

from ..configuration import settings as cfg
from ..database.db import get_conn, utc_now_iso
from ..document_processing.processor import ExtractedPage

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_chroma_clients: dict[str, Any] = {}


class LocalSubwordEmbeddingFunction(EmbeddingFunction[Documents]):
    """Zero-download deterministic 384-dim word + character-trigram vector embedder for ChromaDB."""

    DIM = 384

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        vectors: list[list[float]] = []
        for text in input:
            vec = np.zeros(self.DIM, dtype=np.float32)
            tokens = TOKEN_RE.findall((text or "").lower())
            for tok in tokens:
                # Word feature (deterministic crc32 across restarts)
                h1 = zlib.crc32(tok.encode("utf-8")) % self.DIM
                vec[h1] += 2.0
                # Character trigram features for morphological matching
                padded = f"^{tok}$"
                for i in range(max(1, len(padded) - 2)):
                    tri = padded[i : i + 3]
                    h2 = zlib.crc32(tri.encode("utf-8")) % self.DIM
                    vec[h2] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            vectors.append(vec.tolist())
        return vectors


_EMBED_FN = LocalSubwordEmbeddingFunction()


def _get_collection(chroma_dir: Path | None = None):
    target = str((chroma_dir or cfg.CHROMA_DIR).resolve())
    if target not in _chroma_clients:
        _chroma_clients[target] = chromadb.PersistentClient(path=target)
    return _chroma_clients[target].get_or_create_collection(
        name="learnmate_study_chunks",
        embedding_function=_EMBED_FN,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_pages(
    pages: list[ExtractedPage], max_chars: int = 850, overlap_chars: int = 120
) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for p in pages:
        text = p.text.strip()
        if not text:
            continue
        if len(text) <= max_chars:
            chunks.append((p.page_ref, text))
            continue
        paragraphs = [para.strip() for para in re.split(r"\n{2,}", text) if para.strip()]
        buf = ""
        for para in paragraphs:
            if len(para) > max_chars:
                if buf:
                    chunks.append((p.page_ref, buf.strip()))
                    buf = ""
                start = 0
                while start < len(para):
                    end = min(start + max_chars, len(para))
                    chunks.append((p.page_ref, para[start:end].strip()))
                    if end == len(para):
                        break
                    start = max(0, end - overlap_chars)
            elif len(buf) + len(para) + 2 <= max_chars:
                buf = f"{buf}\n\n{para}".strip()
            else:
                if buf:
                    chunks.append((p.page_ref, buf.strip()))
                tail = buf[-overlap_chars:] if buf else ""
                buf = f"{tail}\n\n{para}".strip()
        if buf:
            chunks.append((p.page_ref, buf.strip()))
    return chunks


def index_document_in_rag(
    document_id: str,
    user_id: str,
    source_name: str,
    pages: list[ExtractedPage],
    chapter: str = "",
    topics: list[str] | None = None,
    chroma_dir: Path | None = None,
) -> int:
    pairs = chunk_pages(pages)
    if not pairs:
        return 0

    now = utc_now_iso()
    topic_list = topics or []
    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []

    with get_conn() as conn:
        for page_ref, content in pairs:
            cid = str(uuid.uuid4())
            matched = [t for t in topic_list if t.lower() in content.lower()] or topic_list[:3]
            conn.execute(
                """
                INSERT INTO document_chunks (
                    id, document_id, user_id, source_name, page_ref, chapter, content, topics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, document_id, user_id, source_name, page_ref, chapter, content, json.dumps(matched), now),
            )
            ids.append(cid)
            docs.append(content)
            metas.append(
                {
                    "document_id": document_id,
                    "user_id": user_id,
                    "source_name": source_name,
                    "page_ref": page_ref,
                    "chapter": chapter,
                    "topics": ", ".join(matched),
                }
            )

    try:
        collection = _get_collection(chroma_dir)
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    except Exception:
        # ChromaDB embedding model download could fail in strict offline environments; SQLite chunks remain searchable
        pass

    return len(pairs)


def delete_document_from_rag(document_id: str, chroma_dir: Path | None = None) -> None:
    try:
        collection = _get_collection(chroma_dir)
        collection.delete(where={"document_id": document_id})
    except Exception:
        pass


def retrieve_relevant_chunks(
    user_id: str,
    query: str,
    top_k: int = 5,
    chapter: str | None = None,
    topic_filter: str | None = None,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve grounded chunks via ChromaDB vector search blended with TF-IDF lexical fallback."""
    results_map: dict[str, dict[str, Any]] = {}

    try:
        collection = _get_collection(chroma_dir)
        where_filter: dict[str, Any] = {"user_id": user_id}
        if chapter:
            where_filter = {"$and": [{"user_id": user_id}, {"chapter": chapter}]}
        q_res = collection.query(
            query_texts=[f"{topic_filter or ''} {query}".strip()],
            n_results=top_k,
            where=where_filter,
        )
        ids = (q_res.get("ids") or [[]])[0]
        docs = (q_res.get("documents") or [[]])[0]
        metas = (q_res.get("metadatas") or [[]])[0]
        dists = (q_res.get("distances") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            results_map[cid] = {
                "chunk_id": cid,
                "document_id": meta.get("document_id", ""),
                "source_name": meta.get("source_name", "Study Note"),
                "page_ref": meta.get("page_ref", "Section"),
                "chapter": meta.get("chapter", ""),
                "content": doc,
                "score": round(sim, 3),
            }
    except Exception:
        pass

    # Lexical TF-IDF supplement / fallback over user's SQLite chunks
    with get_conn() as conn:
        sql = "SELECT * FROM document_chunks WHERE user_id = ?"
        params: list[Any] = [user_id]
        if chapter:
            sql += " AND lower(chapter) = lower(?)"
            params.append(chapter)
        rows = conn.execute(sql, params).fetchall()

    if rows:
        q_toks = Counter(TOKEN_RE.findall(f"{topic_filter or ''} {query}".lower()))
        df: Counter[str] = Counter()
        toks_list = []
        for r in rows:
            toks = TOKEN_RE.findall((r["content"] + " " + r["topics_json"]).lower())
            toks_list.append(toks)
            df.update(set(toks))
        n = len(rows)
        for r, toks in zip(rows, toks_list):
            dc = Counter(toks)
            lex = sum(
                min(qt, 3) * (1 + math.log(dc[t])) * (math.log((n + 1) / (df[t] + 1)) + 1)
                for t, qt in q_toks.items()
                if t in dc
            )
            lex_norm = 1.0 - math.exp(-lex / 8.0)
            cid = r["id"]
            if cid in results_map:
                results_map[cid]["score"] = round(0.65 * results_map[cid]["score"] + 0.35 * lex_norm, 3)
            else:
                results_map[cid] = {
                    "chunk_id": cid,
                    "document_id": r["document_id"],
                    "source_name": r["source_name"],
                    "page_ref": r["page_ref"],
                    "chapter": r["chapter"],
                    "content": r["content"],
                    "score": round(lex_norm, 3),
                }

    ranked = sorted(results_map.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]
