"""Agent 1: Document Intelligence Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..document_processing.processor import process_uploaded_file
from ..rag.vector_store import index_document_in_rag
from ..safety.guardrails import wrap_untrusted_context
from ..services.llm_service import llm_service
from .base import AgentResult


class DocumentIntelligenceAgent:
    name = "DocumentIntelligenceAgent"

    def run(
        self,
        *,
        doc_id: str,
        user_id: str,
        filename: str,
        file_path: Path,
        file_size_bytes: int,
        force_local_ocr: bool = False,
    ) -> AgentResult:
        processed = process_uploaded_file(
            file_path, user_id=user_id, force_local_ocr=force_local_ocr
        )
        full_text = processed.full_text
        if not full_text.strip():
            return AgentResult(
                agent_name=self.name,
                success=False,
                error="No readable text could be extracted from the uploaded file.",
            )

        summary = ""
        chapters: list[str] = []
        topics_meta: list[dict[str, Any]] = []

        if llm_service.is_configured:
            try:
                prompt = (
                    f"Analyze the uploaded study document '{filename}' ({processed.file_type}).\n"
                    "Return strict JSON with:\n"
                    '- "summary": 2-sentence overview\n'
                    '- "chapters": array of up to 4 chapter/section names\n'
                    '- "topics": array of up to 6 objects, each with:\n'
                    '  - "name": concise topic title (2-4 words)\n'
                    '  - "chapter": matching chapter name\n'
                    '  - "subtopics": array of 1-3 subtopic names\n'
                    '  - "prerequisites": array of 0-2 prerequisite topic names\n\n'
                    + wrap_untrusted_context(full_text[:8000])
                )
                parsed = llm_service.generate_json(
                    prompt,
                    system_instruction="You extract structured curriculum chapters, topics, and prerequisites from untrusted student material. Output strict JSON.",
                    user_id=user_id,
                    temperature=0.2,
                )
                summary = str(parsed.get("summary", "")).strip()
                if isinstance(parsed.get("chapters"), list):
                    chapters = [str(c).strip() for c in parsed["chapters"] if str(c).strip()]
                if isinstance(parsed.get("topics"), list):
                    topics_meta = [t for t in parsed["topics"] if isinstance(t, dict) and t.get("name")]
            except Exception:
                pass

        if not topics_meta:
            summary = summary or (full_text[:240].replace("\n", " ").strip() + "...")
            topics_meta = self._fallback_topics(full_text, filename)
            chapters = chapters or [topics_meta[0].get("chapter", "General")]

        topic_names = [str(t["name"]).strip() for t in topics_meta]
        primary_chapter = chapters[0] if chapters else Path(filename).stem

        with get_conn() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, user_id, filename, file_type, file_path, file_size_bytes,
                    ocr_engine, summary, chapters_json, chunk_count, injection_flags, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    doc_id,
                    user_id,
                    filename,
                    processed.file_type,
                    str(file_path),
                    file_size_bytes,
                    processed.ocr_engine,
                    summary,
                    json.dumps(chapters),
                    processed.total_injection_flags,
                    utc_now_iso(),
                ),
            )

            for t in topics_meta:
                tname = str(t["name"]).strip()
                tchap = str(t.get("chapter") or primary_chapter).strip()
                prereqs = [str(p).strip() for p in t.get("prerequisites", []) if str(p).strip() and str(p).strip() != tname]
                existing = conn.execute(
                    "SELECT id, prerequisites_json FROM topic_mastery WHERE user_id = ? AND topic_name = ?",
                    (user_id, tname),
                ).fetchone()
                if existing:
                    merged = list(dict.fromkeys(json.loads(existing["prerequisites_json"] or "[]") + prereqs))
                    conn.execute(
                        "UPDATE topic_mastery SET prerequisites_json = ?, chapter = ? WHERE id = ?",
                        (json.dumps(merged), tchap, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO topic_mastery (user_id, topic_name, chapter, prerequisites_json, status)
                        VALUES (?, ?, ?, ?, 'unassessed')
                        """,
                        (user_id, tname, tchap, json.dumps(prereqs)),
                    )
                for p in prereqs:
                    if not conn.execute(
                        "SELECT 1 FROM topic_mastery WHERE user_id = ? AND topic_name = ?", (user_id, p)
                    ).fetchone():
                        conn.execute(
                            """
                            INSERT INTO topic_mastery (user_id, topic_name, chapter, prerequisites_json, status)
                            VALUES (?, ?, ?, '[]', 'unassessed')
                            """,
                            (user_id, p, tchap),
                        )

        chunk_count = index_document_in_rag(
            document_id=doc_id,
            user_id=user_id,
            source_name=filename,
            pages=processed.pages,
            chapter=primary_chapter,
            topics=topic_names,
        )

        with get_conn() as conn:
            conn.execute("UPDATE documents SET chunk_count = ? WHERE id = ?", (chunk_count, doc_id))

        write_audit_log(
            actor=self.name,
            action="DOCUMENT_INDEXED",
            status="ok",
            detail=f"Processed '{filename}' ({processed.ocr_engine}, {chunk_count} chunks, {len(topic_names)} topics).",
            user_id=user_id,
            metadata={"document_id": doc_id, "injection_flags": processed.total_injection_flags},
        )

        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "document_id": doc_id,
                "filename": filename,
                "file_type": processed.file_type,
                "ocr_engine": processed.ocr_engine,
                "summary": summary,
                "chapters": chapters,
                "topics": topic_names,
                "chunk_count": chunk_count,
                "injection_flags": processed.total_injection_flags,
            },
        )

    @staticmethod
    def _fallback_topics(text: str, filename: str) -> list[dict[str, Any]]:
        headings = re.findall(r"(?:^|\n)#+\s+([^\n]{3,45})", text)
        if not headings:
            headings = re.findall(r"(?:^|\n)([A-Z][A-Za-z0-9\s]{3,35}):", text)
        clean: list[str] = []
        for h in headings:
            t = re.sub(r"\s+", " ", h).strip(" .:-#")
            if t and t not in clean:
                clean.append(t)
        if not clean:
            clean = [Path(filename).stem.replace("_", " ").replace("-", " ").title() or "Core Study Topic"]
        return [
            {
                "name": t,
                "chapter": Path(filename).stem,
                "subtopics": [],
                "prerequisites": [clean[i - 1]] if i > 0 else [],
            }
            for i, t in enumerate(clean[:4])
        ]
