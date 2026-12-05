"""Document upload, processing, library, and inline preview routes."""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..agents.document_agent import DocumentIntelligenceAgent
from ..configuration import settings as cfg
from ..database.db import get_conn
from ..rag.vector_store import delete_document_from_rag
from ..safety.auth import get_current_user
from ..safety.guardrails import enforce_rate_limit, validate_upload_file

router = APIRouter(prefix="/api/documents", tags=["documents"])
_doc_agent = DocumentIntelligenceAgent()


@router.post("/upload")
async def upload_and_process(
    files: list[UploadFile] = File(...),
    force_local_ocr: bool = Form(False),
    user=Depends(get_current_user),
):
    enforce_rate_limit(user["id"], scope="upload")
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    ingested = []
    errors = []
    for f in files:
        raw_bytes = await f.read()
        try:
            safe_name = validate_upload_file(f.filename or "", len(raw_bytes))
            doc_id = str(uuid.uuid4())
            dest = cfg.UPLOAD_DIR / f"{doc_id}_{safe_name}"
            dest.write_bytes(raw_bytes)
            res = _doc_agent.run(
                doc_id=doc_id,
                user_id=user["id"],
                filename=safe_name,
                file_path=dest,
                file_size_bytes=len(raw_bytes),
                force_local_ocr=force_local_ocr,
            )
            if not res.success:
                dest.unlink(missing_ok=True)
                errors.append({"filename": safe_name, "error": res.error})
            else:
                ingested.append(res.data)
        except HTTPException as exc:
            errors.append({"filename": f.filename or "unknown", "error": exc.detail})
        except Exception as exc:
            errors.append({"filename": f.filename or "unknown", "error": str(exc)})

    if not ingested and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])
    return {"ingested": ingested, "errors": errors}


@router.get("")
def list_documents(user=Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC",
            (user["id"],),
        ).fetchall()
    docs = []
    for r in rows:
        d = dict(r)
        d["chapters"] = json.loads(d.pop("chapters_json", "[]") or "[]")
        fp = Path(d["file_path"])
        d["preview_url"] = f"/api/documents/file/{fp.name}" if fp.exists() else None
        docs.append(d)
    return {"documents": docs}


@router.get("/file/{stored_name}")
def serve_document_file(stored_name: str):
    safe = Path(stored_name).name
    target = cfg.UPLOAD_DIR / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    media = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return FileResponse(target, media_type=media, headers={"Content-Disposition": f'inline; filename="{safe}"'})


@router.delete("/{doc_id}")
def delete_document(doc_id: str, user=Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT file_path FROM documents WHERE id = ? AND user_id = ?",
            (doc_id, user["id"]),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found.")
        fp = Path(row["file_path"])
        conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    delete_document_from_rag(doc_id)
    fp.unlink(missing_ok=True)
    return {"status": "deleted", "document_id": doc_id}
