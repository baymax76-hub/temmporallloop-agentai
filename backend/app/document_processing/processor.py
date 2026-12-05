"""Multi-format document extractor using PyMuPDF, python-pptx, python-docx, and OCR."""

from __future__ import annotations

import io
import mimetypes
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import docx
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from pptx import Presentation

from ..configuration import settings as cfg
from ..safety.guardrails import sanitize_untrusted_text
from ..services.llm_service import llm_service

_easyocr_reader = None


def _get_easyocr():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr

        _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easyocr_reader


@dataclass
class ExtractedPage:
    page_ref: str
    text: str
    injection_flags: int = 0


@dataclass
class ProcessedDocument:
    file_type: str
    ocr_engine: str
    pages: list[ExtractedPage]
    total_injection_flags: int

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"[{p.page_ref}]\n{p.text}" for p in self.pages if p.text.strip())


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _run_ocr(
    image_bytes: bytes,
    mime_type: str,
    hint: str,
    user_id: str,
    force_local_ocr: bool = False,
) -> tuple[str, str]:
    if not force_local_ocr and llm_service.is_configured:
        try:
            text = llm_service.ocr_image(
                image_bytes=image_bytes, mime_type=mime_type, hint=hint, user_id=user_id
            )
            if text.strip():
                return text.strip(), "gemini_vision_ocr"
        except Exception:
            pass

    if cfg.settings.enable_easyocr_fallback:
        reader = _get_easyocr()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        res = reader.readtext(np.array(img))
        lines = [txt.strip() for _bbox, txt, _conf in res if txt.strip()]
        if lines:
            return "\n".join(lines), "easyocr_local"

    return "", "ocr_unavailable"


def process_uploaded_file(
    file_path: Path,
    user_id: str = "system",
    force_local_ocr: bool = False,
) -> ProcessedDocument:
    ext = file_path.suffix.lower()
    raw_pages: list[tuple[str, str]] = []
    file_type = "text"
    ocr_engine = "plain_text"

    if ext in IMAGE_EXTS:
        file_type = "image"
        mime = mimetypes.guess_type(file_path.name)[0] or "image/png"
        text, ocr_engine = _run_ocr(
            file_path.read_bytes(),
            mime,
            f"handwritten or photographed study note {file_path.name}",
            user_id=user_id,
            force_local_ocr=force_local_ocr,
        )
        raw_pages.append(("Image OCR", text))

    elif ext == ".pdf":
        file_type = "pdf"
        raw_pages, ocr_engine = _extract_pdf_pymupdf(
            file_path, user_id=user_id, force_local_ocr=force_local_ocr
        )

    elif ext == ".pptx":
        file_type = "pptx"
        ocr_engine = "python_pptx"
        prs = Presentation(str(file_path))
        for idx, slide in enumerate(prs.slides, start=1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    parts.append(shape.text_frame.text.strip())
                if shape.has_table:
                    for row in shape.table.rows:
                        row_txt = " | ".join(c.text.strip() for c in row.cells)
                        if row_txt.strip(" |"):
                            parts.append(row_txt)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"Speaker Notes: {notes}")
            if parts:
                raw_pages.append((f"Slide {idx}", "\n".join(parts)))

    elif ext == ".docx":
        file_type = "docx"
        ocr_engine = "python_docx"
        document = docx.Document(str(file_path))
        lines = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells)
                if row_txt.strip(" |"):
                    lines.append(row_txt)
        raw_pages.append(("Document", "\n".join(lines)))

    elif ext in {".txt", ".md"}:
        file_type = "text"
        ocr_engine = "plain_text"
        raw_pages.append(("Notes", file_path.read_text(encoding="utf-8", errors="ignore")))

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    sanitized_pages: list[ExtractedPage] = []
    total_flags = 0
    for ref, txt in raw_pages:
        cleaned, flags = sanitize_untrusted_text(txt, source_name=f"{file_path.name}:{ref}")
        total_flags += flags
        if cleaned.strip():
            sanitized_pages.append(ExtractedPage(page_ref=ref, text=cleaned, injection_flags=flags))

    return ProcessedDocument(
        file_type=file_type,
        ocr_engine=ocr_engine,
        pages=sanitized_pages,
        total_injection_flags=total_flags,
    )


def _extract_pdf_pymupdf(
    file_path: Path, user_id: str, force_local_ocr: bool
) -> tuple[list[tuple[str, str]], str]:
    page_slots: dict[int, tuple[str, str]] = {}
    ocr_jobs: list[tuple[int, bytes, str]] = []
    used_ocr = False

    doc = fitz.open(str(file_path))
    try:
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if len(text) >= 40:
                page_slots[idx] = (f"Page {idx}", text)
            else:
                pix = page.get_pixmap(dpi=150)
                ocr_jobs.append((idx, pix.tobytes("png"), text))
    finally:
        doc.close()

    if ocr_jobs:
        def _ocr_job(job: tuple[int, bytes, str]):
            p_idx, img_bytes, fallback_txt = job
            ocr_txt, _eng = _run_ocr(
                img_bytes,
                "image/png",
                f"scanned PDF page {p_idx} of {file_path.name}",
                user_id=user_id,
                force_local_ocr=force_local_ocr,
            )
            return p_idx, ocr_txt, fallback_txt

        with ThreadPoolExecutor(max_workers=min(4, len(ocr_jobs))) as pool:
            for p_idx, ocr_txt, fallback_txt in pool.map(_ocr_job, ocr_jobs):
                if ocr_txt.strip():
                    used_ocr = True
                    page_slots[p_idx] = (f"Page {p_idx} (OCR)", ocr_txt)
                elif fallback_txt:
                    page_slots[p_idx] = (f"Page {p_idx}", fallback_txt)

    ordered = [page_slots[k] for k in sorted(page_slots)]
    engine = "pymupdf+ocr" if used_ocr else "pymupdf"
    return ordered, engine
