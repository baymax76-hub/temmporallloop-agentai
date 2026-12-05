# LearnMate AI — Architecture & Safety Documentation

## 1. End-to-End Pipeline
1. **Auth**: Student registers/logs in via PBKDF2-HMAC-SHA256 + signed bearer token (`/api/auth/*`).
2. **Ingestion & Safety**: Uploaded PDF/PPTX/DOCX/Images pass extension & size checks (`MAX_UPLOAD_MB`), text extraction (`PyMuPDF` + OCR), and prompt-injection sanitization (`sanitize_untrusted_text`).
3. **ChromaDB RAG**: Semantic chunks are indexed in `backend/data/chroma_db` and mirrored in `document_chunks` (SQLite) for hybrid retrieval with page citations.
4. **Orchestrated Tutoring**: `CentralOrchestratorAgent` checks `ai_kill_switch`, enforces rate limits, reads weak topics from `KnowledgeGapAgent`, and dispatches to `AITutorAgent`, `QuizGeneratorAgent`, or `AdaptiveStudyPlannerAgent`.
5. **Assessment & Adaptation**: `EvaluationAgent` grades submissions, flags uncertain subjective answers, and updates `topic_mastery` via `recompute_topic_mastery()`.

## 2. Safety & Robustness Controls (`backend/app/safety/guardrails.py`)
- **File Allowlist & Size Cap**: Only `.pdf`, `.pptx`, `.docx`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.txt`, `.md` up to `MAX_UPLOAD_MB`.
- **Prompt Injection Defense**: Untrusted documents are sanitized on ingestion and wrapped inside `<untrusted_study_material>` XML data fences during LLM calls.
- **Global AI Kill Switch**: Persisted in `system_settings` and exposed via `/api/safety/kill-switch` to immediately halt all Gemini/agent runs (`HTTP 503`).
- **Rate Limiting & Audit Trail**: Sliding 60-second per-user rate limiter + full `audit_logs` table.
