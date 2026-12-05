# LearnMate AI — Adaptive Agentic Learning Assistant

Built for the **NXTFRONTIER AI BUILDATHON**.

LearnMate AI is a multi-agent adaptive learning platform powered by **Google Gemini**, **ChromaDB**, **PyMuPDF**, **FastAPI**, and **React + Tailwind + Framer Motion + Recharts**.

---

## Multi-Agent Architecture

- **Central Orchestrator Agent** (`backend/app/orchestrator/orchestrator.py`): Classifies student intent, gathers live knowledge-gap context, routes across specialized agents, deduplicates repeat queries, verifies citations, and enforces step caps.
- **Agent 1 — Document Intelligence Agent** (`agents/document_agent.py`): Extracts PDFs (`PyMuPDF`), PPTX (`python-pptx`), DOCX (`python-docx`), and handwritten/scanned images (`Gemini Vision OCR` + `EasyOCR` fallback), sanitizes prompt injections, maps chapters/topics/prerequisites, and indexes into **ChromaDB**.
- **Agent 2 — AI Tutor Agent** (`agents/tutor_agent.py`): RAG-grounded explanations with step-by-step reasoning, analogies, and explicit refusal when info is absent from uploaded materials.
- **Agent 3 — Quiz Generator Agent** (`agents/quiz_agent.py`): Generates `MCQ`, `Descriptive`, and `Numerical` questions across `Easy`, `Medium`, and `Hard` levels grounded in uploaded content.
- **Agent 4 — Evaluation Agent** (`agents/evaluation_agent.py`): Scores answers, explains mistakes, updates documented mastery, and flags `uncertain_subjective` on ambiguous descriptive evaluations.
- **Agent 5 — Knowledge Gap Detection Agent** (`agents/gap_agent.py`): Identifies weak topics, repeated mistakes, and missing prerequisite dependencies.
- **Agent 6 — Adaptive Study Planner Agent** (`agents/planner_agent.py`): Builds prioritized daily study schedules and adapts difficulty automatically.

---

## Documented Mastery Scoring Algorithm

Implemented in `backend/app/services/adaptive_engine.py`:

```text
Mastery(T) = clamp(0, 100, 0.60 * Accuracy + 0.25 * DifficultyWeighted + 0.15 * Recency - RepeatedErrorPenalty)
```

All four formula components are persisted per topic in `topic_mastery` (`learnmate.db`).

---

## Installation & Local Setup (Windows)

### 1. Configure Environment
```powershell
cd "d:\SECRET PROJECT\learnmate-ai"
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

### 2. Backend Setup (Port 8001)
```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8001
```

### 3. Frontend Setup (Port 5174)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5174` in your browser, or double-click `Launch_LearnMate.bat`.

---

## Testing
```powershell
python -m pytest backend/tests/test_learnmate.py -v
```
