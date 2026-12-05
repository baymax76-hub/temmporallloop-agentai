PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    study_hours REAL DEFAULT 0.0,
    learning_streak INTEGER DEFAULT 1,
    preferred_difficulty TEXT DEFAULT 'Medium',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    ocr_engine TEXT NOT NULL,
    summary TEXT DEFAULT '',
    chapters_json TEXT DEFAULT '[]',
    chunk_count INTEGER DEFAULT 0,
    injection_flags INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    page_ref TEXT NOT NULL,
    chapter TEXT DEFAULT '',
    content TEXT NOT NULL,
    topics_json TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS topic_mastery (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    chapter TEXT DEFAULT '',
    prerequisites_json TEXT DEFAULT '[]',
    mastery_score REAL DEFAULT 0.0,
    accuracy_component REAL DEFAULT 0.0,
    difficulty_component REAL DEFAULT 0.0,
    recency_component REAL DEFAULT 0.0,
    error_penalty REAL DEFAULT 0.0,
    attempts INTEGER DEFAULT 0,
    correct_attempts INTEGER DEFAULT 0,
    repeated_errors INTEGER DEFAULT 0,
    status TEXT DEFAULT 'unassessed',
    last_practiced TEXT,
    UNIQUE(user_id, topic_name),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quizzes (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    chapter TEXT DEFAULT '',
    difficulty TEXT NOT NULL,
    question_type TEXT NOT NULL,
    question TEXT NOT NULL,
    options_json TEXT DEFAULT '[]',
    correct_answer TEXT NOT NULL,
    explanation TEXT DEFAULT '',
    source_refs_json TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quiz_submissions (
    id TEXT PRIMARY KEY,
    quiz_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    topic_name TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    question_type TEXT NOT NULL,
    student_answer TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    score_pct REAL NOT NULL,
    confidence_level TEXT NOT NULL,
    uncertain_subjective INTEGER DEFAULT 0,
    mistake_concept TEXT DEFAULT '',
    feedback TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS study_plans (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    agent_used TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT DEFAULT 'system',
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
