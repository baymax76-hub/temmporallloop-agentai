"""Authentication & student profile routes."""

from __future__ import annotations

import uuid
from fastapi import APIRouter, Depends, HTTPException, status

from ..database.db import get_conn, utc_now_iso, write_audit_log
from ..models.schemas import LoginRequest, RegisterRequest
from ..safety.auth import create_access_token, get_current_user, hash_password, verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register")
def register(req: RegisterRequest):
    email = req.email.strip().lower()
    uid = str(uuid.uuid4())
    pw_hash = hash_password(req.password)
    now = utc_now_iso()
    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(status_code=400, detail="Email is already registered.")
        conn.execute(
            "INSERT INTO users (id, email, full_name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (uid, email, req.full_name.strip(), pw_hash, now),
        )
    token = create_access_token(uid, email)
    write_audit_log("AuthService", "USER_REGISTERED", "ok", f"Registered {email}", user_id=uid)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": uid, "email": email, "full_name": req.full_name.strip(), "study_hours": 0.0, "learning_streak": 1, "preferred_difficulty": "Medium"},
    }


@router.post("/login")
def login(req: LoginRequest):
    email = req.email.strip().lower()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
    token = create_access_token(row["id"], row["email"])
    write_audit_log("AuthService", "USER_LOGIN", "ok", f"Login {email}", user_id=row["id"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "study_hours": row["study_hours"],
            "learning_streak": row["learning_streak"],
            "preferred_difficulty": row["preferred_difficulty"],
        },
    }


@router.get("/me")
def me(user=Depends(get_current_user)):
    return {"user": user}
