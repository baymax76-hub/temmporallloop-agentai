"""Agent 5: Knowledge Gap Detection Agent."""

from __future__ import annotations

import json
from typing import Any

from ..database.db import get_conn, write_audit_log
from .base import AgentResult


class KnowledgeGapAgent:
    name = "KnowledgeGapAgent"

    def run(self, *, user_id: str) -> AgentResult:
        with get_conn() as conn:
            topics = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM topic_mastery WHERE user_id = ? ORDER BY mastery_score ASC",
                    (user_id,),
                ).fetchall()
            ]
            mistakes = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT topic_name, mistake_concept, difficulty, score_pct, feedback, created_at
                    FROM quiz_submissions
                    WHERE user_id = ? AND is_correct = 0
                    ORDER BY created_at DESC LIMIT 10
                    """,
                    (user_id,),
                ).fetchall()
            ]

        topic_lookup = {t["topic_name"]: t for t in topics}
        weak_topics = []
        missing_prerequisites = []
        edges = []
        nodes = []

        for t in topics:
            prereqs = json.loads(t["prerequisites_json"] or "[]")
            t["prerequisites"] = prereqs
            nodes.append(t)
            for p in prereqs:
                edges.append({"source": p, "target": t["topic_name"]})
                p_row = topic_lookup.get(p)
                if p_row and (p_row["status"] in ("weak", "unassessed") or p_row["mastery_score"] < 55.0):
                    missing_prerequisites.append(
                        {
                            "prerequisite": p,
                            "blocks_topic": t["topic_name"],
                            "prerequisite_mastery": p_row["mastery_score"],
                            "status": p_row["status"],
                        }
                    )
            if t["status"] == "weak" or t["repeated_errors"] > 0:
                weak_topics.append(
                    {
                        "topic_name": t["topic_name"],
                        "mastery_score": t["mastery_score"],
                        "repeated_errors": t["repeated_errors"],
                        "status": t["status"],
                    }
                )

        revision_needed = list(
            dict.fromkeys(
                [m["prerequisite"] for m in missing_prerequisites]
                + [w["topic_name"] for w in weak_topics]
            )
        )

        write_audit_log(
            actor=self.name,
            action="GAPS_ANALYZED",
            status="ok",
            detail=f"Detected {len(weak_topics)} weak topic(s) and {len(missing_prerequisites)} missing prerequisite link(s).",
            user_id=user_id,
        )

        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "nodes": nodes,
                "edges": edges,
                "weak_topics": weak_topics,
                "missing_prerequisites": missing_prerequisites,
                "recommended_for_revision": revision_needed,
                "recent_mistakes": mistakes,
            },
        )
