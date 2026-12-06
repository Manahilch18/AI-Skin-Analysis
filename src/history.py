"""SQLite analysis history (database/history.db)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import config


def _conn():
    Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            client TEXT,
            overall INTEGER,
            skin_age INTEGER,
            skin_type TEXT,
            scores TEXT,
            concerns TEXT,
            image_path TEXT,
            report_path TEXT
        )"""
    )
    return conn


def save_analysis(result: dict, client: str = "Guest", image_path: str | None = None,
                  report_path: str | None = None) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO analyses (created_at, client, overall, skin_age, skin_type, scores, concerns, image_path, report_path)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                client,
                result.get("overall"),
                result.get("skin_age"),
                result.get("skin_type"),
                json.dumps(result.get("scores", {})),
                json.dumps(result.get("concerns", [])),
                image_path,
                report_path,
            ),
        )
        return cur.lastrowid


def list_analyses(limit: int = 200) -> list[dict]:
    with _conn() as c:
        rows = c.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["scores"] = json.loads(d["scores"] or "{}")
        d["concerns"] = json.loads(d["concerns"] or "[]")
        out.append(d)
    return out


def get_analysis(analysis_id: int) -> dict | None:
    with _conn() as c:
        r = c.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["scores"] = json.loads(d["scores"] or "{}")
    d["concerns"] = json.loads(d["concerns"] or "[]")
    return d


def delete_analysis(analysis_id: int):
    with _conn() as c:
        c.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))


def update_report_path(analysis_id: int, path: str):
    with _conn() as c:
        c.execute("UPDATE analyses SET report_path=? WHERE id=?", (path, analysis_id))
