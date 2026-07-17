"""
Tiny JSON-backed session store for local research history.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


STORE_PATH = Path("data/sessions.json")


def _read() -> dict:
    if not STORE_PATH.exists():
        return {"sessions": {}}
    try:
        return json.loads(STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"sessions": {}}


def _write(data: dict) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = STORE_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(STORE_PATH)


def ensure_session(session_id: str | None, title: str) -> str:
    data = _read()
    sessions = data.setdefault("sessions", {})
    if session_id and session_id in sessions:
        return session_id

    new_id = session_id or str(uuid.uuid4())
    now = time.time()
    sessions[new_id] = {
        "id": new_id,
        "title": title[:80],
        "created_at": now,
        "updated_at": now,
        "turns": [],
    }
    _write(data)
    return new_id


def add_turn(session_id: str, query: str, response: dict) -> None:
    data = _read()
    session = data.setdefault("sessions", {}).setdefault(
        session_id,
        {
            "id": session_id,
            "title": query[:80],
            "created_at": time.time(),
            "updated_at": time.time(),
            "turns": [],
        },
    )
    session["updated_at"] = time.time()
    session["turns"].append({"query": query, "response": response, "ts": time.time()})
    session["turns"] = session["turns"][-30:]
    _write(data)


def list_sessions() -> list[dict]:
    sessions = list(_read().get("sessions", {}).values())
    sessions.sort(key=lambda item: item.get("updated_at", 0), reverse=True)
    return [
        {
            "id": item["id"],
            "title": item.get("title", "Research session"),
            "created_at": item.get("created_at", 0.0),
            "updated_at": item.get("updated_at", 0.0),
            "turn_count": len(item.get("turns", [])),
        }
        for item in sessions[:50]
    ]


def get_session(session_id: str) -> dict | None:
    return _read().get("sessions", {}).get(session_id)


def delete_session(session_id: str) -> bool:
    data = _read()
    sessions = data.get("sessions", {})
    if session_id not in sessions:
        return False
    del sessions[session_id]
    _write(data)
    return True
