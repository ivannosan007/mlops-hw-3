from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

INITIAL_STATE_PATH = Path(os.getenv("INITIAL_STATE_PATH", "data/service_state.json"))
STATE_DB_PATH = Path(os.getenv("STATE_DB_PATH", "domain_state.sqlite3"))

TOKEN_MAP: dict[str, str] = {
    os.getenv("TOKEN_ALICE", "dev-token-alice"): "alice",
    os.getenv("TOKEN_ANTON", "dev-token-anton"): "anton",
    os.getenv("TOKEN_OLGA", "dev-token-olga"): "olga",
    os.getenv("TOKEN_BORIS", "dev-token-boris"): "boris",
}

ALLOWED_SERVICES = {"upload", "auth", "search"}
ALLOWED_PRIORITIES = {"P1", "P2", "P3"}

app = FastAPI(title="NimbusDesk Domain API", version="0.1.0")


class CreateTicketRequest(BaseModel):
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1, max_length=2000)
    priority: Literal["P1", "P2", "P3"] = "P2"


def _get_conn() -> sqlite3.Connection:
    STATE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(STATE_DB_PATH, timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _init_db() -> None:
    initial = json.loads(INITIAL_STATE_PATH.read_text(encoding="utf-8"))
    conn = _get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                user_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                role TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                tenant_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                plan TEXT NOT NULL,
                region TEXT NOT NULL,
                storage_used_gib INTEGER NOT NULL,
                storage_limit_gib INTEGER NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_statuses (
                service_id TEXT NOT NULL,
                region TEXT NOT NULL,
                status TEXT NOT NULL,
                incident_id TEXT,
                description TEXT NOT NULL,
                PRIMARY KEY (service_id, region)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                service_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                user_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                PRIMARY KEY (user_id, idempotency_key)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fault_flags (
                flag_name TEXT PRIMARY KEY,
                remaining INTEGER NOT NULL
            );
            """
        )

        # Загружаем справочники и начальные тикеты идемпотентно (не перезатираем существующие)
        for ident in initial.get("identities", []):
            conn.execute(
                """
                INSERT OR IGNORE INTO identities (user_id, tenant_id, role)
                VALUES (?, ?, ?);
                """,
                (ident["user_id"], ident["tenant_id"], ident["role"]),
            )

        for acc in initial.get("accounts", []):
            conn.execute(
                """
                INSERT OR IGNORE INTO accounts
                (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    acc["tenant_id"],
                    acc["name"],
                    acc["plan"],
                    acc["region"],
                    acc["storage_used_gib"],
                    acc["storage_limit_gib"],
                ),
            )

        for st in initial.get("service_statuses", []):
            conn.execute(
                """
                INSERT OR IGNORE INTO service_statuses
                (service_id, region, status, incident_id, description)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    st["service_id"],
                    st["region"],
                    st["status"],
                    st.get("incident_id"),
                    st["description"],
                ),
            )

        for t in initial.get("tickets", []):
            conn.execute(
                """
                INSERT OR IGNORE INTO tickets
                (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    t["ticket_id"],
                    t["user_id"],
                    t["tenant_id"],
                    t["service_id"],
                    t["subject"],
                    t["description"],
                    t["priority"],
                    t["status"],
                ),
            )

        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


@app.on_event("startup")
def on_startup() -> None:
    _init_db()


def _authenticate(authorization: str | None, x_api_key: str | None) -> dict[str, str]:
    token: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif x_api_key:
        token = x_api_key.strip()

    if not token or token not in TOKEN_MAP:
        raise HTTPException(status_code=401, detail="Invalid or missing authentication token")

    user_id = TOKEN_MAP[token]
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT user_id, tenant_id, role FROM identities WHERE user_id = ?;",
            (user_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="Identity not found")
        return {"user_id": row["user_id"], "tenant_id": row["tenant_id"], "role": row["role"]}
    finally:
        conn.close()


@app.get("/health")
def health() -> dict[str, Any]:
    conn = _get_conn()
    try:
        cnt = conn.execute("SELECT COUNT(*) AS c FROM tickets;").fetchone()["c"]
        return {"status": "ok", "tickets_count": cnt}
    finally:
        conn.close()


@app.post("/v1/admin/reset-faults")
def reset_faults(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, str]:
    user = _authenticate(authorization, x_api_key)
    if user["role"] != "operator":
        raise HTTPException(status_code=403, detail="Operator role required")
    conn = _get_conn()
    try:
        conn.execute("DELETE FROM fault_flags;")
        return {"status": "ok"}
    finally:
        conn.close()


@app.post("/v1/admin/arm-lost-write")
def arm_lost_write(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _authenticate(authorization, x_api_key)
    if user["role"] != "operator":
        raise HTTPException(status_code=403, detail="Operator role required")
    conn = _get_conn()
    try:
        conn.execute(
            """
            INSERT INTO fault_flags (flag_name, remaining) VALUES ('lost_write_response_once', 1)
            ON CONFLICT(flag_name) DO UPDATE SET remaining = 1;
            """
        )
        return {"status": "armed", "fault": "lost_write_response_once"}
    finally:
        conn.close()


@app.get("/v1/account")
def get_account(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _authenticate(authorization, x_api_key)
    conn = _get_conn()
    try:
        row = conn.execute(
            """
            SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
            FROM accounts WHERE tenant_id = ?;
            """,
            (user["tenant_id"],),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Account not found")
        return dict(row)
    finally:
        conn.close()


@app.get("/v1/service-status")
def get_service_status(
    service_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _authenticate(authorization, x_api_key)
    if service_id not in ALLOWED_SERVICES:
        raise HTTPException(status_code=400, detail=f"Unsupported service_id: {service_id}")

    conn = _get_conn()
    try:
        acc = conn.execute(
            "SELECT region FROM accounts WHERE tenant_id = ?;",
            (user["tenant_id"],),
        ).fetchone()
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")

        row = conn.execute(
            """
            SELECT service_id, region, status, incident_id, description
            FROM service_statuses
            WHERE service_id = ? AND region = ?;
            """,
            (service_id, acc["region"]),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Service status not found")
        return dict(row)
    finally:
        conn.close()


@app.get("/v1/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _authenticate(authorization, x_api_key)
    conn = _get_conn()
    try:
        row = conn.execute(
            """
            SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status
            FROM tickets WHERE ticket_id = ?;
            """,
            (ticket_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Ticket not found")

        if row["tenant_id"] != user["tenant_id"]:
            raise HTTPException(status_code=403, detail="Access to another organization's ticket is forbidden")

        if user["role"] != "operator" and row["user_id"] != user["user_id"]:
            raise HTTPException(status_code=403, detail="Access to another user's ticket is forbidden")

        return dict(row)
    finally:
        conn.close()


@app.post("/v1/tickets", status_code=201)
def create_ticket(
    payload: CreateTicketRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    user = _authenticate(authorization, x_api_key)
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(status_code=400, detail="Idempotency-Key header is required")

    idem_key = idempotency_key.strip()
    canonical_body = json.dumps(payload.model_dump(), sort_keys=True, ensure_ascii=False)
    req_hash = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()

    conn = _get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE;")

        existing = conn.execute(
            """
            SELECT request_hash, response_json
            FROM idempotency_keys
            WHERE user_id = ? AND idempotency_key = ?;
            """,
            (user["user_id"], idem_key),
        ).fetchone()

        if existing:
            if existing["request_hash"] != req_hash:
                conn.execute("ROLLBACK;")
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key reused with different request payload",
                )
            conn.execute("COMMIT;")
            response.headers["X-Idempotent-Replay"] = "true"
            return json.loads(existing["response_json"])

        # Генерируем следующий уникальный ID обращения
        existing_ids = {
            r["ticket_id"] for r in conn.execute("SELECT ticket_id FROM tickets;").fetchall()
        }
        counter = 1000 + len(existing_ids)
        while f"T{counter}" in existing_ids:
            counter += 1
        ticket_id = f"T{counter}"

        ticket_record = {
            "ticket_id": ticket_id,
            "user_id": user["user_id"],
            "tenant_id": user["tenant_id"],
            "service_id": payload.service_id,
            "subject": payload.subject,
            "description": payload.description,
            "priority": payload.priority,
            "status": "open",
        }

        conn.execute(
            """
            INSERT INTO tickets
            (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ticket_record["ticket_id"],
                ticket_record["user_id"],
                ticket_record["tenant_id"],
                ticket_record["service_id"],
                ticket_record["subject"],
                ticket_record["description"],
                ticket_record["priority"],
                ticket_record["status"],
            ),
        )

        resp_body = {"ticket": ticket_record, "idempotent_replay": False}
        conn.execute(
            """
            INSERT INTO idempotency_keys
            (user_id, idempotency_key, request_hash, response_json)
            VALUES (?, ?, ?, ?);
            """,
            (
                user["user_id"],
                idem_key,
                req_hash,
                json.dumps(resp_body, ensure_ascii=False),
            ),
        )

        # Проверяем, не взведён ли сбой потери ответа после записи
        should_drop = False
        if x_fault_mode == "lost_write_response_once":
            should_drop = True
        else:
            flag = conn.execute(
                "SELECT remaining FROM fault_flags WHERE flag_name = 'lost_write_response_once';"
            ).fetchone()
            if flag and flag["remaining"] > 0:
                should_drop = True
                conn.execute(
                    "UPDATE fault_flags SET remaining = remaining - 1 WHERE flag_name = 'lost_write_response_once';"
                )

        conn.execute("COMMIT;")

        if should_drop:
            # Имитируем обрыв соединения после фактического сохранения тикета в БД
            transport = request.scope.get("transport")
            if transport is not None:
                transport.abort()
            raise HTTPException(status_code=503, detail="Simulated connection drop after write")

        return resp_body
    except HTTPException:
        raise
    except Exception:
        try:
            conn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        conn.close()
