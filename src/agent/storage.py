from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.agent.tools import compute_proposal_hash, make_proposal_id


class ConflictError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class MemoryRecord:
    memory_id: str
    user_id: str
    tenant_id: str
    memory_key: str
    value: str
    version: int
    is_deleted: bool


class AgentStorage:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.database_url, row_factory=dict_row, autocommit=False)

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'completed',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    config_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    idempotency_key TEXT,
                    response_json TEXT,
                    error_message TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_requests_conv_status
                ON requests (conversation_id, status);
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_requests_user_idem
                ON requests (user_id, idempotency_key)
                WHERE idempotency_key IS NOT NULL;
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    service_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'proposed',
                    ticket_id TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_facts (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (user_id, memory_key)
                );
                """
            )
            conn.commit()

    def ensure_conversation(self, conversation_id: str, user_id: str, tenant_id: str) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, tenant_id FROM conversations WHERE conversation_id = ?".replace("?", "%s"),
                (conversation_id,),
            ).fetchone()
            if row:
                if row["user_id"] != user_id or row["tenant_id"] != tenant_id:
                    raise ConflictError("conversation_forbidden", "Conversation belongs to another user")
                conn.commit()
                return

            conn.execute(
                """
                INSERT INTO conversations (conversation_id, user_id, tenant_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (conversation_id) DO NOTHING;
                """,
                (conversation_id, user_id, tenant_id),
            )
            conn.commit()

    def start_request(
        self,
        request_id: str,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        config_version: str,
        payload_for_hash: dict[str, Any],
        idempotency_key: str | None = None,
        concurrency_policy: str = "reject_conflict",
    ) -> dict[str, Any]:
        req_hash = hashlib.sha256(
            json.dumps(payload_for_hash, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        with self._connect() as conn:
            # Блокируем строку диалога, чтобы избежать гонки при двух параллельных запросах в один диалог
            conn.execute(
                "SELECT conversation_id FROM conversations WHERE conversation_id = %s FOR UPDATE;",
                (conversation_id,),
            )

            if idempotency_key:
                idem_row = conn.execute(
                    """
                    SELECT request_id, status, request_hash, response_json
                    FROM requests
                    WHERE user_id = %s AND idempotency_key = %s;
                    """,
                    (user_id, idempotency_key),
                ).fetchone()
                if idem_row:
                    if idem_row["request_hash"] != req_hash:
                        conn.rollback()
                        raise ConflictError(
                            "idempotency_conflict",
                            "Idempotency-Key reused with different request content",
                        )
                    conn.commit()
                    return {
                        "replay": True,
                        "request_id": idem_row["request_id"],
                        "status": idem_row["status"],
                        "response": json.loads(idem_row["response_json"])
                        if idem_row["response_json"]
                        else None,
                    }

            active = conn.execute(
                """
                SELECT request_id FROM requests
                WHERE conversation_id = %s AND status = 'running'
                LIMIT 1;
                """,
                (conversation_id,),
            ).fetchone()
            if active and concurrency_policy == "reject_conflict":
                conn.rollback()
                raise ConflictError(
                    "conversation_busy",
                    f"Another request ({active['request_id']}) is already running in conversation {conversation_id}",
                )

            conn.execute(
                """
                INSERT INTO requests
                (request_id, conversation_id, user_id, tenant_id, config_version, status, request_hash, idempotency_key)
                VALUES (%s, %s, %s, %s, %s, 'running', %s, %s);
                """,
                (
                    request_id,
                    conversation_id,
                    user_id,
                    tenant_id,
                    config_version,
                    req_hash,
                    idempotency_key,
                ),
            )
            conn.commit()
            return {"replay": False, "request_id": request_id, "status": "running"}

    def finish_request(
        self,
        request_id: str,
        status: str,
        response_payload: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE requests
                SET status = %s,
                    response_json = %s,
                    error_message = %s,
                    updated_at = NOW()
                WHERE request_id = %s;
                """,
                (
                    status,
                    json.dumps(response_payload, ensure_ascii=False)
                    if response_payload is not None
                    else None,
                    error_message,
                    request_id,
                ),
            )
            conn.commit()

    def append_message(
        self,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
        status: str = "completed",
    ) -> str:
        # Незавершённые ответы никогда не записываются как завершённая реплика истории
        if role == "assistant" and status != "completed":
            return ""
        msg_id = f"msg-{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (message_id, conversation_id, user_id, role, content, status)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (msg_id, conversation_id, user_id, role, content, status),
            )
            conn.commit()
        return msg_id

    def get_history(self, conversation_id: str, user_id: str, limit: int = 12) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = %s AND user_id = %s AND status = 'completed'
                ORDER BY created_at DESC, message_id DESC
                LIMIT %s;
                """,
                (conversation_id, user_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def upsert_memory(
        self,
        user_id: str,
        tenant_id: str,
        memory_key: str,
        value: str,
    ) -> MemoryRecord:
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT memory_id, version
                FROM memory_facts
                WHERE user_id = %s AND memory_key = %s;
                """,
                (user_id, memory_key),
            ).fetchone()

            if existing:
                new_ver = int(existing["version"]) + 1
                mem_id = existing["memory_id"]
                conn.execute(
                    """
                    UPDATE memory_facts
                    SET value = %s,
                        tenant_id = %s,
                        version = %s,
                        is_deleted = FALSE,
                        updated_at = NOW()
                    WHERE memory_id = %s;
                    """,
                    (value, tenant_id, new_ver, mem_id),
                )
            else:
                mem_id = f"mem-{uuid.uuid5(uuid.NAMESPACE_DNS, f'{user_id}:{memory_key}').hex[:12]}"
                new_ver = 1
                conn.execute(
                    """
                    INSERT INTO memory_facts
                    (memory_id, user_id, tenant_id, memory_key, value, version, is_deleted)
                    VALUES (%s, %s, %s, %s, %s, %s, FALSE);
                    """,
                    (mem_id, user_id, tenant_id, memory_key, value, new_ver),
                )
            conn.commit()
            return MemoryRecord(
                memory_id=mem_id,
                user_id=user_id,
                tenant_id=tenant_id,
                memory_key=memory_key,
                value=value,
                version=new_ver,
                is_deleted=False,
            )

    def delete_memory(self, user_id: str, memory_key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE memory_facts
                SET is_deleted = TRUE,
                    version = version + 1,
                    updated_at = NOW()
                WHERE user_id = %s AND memory_key = %s AND is_deleted = FALSE;
                """,
                (user_id, memory_key),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_active_memories(self, user_id: str) -> list[MemoryRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, user_id, tenant_id, memory_key, value, version, is_deleted
                FROM memory_facts
                WHERE user_id = %s AND is_deleted = FALSE
                ORDER BY updated_at DESC;
                """,
                (user_id,),
            ).fetchall()
        return [MemoryRecord(**dict(r)) for r in rows]

    def verify_memory_ids(self, user_id: str, memory_ids: list[str]) -> list[MemoryRecord]:
        # Источник истины: отсеиваем удалённые записи и чужие user_id даже при отставании векторного индекса
        if not memory_ids:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, user_id, tenant_id, memory_key, value, version, is_deleted
                FROM memory_facts
                WHERE user_id = %s AND is_deleted = FALSE AND memory_id = ANY(%s);
                """,
                (user_id, memory_ids),
            ).fetchall()
        return [MemoryRecord(**dict(r)) for r in rows]

    def create_or_update_proposal(
        self,
        conversation_id: str,
        user_id: str,
        tenant_id: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str = "P2",
        existing_proposal_id: str | None = None,
    ) -> dict[str, Any]:
        content_hash = compute_proposal_hash(
            user_id=user_id,
            tenant_id=tenant_id,
            service_id=service_id,
            subject=subject,
            description=description,
            priority=priority,
        )
        with self._connect() as conn:
            if existing_proposal_id:
                row = conn.execute(
                    "SELECT * FROM proposals WHERE proposal_id = %s AND user_id = %s;",
                    (existing_proposal_id, user_id),
                ).fetchone()
                if row and row["status"] == "proposed":
                    conn.execute(
                        """
                        UPDATE proposals
                        SET service_id = %s,
                            subject = %s,
                            description = %s,
                            priority = %s,
                            content_hash = %s,
                            updated_at = NOW()
                        WHERE proposal_id = %s;
                        """,
                        (service_id, subject, description, priority, content_hash, existing_proposal_id),
                    )
                    conn.commit()
                    return {
                        "proposal_id": existing_proposal_id,
                        "service_id": service_id,
                        "subject": subject,
                        "description": description,
                        "priority": priority,
                        "content_hash": content_hash,
                        "status": "proposed",
                    }

            proposal_id = make_proposal_id(content_hash)
            conn.execute(
                """
                INSERT INTO proposals
                (proposal_id, conversation_id, user_id, tenant_id, service_id, subject, description, priority, content_hash, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'proposed');
                """,
                (
                    proposal_id,
                    conversation_id,
                    user_id,
                    tenant_id,
                    service_id,
                    subject,
                    description,
                    priority,
                    content_hash,
                ),
            )
            conn.commit()
            return {
                "proposal_id": proposal_id,
                "service_id": service_id,
                "subject": subject,
                "description": description,
                "priority": priority,
                "content_hash": content_hash,
                "status": "proposed",
            }

    def get_proposal(self, user_id: str, proposal_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM proposals WHERE user_id = %s AND proposal_id = %s;",
                (user_id, proposal_id),
            ).fetchone()
        return dict(row) if row else None

    def get_latest_proposal(self, user_id: str, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM proposals
                WHERE user_id = %s AND conversation_id = %s
                ORDER BY created_at DESC
                LIMIT 1;
                """,
                (user_id, conversation_id),
            ).fetchone()
        return dict(row) if row else None

    def mark_proposal_confirmed(self, proposal_id: str, ticket_id: str | None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE proposals
                SET status = 'confirmed',
                    ticket_id = %s,
                    updated_at = NOW()
                WHERE proposal_id = %s;
                """,
                (ticket_id, proposal_id),
            )
            conn.commit()
