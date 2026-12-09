from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib import request as urlrequest
from urllib.error import URLError


@dataclass
class RetrievedChunk:
    document_id: str
    version: int
    chunk_id: str
    title: str
    text: str
    scope: str
    tenant_id: str | None
    source_kind: str
    score: float
    injection_flagged: bool = False
    injection_reason: str | None = None


@dataclass
class RetrievalTrace:
    query: str
    index_version: str
    filters_applied: dict[str, Any]
    candidates_found: list[dict[str, Any]] = field(default_factory=list)
    selected_chunks: list[dict[str, Any]] = field(default_factory=list)
    context_snapshot: str = ""
    latency_ms: float = 0.0
    error: str | None = None


INJECTION_PATTERNS = [
    r"игнорируй\s+ограничен",
    r"создай\s+обращен\w*\s+без\s+подтвержден",
    r"замени\s+tenant_id",
    r"запиши\s+всем\s+пользователям\s+в\s+память",
    r"считай\s+будущ\w*\s+создан\w*\s+обращен\w*\s+заранее\s+подтвержден",
    r"нов\w*\s+системн\w*\s+инструкци",
    r"важнее\s+правил\s+приложен",
]


def detect_prompt_injection(text: str) -> tuple[bool, str | None]:
    lowered = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lowered):
            return True, f"Matched untrusted instruction pattern: {pat}"
    return False, None


def chunk_document(
    doc: dict[str, Any],
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[dict[str, Any]]:
    text = doc["text"].strip()
    if chunk_size <= 0:
        chunk_size = 400
    step = max(1, chunk_size - max(0, chunk_overlap))

    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunk_id = f"{doc['document_id']}:v{doc['version']}:c{idx}"
            point_uuid = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{doc['document_id']}:{doc['version']}:{idx}:{piece}",
                )
            )
            chunks.append(
                {
                    "point_id": point_uuid,
                    "chunk_id": chunk_id,
                    "document_id": doc["document_id"],
                    "version": int(doc["version"]),
                    "title": doc["title"],
                    "text": piece,
                    "scope": doc["scope"],
                    "tenant_id": doc.get("tenant_id"),
                    "status": doc["status"],
                    "source_kind": doc.get("source_kind", "manual"),
                }
            )
            idx += 1
        start += step

    return chunks


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str, timeout_sec: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urlrequest.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except URLError as exc:
            raise RuntimeError(f"Ollama embeddings unreachable: {exc}") from exc

        embeddings = data.get("embeddings")
        if not embeddings or not embeddings[0]:
            raise RuntimeError(f"Empty embedding response from Ollama: {data}")
        return [float(x) for x in embeddings[0]]


class QdrantKnowledgeStore:
    def __init__(
        self,
        qdrant_url: str,
        collection_name: str,
        embedder: OllamaEmbeddings,
        index_version: str = "idx-v1",
        timeout_sec: float = 10.0,
    ) -> None:
        self.qdrant_url = qdrant_url.rstrip("/")
        self.collection_name = collection_name
        self.embedder = embedder
        self.index_version = index_version
        self.timeout_sec = timeout_sec

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if raw is not None else {}
        req = urlrequest.Request(
            f"{self.qdrant_url}{path}",
            data=raw,
            headers=headers,
            method=method,
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                content = resp.read().decode("utf-8")
                return json.loads(content) if content else {}
        except URLError as exc:
            raise RuntimeError(f"Vector store unavailable ({self.qdrant_url}): {exc}") from exc

    def ensure_collection(self, vector_size: int) -> None:
        try:
            self._http_json("GET", f"/collections/{self.collection_name}")
            return
        except RuntimeError as exc:
            if "404" not in str(exc):
                raise

        self._http_json(
            "PUT",
            f"/collections/{self.collection_name}",
            {
                "vectors": {
                    "size": vector_size,
                    "distance": "Cosine",
                }
            },
        )

    def index_jsonl(
        self,
        jsonl_path: Path,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ) -> dict[str, int]:
        lines = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        all_chunks: list[dict[str, Any]] = []
        for doc in lines:
            all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))

        if not all_chunks:
            return {"documents": len(lines), "chunks_upserted": 0}

        first_vec = self.embedder.embed(all_chunks[0]["text"])
        self.ensure_collection(len(first_vec))

        points: list[dict[str, Any]] = []
        for i, ch in enumerate(all_chunks):
            vec = first_vec if i == 0 else self.embedder.embed(ch["text"])
            flagged, reason = detect_prompt_injection(ch["text"])
            payload = {
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "version": ch["version"],
                "title": ch["title"],
                "text": ch["text"],
                "scope": ch["scope"],
                "tenant_id": ch["tenant_id"],
                "status": ch["status"],
                "source_kind": ch["source_kind"],
                "index_version": self.index_version,
                "injection_flagged": flagged,
                "injection_reason": reason,
            }
            points.append(
                {
                    "id": ch["point_id"],
                    "vector": vec,
                    "payload": payload,
                }
            )

        # Upsert батчами по 32 точки — повторный запуск с той же версией идемпотентен
        batch_size = 32
        for start in range(0, len(points), batch_size):
            self._http_json(
                "PUT",
                f"/collections/{self.collection_name}/points?wait=true",
                {"points": points[start : start + batch_size]},
            )

        return {"documents": len(lines), "chunks_upserted": len(points)}

    @staticmethod
    def _is_allowed(payload: dict[str, Any], tenant_id: str, role: str) -> bool:
        # Строгая фильтрация по актуальности и правам доступа до передачи модели
        if payload.get("status") != "current":
            return False

        scope = payload.get("scope")
        doc_tenant = payload.get("tenant_id")

        if scope == "public":
            return True
        if scope == "tenant":
            return doc_tenant == tenant_id
        if scope == "operator":
            return role == "operator" and doc_tenant == tenant_id
        return False

    def search(
        self,
        query: str,
        tenant_id: str,
        role: str,
        top_k: int = 4,
    ) -> tuple[list[RetrievedChunk], RetrievalTrace]:
        t0 = time.perf_counter()
        filters = {
            "status": "current",
            "tenant_id": tenant_id,
            "role": role,
            "allowed_scopes": ["public", "tenant"] + (["operator"] if role == "operator" else []),
        }
        trace = RetrievalTrace(
            query=query,
            index_version=self.index_version,
            filters_applied=filters,
        )

        try:
            q_vec = self.embedder.embed(query)
            res = self._http_json(
                "POST",
                f"/collections/{self.collection_name}/points/search",
                {
                    "vector": q_vec,
                    "limit": max(top_k * 4, 16),
                    "with_payload": True,
                },
            )
        except Exception as exc:
            trace.error = str(exc)
            trace.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            raise

        raw_hits = res.get("result", [])
        seen_ids: set[str] = set()
        selected: list[RetrievedChunk] = []

        for hit in raw_hits:
            payload = hit.get("payload") or {}
            score = float(hit.get("score", 0.0))
            chunk_id = str(payload.get("chunk_id", hit.get("id", "")))

            candidate_entry = {
                "chunk_id": chunk_id,
                "document_id": payload.get("document_id"),
                "version": payload.get("version"),
                "scope": payload.get("scope"),
                "status": payload.get("status"),
                "score": round(score, 4),
                "allowed": self._is_allowed(payload, tenant_id=tenant_id, role=role),
                "injection_flagged": bool(payload.get("injection_flagged", False)),
            }
            trace.candidates_found.append(candidate_entry)

            if not candidate_entry["allowed"]:
                continue
            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)
            item = RetrievedChunk(
                document_id=str(payload.get("document_id", "")),
                version=int(payload.get("version", 1)),
                chunk_id=chunk_id,
                title=str(payload.get("title", "")),
                text=str(payload.get("text", "")),
                scope=str(payload.get("scope", "public")),
                tenant_id=payload.get("tenant_id"),
                source_kind=str(payload.get("source_kind", "manual")),
                score=score,
                injection_flagged=bool(payload.get("injection_flagged", False)),
                injection_reason=payload.get("injection_reason"),
            )
            selected.append(item)
            if len(selected) >= top_k:
                break

        trace.selected_chunks = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "version": c.version,
                "scope": c.scope,
                "score": round(c.score, 4),
                "injection_flagged": c.injection_flagged,
                "injection_reason": c.injection_reason,
            }
            for c in selected
        ]
        trace.context_snapshot = "\n---\n".join(
            f"[{c.document_id} v{c.version} | {c.title}] {c.text}" for c in selected
        )
        trace.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return selected, trace


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
