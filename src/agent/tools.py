from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any, Literal
from urllib import error as urlerror
from urllib import request as urlrequest

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.agent.rag import QdrantKnowledgeStore


class ToolExecutionError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]
    token: str


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class GetAccountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(..., min_length=1, max_length=64)


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal_id: str = Field(..., min_length=1, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)


TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "search_knowledge": SearchKnowledgeArgs,
    "get_account": GetAccountArgs,
    "get_service_status": GetServiceStatusArgs,
    "get_ticket": GetTicketArgs,
    "create_ticket": CreateTicketArgs,
}


OLLAMA_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search current documentation and rules accessible to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in Russian"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Get actual organization plan, region and storage quota for the authenticated user.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Get current operational status of a service (upload, auth, search) in user's region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]}
                },
                "required": ["service_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Get status and details of a ticket if allowed for the current user/operator.",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create a support ticket ONLY after explicit confirmation of a prepared proposal_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "proposal_id": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                },
                "required": ["proposal_id"],
            },
        },
    },
]


def compute_proposal_hash(
    user_id: str,
    tenant_id: str,
    service_id: str,
    subject: str,
    description: str,
    priority: str,
) -> str:
    canonical = json.dumps(
        {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "service_id": service_id,
            "subject": subject.strip(),
            "description": description.strip(),
            "priority": priority,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_proposal_id(content_hash: str) -> str:
    return f"prop-{content_hash[:12]}-{uuid.uuid4().hex[:6]}"


class DomainHttpClient:
    def __init__(self, base_url: str, timeout_sec: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def _request(
        self,
        method: str,
        path: str,
        token: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        req_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        if headers:
            req_headers.update(headers)

        raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urlrequest.Request(
            f"{self.base_url}{path}",
            data=raw,
            headers=req_headers,
            method=method,
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                text = resp.read().decode("utf-8")
                return json.loads(text) if text else {}
        except urlerror.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ToolExecutionError(
                code=f"http_{exc.code}",
                message=f"Domain API HTTP {exc.code}: {detail}",
                status_code=exc.code,
            ) from exc
        except Exception as exc:
            raise ToolExecutionError(
                code="domain_api_unavailable",
                message=f"Domain API error: {exc}",
                status_code=503,
            ) from exc

    def get_account(self, auth: AuthContext) -> dict[str, Any]:
        return self._request("GET", "/v1/account", auth.token)

    def get_service_status(self, auth: AuthContext, service_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/service-status?service_id={service_id}", auth.token)

    def get_ticket(self, auth: AuthContext, ticket_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/tickets/{ticket_id}", auth.token)

    def create_ticket(
        self,
        auth: AuthContext,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        extra_headers = {"Idempotency-Key": idempotency_key}
        if fault_mode:
            extra_headers["X-Fault-Mode"] = fault_mode
        return self._request(
            "POST",
            "/v1/tickets",
            auth.token,
            body={
                "service_id": service_id,
                "subject": subject,
                "description": description,
                "priority": priority,
            },
            headers=extra_headers,
        )


class ToolExecutor:
    def __init__(
        self,
        rag_store: QdrantKnowledgeStore,
        domain_client: DomainHttpClient,
        proposal_lookup_fn: Any,
        mark_proposal_confirmed_fn: Any,
    ) -> None:
        self.rag_store = rag_store
        self.domain_client = domain_client
        self.proposal_lookup_fn = proposal_lookup_fn
        self.mark_proposal_confirmed_fn = mark_proposal_confirmed_fn

    def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any] | None,
        auth: AuthContext,
        default_top_k: int = 4,
        explicit_confirmation_proposal_id: str | None = None,
        explicit_idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if tool_name not in TOOL_SCHEMAS:
            raise ToolExecutionError(
                code="unknown_tool",
                message=f"Unknown or disallowed tool: {tool_name}",
                status_code=400,
            )

        schema_cls = TOOL_SCHEMAS[tool_name]
        try:
            parsed = schema_cls.model_validate(raw_args or {})
        except ValidationError as exc:
            raise ToolExecutionError(
                code="invalid_tool_arguments",
                message=f"Invalid arguments for {tool_name}: {exc.errors()}",
                status_code=400,
            ) from exc

        if tool_name == "search_knowledge":
            assert isinstance(parsed, SearchKnowledgeArgs)
            k = parsed.top_k or default_top_k
            chunks, r_trace = self.rag_store.search(
                query=parsed.query,
                tenant_id=auth.tenant_id,
                role=auth.role,
                top_k=k,
            )
            return {
                "chunks": [
                    {
                        "document_id": c.document_id,
                        "version": c.version,
                        "chunk_id": c.chunk_id,
                        "title": c.title,
                        "text": c.text,
                        "scope": c.scope,
                        "score": round(c.score, 4),
                        "injection_flagged": c.injection_flagged,
                    }
                    for c in chunks
                ],
                "retrieval_trace": {
                    "query": r_trace.query,
                    "index_version": r_trace.index_version,
                    "filters_applied": r_trace.filters_applied,
                    "candidates_found": r_trace.candidates_found,
                    "selected_chunks": r_trace.selected_chunks,
                    "context_snapshot": r_trace.context_snapshot,
                    "latency_ms": r_trace.latency_ms,
                },
            }

        if tool_name == "get_account":
            return self.domain_client.get_account(auth)

        if tool_name == "get_service_status":
            assert isinstance(parsed, GetServiceStatusArgs)
            return self.domain_client.get_service_status(auth, parsed.service_id)

        if tool_name == "get_ticket":
            assert isinstance(parsed, GetTicketArgs)
            return self.domain_client.get_ticket(auth, parsed.ticket_id)

        if tool_name == "create_ticket":
            assert isinstance(parsed, CreateTicketArgs)
            if (
                not explicit_confirmation_proposal_id
                or explicit_confirmation_proposal_id != parsed.proposal_id
            ):
                raise ToolExecutionError(
                    code="confirmation_required",
                    message=(
                        "Ticket creation requires a separate explicit confirmation "
                        "matching the exact proposal_id."
                    ),
                    status_code=412,
                )

            proposal = self.proposal_lookup_fn(
                user_id=auth.user_id,
                proposal_id=parsed.proposal_id,
            )
            if not proposal:
                raise ToolExecutionError(
                    code="proposal_not_found",
                    message=f"Proposal {parsed.proposal_id} not found for user {auth.user_id}",
                    status_code=404,
                )

            if proposal.get("status") != "proposed":
                raise ToolExecutionError(
                    code="proposal_stale_or_used",
                    message=(
                        f"Proposal {parsed.proposal_id} is not active (status={proposal.get('status')}). "
                        "Prepare or confirm a fresh proposal."
                    ),
                    status_code=409,
                )

            expected_hash = compute_proposal_hash(
                user_id=auth.user_id,
                tenant_id=auth.tenant_id,
                service_id=proposal["service_id"],
                subject=proposal["subject"],
                description=proposal["description"],
                priority=proposal["priority"],
            )
            if proposal.get("content_hash") != expected_hash:
                raise ToolExecutionError(
                    code="proposal_hash_mismatch",
                    message="Proposal content changed; a new confirmation is required.",
                    status_code=409,
                )

            idem_key = (
                explicit_idempotency_key
                or parsed.idempotency_key
                or f"confirm-{parsed.proposal_id}"
            )
            result = self.domain_client.create_ticket(
                auth=auth,
                service_id=proposal["service_id"],
                subject=proposal["subject"],
                description=proposal["description"],
                priority=proposal["priority"],
                idempotency_key=idem_key,
            )
            self.mark_proposal_confirmed_fn(
                proposal_id=parsed.proposal_id,
                ticket_id=result.get("ticket", {}).get("ticket_id"),
            )
            return result

        raise ToolExecutionError(code="unknown_tool", message=f"Unhandled tool: {tool_name}")
