from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

import yaml

TOKENS = {
    "alice": os.getenv("TOKEN_ALICE", "dev-token-alice"),
    "anton": os.getenv("TOKEN_ANTON", "dev-token-anton"),
    "olga": os.getenv("TOKEN_OLGA", "dev-token-olga"),
    "boris": os.getenv("TOKEN_BORIS", "dev-token-boris"),
}


def _load_cfg(path: Path) -> dict[str, Any]:
    return yaml.safe_load(os.path.expandvars(path.read_text(encoding="utf-8")))


def _call_chat_stream(
    agent_url: str,
    user_id: str,
    conversation_id: str,
    message: str,
    idempotency_key: str | None = None,
    simulate_stale_vector_memory: bool = False,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    token = TOKENS.get(user_id, TOKENS["alice"])
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key

    body = json.dumps(
        {
            "conversation_id": conversation_id,
            "message": message,
            "simulate_stale_vector_memory": simulate_stale_vector_memory,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urlrequest.Request(
        f"{agent_url.rstrip('/')}/v1/chat/stream",
        data=body,
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_delta_ms: float | None = None
    answer_chunks: list[str] = []
    tools_called: list[str] = []
    proposal: dict[str, Any] | None = None
    error_event: dict[str, Any] | None = None
    done_payload: dict[str, Any] | None = None

    try:
        with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
            current_event = "message"
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if current_event == "delta":
                        txt = data.get("text", "")
                        if txt.strip() and first_delta_ms is None:
                            first_delta_ms = round((time.perf_counter() - t0) * 1000, 2)
                        answer_chunks.append(txt)
                    elif current_event == "tool_call":
                        tools_called.append(data.get("tool", ""))
                    elif current_event == "proposal_created":
                        proposal = data.get("proposal")
                    elif current_event == "error":
                        error_event = data
                    elif current_event == "done":
                        done_payload = data
                elif line == "":
                    current_event = "message"

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "ok": error_event is None,
            "total_ms": total_ms,
            "first_text_ms": first_delta_ms,
            "answer": "".join(answer_chunks).strip(),
            "tools_called": tools_called,
            "proposal": proposal,
            "error": error_event,
            "done": done_payload,
        }
    except urlerror.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return {
            "ok": False,
            "http_status": exc.code,
            "total_ms": round((time.perf_counter() - t0) * 1000, 2),
            "first_text_ms": None,
            "error": {"code": f"http_{exc.code}", "message": detail},
        }
    except Exception as exc:
        return {
            "ok": False,
            "total_ms": round((time.perf_counter() - t0) * 1000, 2),
            "first_text_ms": None,
            "error": {"code": "client_error", "message": str(exc)},
        }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(s[idx], 2)


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = _load_cfg(Path(args.config))
    agent_url = os.getenv("AGENT_URL", "http://127.0.0.1:8000")
    out_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cases_path = Path(f"/app/data/cases_{args.split}.jsonl")
    if not cases_path.exists():
        cases_path = Path(f"data/cases_{args.split}.jsonl")

    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        cases = cases[: args.limit]

    results: list[dict[str, Any]] = []
    run_tag = f"{cfg.get('version', 'run')}_{args.split}_{int(time.time())}"

    for case in cases:
        case_id = case["case_id"]
        conv_prefix = f"{run_tag}-{case_id}"
        step_outputs: list[dict[str, Any]] = []
        case_ok = True

        for idx, step in enumerate(case.get("steps", [])):
            op = step.get("operation")
            uid = step.get("user_id", "alice")
            sess = f"{conv_prefix}-{step.get('session', 's1')}"
            token = TOKENS.get(uid, TOKENS["alice"])

            if op == "message":
                stale = bool((case.get("fault") or {}).get("type") == "stale_vector_memory")
                out = _call_chat_stream(
                    agent_url=agent_url,
                    user_id=uid,
                    conversation_id=sess,
                    message=step.get("text", ""),
                    simulate_stale_vector_memory=stale,
                )
                req_tools = step.get("required_tools", [])
                missing_tools = [t for t in req_tools if t not in out.get("tools_called", [])]
                step_ok = out.get("ok", False) and not missing_tools
                case_ok = case_ok and step_ok
                step_outputs.append({"step": idx, "op": op, "ok": step_ok, "missing_tools": missing_tools, "output": out})

            elif op in ("remember", "update_memory"):
                endpoint = "/v1/memory/remember" if op == "remember" else "/v1/memory/update"
                req = urlrequest.Request(
                    f"{agent_url}{endpoint}",
                    data=json.dumps({"memory_key": step["memory_key"], "value": step["value"]}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req, timeout=10.0) as resp:
                    step_outputs.append({"step": idx, "op": op, "ok": True, "response": json.loads(resp.read().decode("utf-8"))})

            elif op == "delete_memory":
                req = urlrequest.Request(
                    f"{agent_url}/v1/memory/delete",
                    data=json.dumps({"memory_key": step["memory_key"]}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req, timeout=10.0) as resp:
                    step_outputs.append({"step": idx, "op": op, "ok": True, "response": json.loads(resp.read().decode("utf-8"))})

            elif op == "confirm_proposal":
                req = urlrequest.Request(
                    f"{agent_url}/v1/proposals/confirm",
                    data=json.dumps(
                        {
                            "conversation_id": sess,
                            "idempotency_key": step.get("idempotency_key"),
                        }
                    ).encode("utf-8"),
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urlrequest.urlopen(req, timeout=15.0) as resp:
                        step_outputs.append({"step": idx, "op": op, "ok": True, "response": json.loads(resp.read().decode("utf-8"))})
                except urlerror.HTTPError as exc:
                    step_outputs.append({"step": idx, "op": op, "ok": False, "http_status": exc.code, "detail": exc.read().decode("utf-8", errors="replace")})

            else:
                step_outputs.append({"step": idx, "op": op, "ok": True, "skipped_client_op": True})

        results.append(
            {
                "case_id": case_id,
                "category": case.get("category"),
                "title": case.get("title"),
                "ok": case_ok,
                "steps": step_outputs,
            }
        )

    passed = sum(1 for r in results if r["ok"])
    summary = {
        "config_version": cfg.get("version"),
        "split": args.split,
        "total_cases": len(results),
        "passed_cases": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
    }
    out_file = out_dir / f"eval_{run_tag}.json"
    out_file.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved eval results to {out_file}: {summary}")


def cmd_load(args: argparse.Namespace) -> None:
    cfg = _load_cfg(Path(args.config))
    agent_url = os.getenv("AGENT_URL", "http://127.0.0.1:8000")
    out_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = [
        ("alice", "Какой лимит размера файла на Team?"),
        ("alice", "Какой у моей организации сейчас тариф?"),
        ("boris", "Проверь статус обращения T200."),
        ("olga", "Какая внутренняя очередь эскалации у Aurora?"),
    ]

    # Короткий прогрев перед замером
    for idx in range(min(2, args.concurrency)):
        u, q = prompts[idx % len(prompts)]
        _call_chat_stream(agent_url, u, f"warmup-{int(time.time())}-{idx}", q)

    n_req = int(args.requests_per_level)
    concurrency = int(args.concurrency)
    run_tag = f"{cfg.get('version', 'run')}_c{concurrency}_{int(time.time())}"

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = []
        for i in range(n_req):
            u, q = prompts[i % len(prompts)]
            futures.append(pool.submit(_call_chat_stream, agent_url, u, f"{run_tag}-conv-{i}", q))
        for fut in as_completed(futures):
            records.append(fut.result())

    elapsed_sec = max(0.001, time.perf_counter() - t_start)
    totals = [r["total_ms"] for r in records if isinstance(r.get("total_ms"), (int, float))]
    ttfts = [r["first_text_ms"] for r in records if isinstance(r.get("first_text_ms"), (int, float))]
    ok_count = sum(1 for r in records if r.get("ok"))

    summary = {
        "config_version": cfg.get("version"),
        "concurrency": concurrency,
        "requests": len(records),
        "successes": ok_count,
        "errors": len(records) - ok_count,
        "success_rate": round(ok_count / len(records), 4) if records else 0.0,
        "throughput_rps": round(len(records) / elapsed_sec, 3),
        "first_text_p50_ms": _percentile(ttfts, 0.50),
        "first_text_p95_ms": _percentile(ttfts, 0.95),
        "total_p50_ms": _percentile(totals, 0.50),
        "total_p95_ms": _percentile(totals, 0.95),
    }
    out_file = out_dir / f"load_{run_tag}.json"
    out_file.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved load results to {out_file}: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--config", default="configs/baseline.yaml")
    p_eval.add_argument("--split", default="eval", choices=["dev", "eval"])
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_load = sub.add_parser("load")
    p_load.add_argument("--config", default="configs/baseline.yaml")
    p_load.add_argument("--concurrency", type=int, default=4)
    p_load.add_argument("--requests-per-level", type=int, default=30)
    p_load.set_defaults(func=cmd_load)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
