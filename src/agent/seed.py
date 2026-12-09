from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from src.agent.rag import OllamaEmbeddings, QdrantKnowledgeStore
from src.agent.storage import AgentStorage


def load_config(config_path: Path) -> dict:
    raw = config_path.read_text(encoding="utf-8")
    expanded = os.path.expandvars(raw)
    return yaml.safe_load(expanded)


def run_seed(config_path: Path, knowledge_path: Path) -> dict:
    cfg = load_config(config_path)
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql://nimbusdesk:nimbusdesk@127.0.0.1:5432/nimbusdesk",
    )
    qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    ollama_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434")

    storage = AgentStorage(db_url)
    storage.init_schema()

    ret_cfg = cfg.get("retrieval", {})
    emb_model = ret_cfg.get("embedding_model", "nomic-embed-text")
    idx_ver = ret_cfg.get("index_version", "idx-v1")
    collection_name = f"nimbusdesk_knowledge_{idx_ver.replace('-', '_')}"

    embedder = OllamaEmbeddings(base_url=ollama_url, model=emb_model)
    store = QdrantKnowledgeStore(
        qdrant_url=qdrant_url,
        collection_name=collection_name,
        embedder=embedder,
        index_version=idx_ver,
    )
    stats = store.index_jsonl(
        knowledge_path,
        chunk_size=int(ret_cfg.get("chunk_size", 400)),
        chunk_overlap=int(ret_cfg.get("chunk_overlap", 60)),
    )
    return {"schema": "ok", "index": stats, "collection": collection_name}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--knowledge", default="data/knowledge.jsonl")
    args = parser.parse_args()
    res = run_seed(Path(args.config), Path(args.knowledge))
    print("Seed result:", res)


if __name__ == "__main__":
    main()
