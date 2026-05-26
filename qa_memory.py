import json
from dataclasses import dataclass
from pathlib import Path

import chromadb

from ollama_client import OllamaConfig, embed_texts


@dataclass(frozen=True)
class QAPair:
    q: str
    a: str


def load_pairs(path: Path) -> list[QAPair]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[QAPair] = []
    for item in data:
        out.append(QAPair(q=str(item["q"]), a=str(item["a"])))
    return out


def build_qa_memory(cfg: OllamaConfig, persist_dir: Path, collection: str, pairs: list[QAPair]) -> int:
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    col = client.get_or_create_collection(name=collection)
    questions = [p.q for p in pairs]
    embeddings = embed_texts(cfg, questions)
    col.upsert(
        ids=[f"qa_{i}" for i in range(len(pairs))],
        documents=questions,
        metadatas=[{"answer": p.a} for p in pairs],
        embeddings=embeddings,
    )
    return len(pairs)


def retrieve_best(cfg: OllamaConfig, persist_dir: Path, collection: str, question: str) -> dict | None:
    client = chromadb.PersistentClient(path=str(persist_dir))
    col = client.get_or_create_collection(name=collection)
    q_emb = embed_texts(cfg, [question])[0]
    res = col.query(query_embeddings=[q_emb], n_results=1, include=["documents", "metadatas", "distances", "ids"])
    ids = res.get("ids", [[]])[0]
    if not ids:
        return None
    return {
        "id": ids[0],
        "q": res.get("documents", [[]])[0][0],
        "a": res.get("metadatas", [[]])[0][0].get("answer"),
        "distance": res.get("distances", [[]])[0][0],
    }
