from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb

from ollama_client import OllamaConfig, embed_texts


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def chunk_text(text: str, chunk_chars: int, overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + chunk_chars, n)
        out.append(text[i:j])
        if j == n:
            break
        i = max(0, j - overlap)
    return out


def stable_id(collection: str, source: str, index: int, content: str) -> str:
    h = hashlib.sha256()
    h.update(collection.encode("utf-8"))
    h.update(b"\n")
    h.update(source.encode("utf-8"))
    h.update(b"\n")
    h.update(str(index).encode("utf-8"))
    h.update(b"\n")
    h.update(content.encode("utf-8"))
    return h.hexdigest()


def get_client(persist_dir: Path) -> chromadb.ClientAPI:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def build_collection_from_texts(
    cfg: OllamaConfig,
    persist_dir: Path,
    collection: str,
    sources: list[tuple[str, str]],
    chunk_chars: int,
    chunk_overlap: int,
) -> int:
    client = get_client(persist_dir)
    col = client.get_or_create_collection(name=collection)
    chunks: list[Chunk] = []
    for source_name, raw in sources:
        parts = chunk_text(raw, chunk_chars=chunk_chars, overlap=chunk_overlap)
        for idx, part in enumerate(parts):
            cid = stable_id(collection, source_name, idx, part)
            chunks.append(Chunk(id=cid, text=part, metadata={"source": source_name, "chunk_index": idx}))
    if not chunks:
        return 0
    embeddings = embed_texts(cfg, [c.text for c in chunks])
    col.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
        embeddings=embeddings,
    )
    return len(chunks)


def query_collection(
    cfg: OllamaConfig,
    persist_dir: Path,
    collection: str,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    client = get_client(persist_dir)
    col = client.get_or_create_collection(name=collection)
    q_emb = embed_texts(cfg, [query])[0]
    res = col.query(query_embeddings=[q_emb], n_results=top_k, include=["documents", "metadatas", "distances"])
    out: list[dict] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append({"id": cid, "text": doc, "metadata": meta, "distance": dist})
    return out
