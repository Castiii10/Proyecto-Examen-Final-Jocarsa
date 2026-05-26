import argparse
from pathlib import Path

from ollama_client import generate_text
from rag_core import query_collection
from settings import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--collection", default=cfg.rag.default_collection)
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    chunks = query_collection(
        cfg=cfg.ollama,
        persist_dir=cfg.rag.persist_dir,
        collection=args.collection,
        query=args.question,
        top_k=args.top_k,
    )
    context = "\n\n".join(
        f"[{i+1}] source={c['metadata'].get('source')} chunk={c['metadata'].get('chunk_index')}\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    system = "Eres un asistente. Responde en español. Usa el contexto proporcionado. Si el contexto no basta, dilo."
    prompt = f"Pregunta:\n{args.question}\n\nContexto:\n{context}\n\nRespuesta:"
    answer = generate_text(cfg.ollama, prompt=prompt, system=system, temperature=0.2).strip()
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
