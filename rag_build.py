import argparse
from pathlib import Path

from settings import load_config
from rag_core import build_collection_from_texts


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("--collection", default=cfg.rag.default_collection)
    p.add_argument("--corpus", default=str(project_root / "corpus"))
    args = p.parse_args()

    corpus_dir = Path(args.corpus)
    sources: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.glob("**/*.txt")):
        sources.append((str(path.relative_to(project_root)), path.read_text(encoding="utf-8")))

    count = build_collection_from_texts(
        cfg=cfg.ollama,
        persist_dir=cfg.rag.persist_dir,
        collection=args.collection,
        sources=sources,
        chunk_chars=cfg.rag.chunk_chars,
        chunk_overlap=cfg.rag.chunk_overlap,
    )
    print(f"Chunks indexados: {count}")
    print(f"Colección: {args.collection}")
    print(f"Persistencia: {cfg.rag.persist_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
