import argparse
import json
from pathlib import Path

from settings import load_config
from rag_core import query_collection


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--collection", default=cfg.rag.default_collection)
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    results = query_collection(
        cfg=cfg.ollama,
        persist_dir=cfg.rag.persist_dir,
        collection=args.collection,
        query=args.question,
        top_k=args.top_k,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
