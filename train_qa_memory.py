import argparse
from pathlib import Path

from qa_memory import build_qa_memory, load_pairs
from settings import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default=str(project_root / "qa_pairs.json"))
    p.add_argument("--collection", default="qa_memory")
    args = p.parse_args()

    pairs = load_pairs(Path(args.pairs))
    count = build_qa_memory(cfg.ollama, cfg.rag.persist_dir, args.collection, pairs)
    print(f"Pares entrenados: {count}")
    print(f"Colección: {args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
