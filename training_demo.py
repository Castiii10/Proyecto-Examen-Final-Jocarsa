import argparse
import json
from pathlib import Path

from ollama_client import generate_text, healthcheck
from qa_memory import retrieve_best
from settings import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("--question", default="¿Qué es MCP en el contexto de IA y aplicaciones?")
    p.add_argument("--collection", default="qa_memory")
    args = p.parse_args()

    if not healthcheck(cfg.ollama.base_url):
        raise SystemExit(f"Ollama no responde en {cfg.ollama.base_url}.")

    system = "Responde en español, en 4-6 líneas, de forma clara."

    before = generate_text(cfg.ollama, prompt=args.question, system=system, temperature=0.3).strip()

    example = retrieve_best(cfg.ollama, cfg.rag.persist_dir, args.collection, args.question)
    if not example:
        raise SystemExit("No hay memoria entrenada. Ejecuta train_qa_memory.py primero.")

    few_shot = {
        "pregunta_ejemplo": example["q"],
        "respuesta_ejemplo": example["a"],
        "distancia": example["distance"],
    }

    after_prompt = (
        "Aprende del ejemplo y contesta la nueva pregunta usando el mismo contenido y estilo.\n\n"
        f"Ejemplo (JSON):\n{json.dumps(few_shot, ensure_ascii=False, indent=2)}\n\n"
        f"Nueva pregunta:\n{args.question}\n\n"
        "Respuesta:"
    )
    after = generate_text(cfg.ollama, prompt=after_prompt, system=system, temperature=0.2).strip()

    print("ANTES:")
    print(before)
    print("\nDESPUÉS:")
    print(after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
