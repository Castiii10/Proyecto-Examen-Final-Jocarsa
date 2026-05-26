import argparse
import json
from pathlib import Path

from ollama_client import healthcheck, timed_generate
from settings import load_config


def main() -> int:
    project_root = Path(__file__).resolve().parent
    cfg = load_config(project_root)

    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="Resume en 4 puntos qué es RAG.")
    args = p.parse_args()

    print(json.dumps(cfg.model_rationale, ensure_ascii=False, indent=2))
    if not healthcheck(cfg.ollama.base_url):
        raise SystemExit(f"Ollama no responde en {cfg.ollama.base_url}. Inicia Ollama e instala el modelo {cfg.ollama.chat_model}.")

    text, seconds = timed_generate(cfg.ollama, prompt=args.prompt, system="Responde en español.")
    print(f"Modelo: {cfg.ollama.chat_model}")
    print(f"Tiempo (s): {seconds:.3f}")
    print("Salida:")
    print(text.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
