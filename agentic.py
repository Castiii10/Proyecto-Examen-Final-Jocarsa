import json
from dataclasses import dataclass
from pathlib import Path

from ollama_client import OllamaConfig, chat_json, generate_text
from rag_core import query_collection
from saas_backend import overdue_summary, seed_data
from settings import load_config


@dataclass
class ToolResult:
    name: str
    output: dict


def run_agent(cfg: OllamaConfig, persist_dir: Path, collection: str, mission: str, max_steps: int = 6) -> str:
    customers, invoices = seed_data()
    history: list[ToolResult] = []

    tool_schema = """{
  "tool": "overdue_summary | rag_query | final",
  "input": { "q?": "texto", "top_k?": 5, "answer?": "texto" }
}"""

    for step in range(1, max_steps + 1):
        observation = [{"tool": h.name, "output": h.output} for h in history]
        instruction = (
            "Eres un agente autónomo no conversacional. "
            "Debes cumplir la misión con el mínimo de pasos. "
            "Elige una herramienta o finaliza."
        )
        user_text = json.dumps(
            {"mission": mission, "step": step, "available_tools": ["overdue_summary", "rag_query", "final"], "history": observation},
            ensure_ascii=False,
        )
        action = chat_json(cfg, instruction=instruction, user_text=user_text, schema_hint=tool_schema)
        tool = str(action.get("tool", "")).strip()
        inp = action.get("input", {}) if isinstance(action.get("input"), dict) else {}

        if tool == "overdue_summary":
            out = {"rows": overdue_summary(customers, invoices)}
            history.append(ToolResult(name="overdue_summary", output=out))
            continue

        if tool == "rag_query":
            q = str(inp.get("q", mission))
            top_k = int(inp.get("top_k", 5))
            chunks = query_collection(cfg, persist_dir=persist_dir, collection=collection, query=q, top_k=top_k)
            history.append(ToolResult(name="rag_query", output={"q": q, "chunks": chunks}))
            continue

        if tool == "final":
            system = "Redacta la entrega final en español, con viñetas, concisa."
            prompt = (
                "Misión:\n"
                f"{mission}\n\n"
                "Evidencias (historial de herramientas):\n"
                f"{json.dumps(observation, ensure_ascii=False, indent=2)}\n\n"
                "Entrega final:"
            )
            return generate_text(cfg, prompt=prompt, system=system, temperature=0.2).strip()

        history.append(ToolResult(name="error", output={"message": f"Herramienta inválida: {tool}", "action": action}))

    system = "Responde en español."
    prompt = (
        "No se pudo completar la misión en pasos limitados.\n\n"
        f"Misión: {mission}\n\nHistorial:\n{json.dumps([{'tool': h.name, 'output': h.output} for h in history], ensure_ascii=False, indent=2)}"
    )
    return generate_text(cfg, prompt=prompt, system=system, temperature=0.2).strip()


def main() -> int:
    project_root = Path(__file__).resolve().parent
    app_cfg = load_config(project_root)
    mission = "Genera un informe de morosidad (facturas overdue) y explica qué es MCP usando el RAG."
    result = run_agent(
        cfg=app_cfg.ollama,
        persist_dir=app_cfg.rag.persist_dir,
        collection=app_cfg.rag.default_collection,
        mission=mission,
        max_steps=6,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
