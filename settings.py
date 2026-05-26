import json
from dataclasses import dataclass
from pathlib import Path

from ollama_client import OllamaConfig


@dataclass(frozen=True)
class RagConfig:
    persist_dir: Path
    default_collection: str
    chunk_chars: int
    chunk_overlap: int


@dataclass(frozen=True)
class AppConfig:
    ollama: OllamaConfig
    rag: RagConfig
    model_rationale: dict


def load_config(project_root: Path) -> AppConfig:
    cfg_path = project_root / "config.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    ollama = OllamaConfig(
        base_url=str(data["ollama_base_url"]),
        chat_model=str(data["chat_model"]),
        embed_model=str(data["embed_model"]),
    )
    rag = data["rag"]
    rag_cfg = RagConfig(
        persist_dir=(project_root / rag["persist_dir"]).resolve(),
        default_collection=str(rag["default_collection"]),
        chunk_chars=int(rag["chunk_chars"]),
        chunk_overlap=int(rag["chunk_overlap"]),
    )
    return AppConfig(ollama=ollama, rag=rag_cfg, model_rationale=dict(data.get("model_rationale", {})))
