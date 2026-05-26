import json
import time
from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    chat_model: str
    embed_model: str


class OllamaError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, timeout_s: int = 120) -> dict:
    try:
        response = requests.post(url, json=payload, timeout=timeout_s)
    except requests.RequestException as exc:
        raise OllamaError(f"No se pudo conectar con Ollama en {url}. ¿Está ejecutándose? Error: {exc}") from exc
    if response.status_code >= 400:
        raise OllamaError(f"Error HTTP {response.status_code} en Ollama: {response.text}")
    try:
        return response.json()
    except ValueError as exc:
        raise OllamaError(f"Respuesta no-JSON desde Ollama: {response.text[:500]}") from exc


def healthcheck(base_url: str) -> bool:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def list_tags(base_url: str) -> list[str]:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=10)
    except requests.RequestException as exc:
        raise OllamaError(f"No se pudo conectar con Ollama en {base_url}. Error: {exc}") from exc
    if r.status_code >= 400:
        raise OllamaError(f"Error HTTP {r.status_code} en Ollama: {r.text}")
    data = r.json()
    models = data.get("models", [])
    out: list[str] = []
    for m in models:
        name = m.get("name")
        if isinstance(name, str):
            out.append(name)
    return out


def embed_texts(cfg: OllamaConfig, texts: list[str]) -> list[list[float]]:
    url = f"{cfg.base_url.rstrip('/')}/api/embeddings"
    embeddings: list[list[float]] = []
    for t in texts:
        payload = {"model": cfg.embed_model, "prompt": t}
        out = _post_json(url, payload, timeout_s=120)
        emb = out.get("embedding")
        if not isinstance(emb, list):
            raise OllamaError(f"Embeddings inválidos: {out}")
        embeddings.append([float(x) for x in emb])
    return embeddings


def generate_text(cfg: OllamaConfig, prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
    url = f"{cfg.base_url.rstrip('/')}/api/generate"
    payload: dict = {"model": cfg.chat_model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}}
    if system:
        payload["system"] = system
    out = _post_json(url, payload, timeout_s=180)
    text = out.get("response")
    if not isinstance(text, str):
        raise OllamaError(f"Respuesta inválida: {out}")
    return text


def chat_json(cfg: OllamaConfig, instruction: str, user_text: str, schema_hint: str) -> dict:
    system = instruction.strip()
    prompt = (
        "Devuelve SOLO un JSON válido y nada más.\n"
        f"Esquema objetivo:\n{schema_hint}\n\n"
        f"Entrada:\n{user_text}\n"
    )
    raw = generate_text(cfg, prompt=prompt, system=system, temperature=0)
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise OllamaError(f"No se encontró un JSON en la salida del modelo: {raw[:500]}")
    candidate = raw[start : end + 1]
    try:
        return json.loads(candidate)
    except ValueError as exc:
        raise OllamaError(f"JSON inválido desde el modelo: {candidate[:500]}") from exc


def timed_generate(cfg: OllamaConfig, prompt: str, system: str | None = None) -> tuple[str, float]:
    t0 = time.perf_counter()
    text = generate_text(cfg, prompt=prompt, system=system)
    dt = time.perf_counter() - t0
    return text, dt
