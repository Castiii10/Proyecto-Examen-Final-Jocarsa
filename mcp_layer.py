import json

from ollama_client import OllamaConfig, chat_json, generate_text


ALLOWED_PATHS = {
    "/api/customers",
    "/api/invoices",
    "/api/overdue",
    "/api/invoice_total",
    "/rag/api/query",
}


def nl_to_request(cfg: OllamaConfig, user_question: str) -> dict:
    instruction = (
        "Eres un traductor de lenguaje natural a peticiones HTTP internas. "
        "Debes elegir el endpoint correcto y parámetros. "
        "No inventes endpoints fuera de la lista permitida."
    )
    schema_hint = """{
  "method": "GET",
  "path": "/api/customers | /api/invoices | /api/overdue | /api/invoice_total | /rag/api/query",
  "query": { "status?": "paid|open|overdue", "customer_id?": "C001", "q?": "texto", "collection?": "nombre", "top_k?": 5 }
}"""
    req = chat_json(cfg, instruction=instruction, user_text=user_question, schema_hint=schema_hint)
    method = str(req.get("method", "GET")).upper()
    path = str(req.get("path", ""))
    query = req.get("query", {})
    if method != "GET":
        raise ValueError(f"Solo se permite GET. Recibido: {method}")
    if path not in ALLOWED_PATHS:
        raise ValueError(f"Path no permitido: {path}")
    if not isinstance(query, dict):
        raise ValueError("query debe ser un objeto JSON")
    return {"method": "GET", "path": path, "query": query}


def interpret_response(cfg: OllamaConfig, user_question: str, api_request: dict, api_response: dict) -> str:
    system = "Eres un asistente. Responde en español, claro y directo. No muestres JSON salvo que te lo pidan."
    prompt = (
        "Pregunta del usuario:\n"
        f"{user_question}\n\n"
        "Petición ejecutada:\n"
        f"{json.dumps(api_request, ensure_ascii=False, indent=2)}\n\n"
        "Datos devueltos por el SaaS:\n"
        f"{json.dumps(api_response, ensure_ascii=False, indent=2)}\n\n"
        "Respuesta final para humano:"
    )
    return generate_text(cfg, prompt=prompt, system=system, temperature=0.2).strip()
