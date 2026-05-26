import json
from pathlib import Path

from flask import Flask, jsonify, request

from mcp_layer import interpret_response, nl_to_request
from rag_core import build_collection_from_texts, query_collection
from saas_backend import invoice_total, list_customers, list_invoices, overdue_summary, seed_data, today_iso
from settings import load_config


def create_app() -> Flask:
    project_root = Path(__file__).resolve().parent
    app_cfg = load_config(project_root)
    customers, invoices = seed_data()

    app = Flask(__name__)

    def dispatch(path: str, query: dict) -> dict:
        if path == "/api/customers":
            return {"customers": list_customers(customers), "today": today_iso()}
        if path == "/api/invoices":
            status = query.get("status")
            customer_id = query.get("customer_id")
            return {"invoices": list_invoices(invoices, status=status, customer_id=customer_id), "today": today_iso()}
        if path == "/api/overdue":
            return {"overdue": overdue_summary(customers, invoices), "today": today_iso()}
        if path == "/api/invoice_total":
            customer_id = str(query.get("customer_id", "")).strip()
            if not customer_id:
                return {"error": "customer_id requerido", "today": today_iso()}
            return {"customer_id": customer_id, "total_eur": invoice_total(invoices, customer_id), "today": today_iso()}
        if path == "/rag/api/query":
            q = str(query.get("q", "")).strip()
            if not q:
                return {"error": "q requerido"}
            collection = str(query.get("collection", app_cfg.rag.default_collection))
            top_k = int(query.get("top_k", 5))
            chunks = query_collection(
                cfg=app_cfg.ollama,
                persist_dir=app_cfg.rag.persist_dir,
                collection=collection,
                query=q,
                top_k=top_k,
            )
            return {"collection": collection, "q": q, "chunks": chunks}
        return {"error": f"Path no soportado: {path}"}

    @app.get("/")
    def index():
        html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Examen IA + RAG + MCP</title>
  <style>
    :root {{
      --bg0: #0b1020;
      --bg1: #0f172a;
      --card: rgba(255,255,255,0.06);
      --card2: rgba(255,255,255,0.08);
      --stroke: rgba(255,255,255,0.14);
      --stroke2: rgba(255,255,255,0.22);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.72);
      --brand: #8ad6ff;
      --brand2: #a78bfa;
      --shadow: 0 18px 55px rgba(0,0,0,0.45);
      --radius: 16px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      color: var(--text);
      background:
        radial-gradient(900px 520px at 15% 12%, rgba(138,214,255,0.18), transparent 55%),
        radial-gradient(900px 520px at 85% 18%, rgba(167,139,250,0.16), transparent 60%),
        radial-gradient(900px 520px at 50% 85%, rgba(34,211,238,0.12), transparent 60%),
        linear-gradient(180deg, var(--bg0), var(--bg1));
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 38px; }}
    header {{
      display: flex;
      gap: 14px;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 18px;
    }}
    .title h1 {{
      margin: 0;
      font-size: 26px;
      letter-spacing: -0.02em;
    }}
    .title p {{ margin: 8px 0 0; color: var(--muted); max-width: 68ch; }}
    .pill {{
      display: inline-flex;
      gap: 8px;
      align-items: center;
      padding: 8px 10px;
      border-radius: 999px;
      border: 1px solid var(--stroke);
      background: rgba(255,255,255,0.04);
      color: var(--muted);
      box-shadow: 0 12px 30px rgba(0,0,0,0.22);
      font-size: 12px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
    }}
    @media (min-width: 980px) {{
      .grid {{ grid-template-columns: 1fr 1fr; }}
      .span-2 {{ grid-column: span 2; }}
    }}
    .card {{
      border: 1px solid var(--stroke);
      border-radius: var(--radius);
      background: linear-gradient(180deg, var(--card2), var(--card));
      box-shadow: var(--shadow);
      padding: 18px;
      backdrop-filter: blur(10px);
    }}
    .card h2 {{
      margin: 0 0 12px;
      font-size: 15px;
      letter-spacing: 0.02em;
      text-transform: uppercase;
      color: rgba(255,255,255,0.84);
    }}
    .kv {{ display: grid; gap: 8px; }}
    .kv div {{ color: var(--muted); }}
    code {{
      background: rgba(255,255,255,0.08);
      padding: 3px 8px;
      border-radius: 10px;
      border: 1px solid rgba(255,255,255,0.12);
      color: rgba(255,255,255,0.88);
    }}
    a {{
      color: var(--brand);
      text-decoration: none;
    }}
    a:hover {{ text-decoration: underline; }}
    .row {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      align-items: start;
    }}
    @media (min-width: 760px) {{
      .row {{ grid-template-columns: 1fr 200px; }}
    }}
    input, textarea {{
      width: 100%;
      padding: 12px 12px;
      border-radius: 14px;
      border: 1px solid var(--stroke);
      background: rgba(0,0,0,0.28);
      color: var(--text);
      outline: none;
    }}
    input:focus, textarea:focus {{
      border-color: rgba(138,214,255,0.7);
      box-shadow: 0 0 0 4px rgba(138,214,255,0.12);
    }}
    button {{
      width: 100%;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.18);
      background: linear-gradient(135deg, rgba(138,214,255,0.85), rgba(167,139,250,0.85));
      color: #061018;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 14px 28px rgba(0,0,0,0.35);
    }}
    button:hover {{ filter: brightness(1.03); }}
    button:active {{ transform: translateY(1px); }}
    pre {{
      margin: 12px 0 0;
      white-space: pre-wrap;
      background: rgba(0,0,0,0.35);
      border: 1px solid rgba(255,255,255,0.14);
      padding: 12px;
      border-radius: 14px;
      overflow: auto;
      color: rgba(255,255,255,0.86);
    }}
    .actions {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
    }}
    @media (min-width: 760px) {{
      .actions {{ grid-template-columns: 1fr 1fr; }}
    }}
    .btnlink {{
      display: block;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.14);
      background: rgba(255,255,255,0.06);
      box-shadow: 0 12px 26px rgba(0,0,0,0.30);
      text-align: center;
      font-weight: 650;
    }}
    .btnlink:hover {{
      background: rgba(255,255,255,0.08);
      text-decoration: none;
    }}
  </style>
</head>
<body>
  <div class="wrap">
  <header>
    <div class="title">
      <h1>Proyecto de examen (IA, RAG, MCP, agente, CSS3D)</h1>
      <p>MiniSaaS con capa MCP, RAG con ChromaDB y una demo CSS3D que visualiza chunks.</p>
    </div>
    <div class="pill">Ollama · <span>{app_cfg.ollama.chat_model}</span> · <span>{app_cfg.ollama.embed_model}</span></div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Estado</h2>
      <div class="kv">
        <div>Ollama: <code>{app_cfg.ollama.base_url}</code></div>
        <div>Modelo chat: <code>{app_cfg.ollama.chat_model}</code></div>
        <div>Modelo embeddings: <code>{app_cfg.ollama.embed_model}</code></div>
        <div>RAG persist: <code>{app_cfg.rag.persist_dir}</code></div>
      </div>
    </div>

    <div class="card span-2">
      <h2>MCP (humano → petición → SaaS → humano)</h2>
      <div class="row">
        <div>
          <input id="mcp_q" value="¿Qué clientes tienen facturas vencidas y cuánto deben?" />
        </div>
        <div>
          <button onclick="mcpAsk()">Preguntar</button>
        </div>
      </div>
      <pre id="mcp_out"></pre>
    </div>

    <div class="card">
      <h2>RAG empaquetado (entrenar tu colección)</h2>
      <div class="actions">
        <a class="btnlink" href="/rag">Abrir interfaz RAG</a>
        <a class="btnlink" href="/rag/api/query?q=%C2%BFQu%C3%A9%20es%20MCP%3F&top_k=3">Probar API RAG</a>
      </div>
    </div>

    <div class="card">
      <h2>CSS3D + RAG</h2>
      <div class="actions">
        <a class="btnlink" href="/css3d">Abrir demo CSS3D</a>
        <a class="btnlink" href="/config">Ver configuración</a>
      </div>
    </div>
  </div>

  <script>
    async function mcpAsk() {{
      const q = document.getElementById('mcp_q').value;
      const r = await fetch('/mcp/ask?q=' + encodeURIComponent(q));
      const j = await r.json();
      document.getElementById('mcp_out').textContent = JSON.stringify(j, null, 2);
    }}
  </script>
  </div>
</body>
</html>"""
        return html

    @app.get("/api/customers")
    def api_customers():
        return jsonify(dispatch("/api/customers", {}))

    @app.get("/api/invoices")
    def api_invoices():
        return jsonify(dispatch("/api/invoices", dict(request.args)))

    @app.get("/api/overdue")
    def api_overdue():
        return jsonify(dispatch("/api/overdue", {}))

    @app.get("/api/invoice_total")
    def api_invoice_total():
        return jsonify(dispatch("/api/invoice_total", dict(request.args)))

    @app.get("/rag/api/query")
    def rag_api_query():
        return jsonify(dispatch("/rag/api/query", dict(request.args)))

    @app.post("/rag/api/build")
    def rag_api_build():
        payload = request.get_json(silent=True) or {}
        collection = request.form.get("collection") or payload.get("collection")
        text = request.form.get("text") or payload.get("text")
        source = request.form.get("source") or payload.get("source")
        if not collection:
            collection = app_cfg.rag.default_collection
        if not text:
            return jsonify({"error": "text requerido"}), 400
        if not source:
            source = "user_text"
        count = build_collection_from_texts(
            cfg=app_cfg.ollama,
            persist_dir=app_cfg.rag.persist_dir,
            collection=str(collection),
            sources=[(str(source), str(text))],
            chunk_chars=app_cfg.rag.chunk_chars,
            chunk_overlap=app_cfg.rag.chunk_overlap,
        )
        return jsonify({"ok": True, "collection": str(collection), "chunks_added": count})

    @app.get("/rag")
    def rag_ui():
        default_text = (project_root / "corpus" / "base.txt").read_text(encoding="utf-8")
        html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>RAG empaquetado</title>
  <style>
    :root {{
      --bg0: #0b1020;
      --bg1: #0f172a;
      --card: rgba(255,255,255,0.06);
      --card2: rgba(255,255,255,0.08);
      --stroke: rgba(255,255,255,0.14);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.72);
      --brand: #8ad6ff;
      --brand2: #a78bfa;
      --shadow: 0 18px 55px rgba(0,0,0,0.45);
      --radius: 16px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      color: var(--text);
      background:
        radial-gradient(900px 520px at 15% 12%, rgba(138,214,255,0.18), transparent 55%),
        radial-gradient(900px 520px at 85% 18%, rgba(167,139,250,0.16), transparent 60%),
        linear-gradient(180deg, var(--bg0), var(--bg1));
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 38px; }}
    header {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }}
    h1 {{
      margin: 0;
      font-size: 22px;
      letter-spacing: -0.02em;
    }}
    .sub {{ margin: 8px 0 0; color: var(--muted); }}
    a {{ color: var(--brand); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    input, textarea {{
      width: 100%;
      padding: 12px 12px;
      border-radius: 14px;
      border: 1px solid var(--stroke);
      background: rgba(0,0,0,0.28);
      color: var(--text);
      outline: none;
    }}
    textarea {{ min-height: 240px; }}
    input:focus, textarea:focus {{
      border-color: rgba(138,214,255,0.7);
      box-shadow: 0 0 0 4px rgba(138,214,255,0.12);
    }}
    button {{
      width: 100%;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.18);
      background: linear-gradient(135deg, rgba(138,214,255,0.85), rgba(167,139,250,0.85));
      color: #061018;
      font-weight: 800;
      cursor: pointer;
      box-shadow: 0 14px 28px rgba(0,0,0,0.35);
    }}
    button:active {{ transform: translateY(1px); }}
    .row {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      align-items: start;
    }}
    @media (min-width: 900px) {{
      .row {{ grid-template-columns: 1fr 240px; }}
    }}
    .card {{
      border: 1px solid var(--stroke);
      border-radius: var(--radius);
      background: linear-gradient(180deg, var(--card2), var(--card));
      box-shadow: var(--shadow);
      padding: 18px;
      margin: 14px 0;
      backdrop-filter: blur(10px);
    }}
    .card h2 {{
      margin: 0 0 10px;
      font-size: 14px;
      letter-spacing: 0.02em;
      text-transform: uppercase;
      color: rgba(255,255,255,0.84);
    }}
    pre {{
      margin: 12px 0 0;
      white-space: pre-wrap;
      background: rgba(0,0,0,0.35);
      border: 1px solid rgba(255,255,255,0.14);
      padding: 12px;
      border-radius: 14px;
      overflow: auto;
      color: rgba(255,255,255,0.86);
    }}
  </style>
</head>
<body>
  <div class="wrap">
  <header>
    <div>
      <h1>RAG empaquetado (Flask)</h1>
      <div class="sub">Indexa texto en ChromaDB (embeddings con Ollama) y consulta los chunks más similares.</div>
    </div>
    <div><a href="/">Inicio</a></div>
  </header>

  <div class="card">
    <h2>1) Entrenar/Indexar</h2>
    <div class="row">
      <div><input id="collection" value="{app_cfg.rag.default_collection}" /></div>
      <div><button onclick="build()">Indexar texto</button></div>
    </div>
    <div style="margin-top:10px;"><input id="source" value="rag_ui_text" /></div>
    <div style="margin-top:10px;"><textarea id="text">{default_text}</textarea></div>
    <pre id="build_out"></pre>
  </div>

  <div class="card">
    <h2>2) Consultar</h2>
    <div class="row">
      <div><input id="q" value="¿Qué es MCP?" /></div>
      <div><button onclick="query()">Buscar chunks</button></div>
    </div>
    <pre id="query_out"></pre>
  </div>

  </div>

  <script>
    async function build() {{
      const collection = document.getElementById('collection').value;
      const source = document.getElementById('source').value;
      const text = document.getElementById('text').value;
      const r = await fetch('/rag/api/build', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ collection, source, text }})
      }});
      const j = await r.json();
      document.getElementById('build_out').textContent = JSON.stringify(j, null, 2);
    }}
    async function query() {{
      const collection = document.getElementById('collection').value;
      const q = document.getElementById('q').value;
      const r = await fetch('/rag/api/query?collection=' + encodeURIComponent(collection) + '&q=' + encodeURIComponent(q) + '&top_k=5');
      const j = await r.json();
      document.getElementById('query_out').textContent = JSON.stringify(j, null, 2);
    }}
  </script>
</body>
</html>"""
        return html

    @app.get("/css3d")
    def css3d():
        html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>CSS3D + RAG</title>
  <style>
    body {{ margin: 0; background: radial-gradient(circle at 20% 10%, #1a1a2e, #050507); color: #f4f4f4; font-family: system-ui, Arial; }}
    header {{ padding: 16px 18px; display: grid; grid-template-columns: 1fr; gap: 10px; }}
    .controls {{ display: grid; grid-template-columns: 1fr 150px 130px; gap: 10px; max-width: 1000px; }}
    input {{ width: 100%; padding: 10px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.2); background: rgba(0,0,0,0.35); color: #fff; }}
    button {{ padding: 10px 14px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.35); background: rgba(255,255,255,0.12); color: #fff; cursor: pointer; }}
    a {{ color: #9bd1ff; }}
    .stage {{ height: calc(100vh - 120px); display: grid; place-items: center; perspective: 1100px; }}
    .carousel {{ position: relative; width: 420px; height: 280px; transform-style: preserve-3d; animation: spin 20s linear infinite; }}
    .panel {{ position: absolute; inset: 0; border-radius: 14px; padding: 14px; box-sizing: border-box; background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18); backdrop-filter: blur(6px); overflow: hidden; }}
    .panel h3 {{ margin: 0 0 8px 0; font-size: 14px; color: #cfe8ff; }}
    .panel p {{ margin: 0; font-size: 13px; opacity: 0.95; white-space: pre-wrap; }}
    .hint {{ max-width: 1000px; opacity: 0.85; }}
    @keyframes spin {{
      0% {{ transform: rotateY(0deg); }}
      100% {{ transform: rotateY(360deg); }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="controls">
      <input id="q" value="¿Qué es RAG y para qué sirve?" />
      <input id="collection" value="{app_cfg.rag.default_collection}" />
      <button onclick="loadChunks()">Cargar</button>
    </div>
    <div class="hint">Visualización CSS3D: cada panel es un chunk devuelto por RAG. <a href="/">Volver</a></div>
  </header>
  <div class="stage">
    <div class="carousel" id="carousel"></div>
  </div>
  <script>
    function makePanel(i, total, chunk) {{
      const panel = document.createElement('div');
      panel.className = 'panel';
      const angle = 360 / total;
      const radius = 520;
      panel.style.transform = 'rotateY(' + (i * angle) + 'deg) translateZ(' + radius + 'px)';
      const h3 = document.createElement('h3');
      const src = chunk?.metadata?.source || 'source';
      const idx = chunk?.metadata?.chunk_index ?? i;
      h3.textContent = 'Chunk ' + idx + ' · ' + src;
      const p = document.createElement('p');
      p.textContent = (chunk?.text || '').slice(0, 520);
      panel.appendChild(h3);
      panel.appendChild(p);
      return panel;
    }}

    async function loadChunks() {{
      const q = document.getElementById('q').value;
      const collection = document.getElementById('collection').value;
      const r = await fetch('/rag/api/query?q=' + encodeURIComponent(q) + '&collection=' + encodeURIComponent(collection) + '&top_k=8');
      const j = await r.json();
      const chunks = j.chunks || [];
      const carousel = document.getElementById('carousel');
      carousel.innerHTML = '';
      const total = Math.max(1, chunks.length);
      for (let i=0; i<total; i++) {{
        carousel.appendChild(makePanel(i, total, chunks[i]));
      }}
    }}

    loadChunks();
  </script>
</body>
</html>"""
        return html

    @app.get("/mcp/ask")
    def mcp_ask():
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify({"error": "q requerido"}), 400
        try:
            api_req = nl_to_request(app_cfg.ollama, q)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        api_res = dispatch(api_req["path"], api_req.get("query", {}))
        answer = interpret_response(app_cfg.ollama, q, api_req, api_res)
        return jsonify({"question": q, "api_request": api_req, "api_response": api_res, "answer": answer})

    @app.get("/config")
    def config_view():
        return jsonify(
            {
                "ollama_base_url": app_cfg.ollama.base_url,
                "chat_model": app_cfg.ollama.chat_model,
                "embed_model": app_cfg.ollama.embed_model,
                "model_rationale": app_cfg.model_rationale,
                "rag": {
                    "persist_dir": str(app_cfg.rag.persist_dir),
                    "default_collection": app_cfg.rag.default_collection,
                    "chunk_chars": app_cfg.rag.chunk_chars,
                    "chunk_overlap": app_cfg.rag.chunk_overlap,
                },
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=True)
