# AGENTS.md

TFI de AI Engineering: asistente de alquileres con arquitectura hexagonal (puertos/adaptadores), RAG híbrido FAISS+BM25, agente LangGraph, API FastAPI y servidor MCP. Código, docstrings, mensajes y tests están en español: mantené esa convención (nombres de clases/funciones incluidos).

## Comandos

El repo vive en WSL y el venv es POSIX (`.venv/bin/`). Desde Windows/OpenCode no uses `.venv\Scripts\python.exe`; ejecutá:

```bash
wsl -d Ubuntu -- bash -lc "cd /home/usuario/proyectos/tfi-ai-engineering && <comando>"
```

Dentro de WSL, verificación en el mismo orden que CI:

```bash
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src
.venv/bin/python -m pytest tests/unit tests/integration -q   # 131 tests, sin red
.venv/bin/python -m pytest tests/unit/test_agent.py::test_rutas_condicionales -q
```

Setup si falta el venv: `pip install -e ".[dev]"`. Python soportado: `>=3.10`; CI usa 3.12.

## Arquitectura

- `domain/` solo stdlib; `application/use_cases/` depende de puertos (ABC) y dominio; `adapters/outbound/` implementa puertos; `adapters/inbound/` (API, MCP) los consume. `config.py` es el composition root y expone el singleton `config`.
- Excepción deliberada: `application/use_cases/agent/` importa `langgraph`/`langchain_core`; queda aislado detrás de `AgenteConversacional`.
- Los casos de uso guardan referencias a los adaptadores inyectados. Tras reemplazarlos hay que llamar a `config.crear_use_cases()`; el fixture `config_aislado` de `tests/conftest.py` ya lo hace.
- Los tests no deben tocar red ni la DB real: importan los `.txt` versionados a una SQLite temporal (`tmp_path`), usan el retriever FAISS+BM25 real con `FakeLLM` (único doble, embeddings deterministas) y un `Tracer` real a JSONL temporal; `conftest.py` desactiva LangSmith porque la trazabilidad es local.
- Errores de dominio → HTTP: al agregar una excepción en `domain/errors.py`, mapeala en `_MAPA_HTTP` de `adapters/inbound/api/main.py`.

## Datos y ejecución

- Artefactos generados e ignorados por git: `data/datos.db`, `data/index/`, `data/checkpoints.db`, `data/trazas.jsonl`, `data/fastembed_cache/`. No los edites a mano.
- Fuente de verdad de los datos estructurados: `data/estructurado/catalogo_inmuebles.txt` (bloques `[[inmueble]]`) y la cabecera clave: valor de `data/documentos/contratos/*.txt`. SQLite es un derivado reconstruible: `scripts/importar_datos.py` sincroniza (upsert + eliminación de IDs obsoletos) sin tocar `visitas` ni `solicitudes_aprobacion`; `scripts/inicializar.py` importa solo si la DB está vacía.
- `python scripts/inicializar.py` importa SQLite y construye el índice si faltan; sin índice, `/consulta` responde "no encontré información". El índice requiere `OPENAI_API_KEY` y descarga el modelo ONNX (~90 MB) la primera vez.
- El corpus son `data/documentos/**/*.txt` con marcas `[[Pagina N]]` (11 documentos: 6 base + `contratos/contrato_001..005`); el chunking es por página (150 palabras, solape 30) para que las citas documento+página sean exactas. La indexación es recursiva y el nombre de documento es la ruta relativa POSIX (`contratos/contrato_001.txt`). Si agregás un `.txt`, ojo: `.gitignore` ignora `*.txt`, así que hace falta `git add -f`.
- La primera carga de embeddings tarda 1–2 min (caché en frío); el healthcheck de compose tiene `start_period: 90s`. `config.inicializar()` y `llm.precalentar()` mitigan la latencia.
- Docker: `docker compose up -d --build`; el servicio `init` debe terminar antes que `api`. MCP por stdio con `docker compose --profile mcp run --rm mcp`.

## Evaluación y estado real

- `tests/eval/run_golden.py --modo recuperacion` no usa LLM (Hit@5/MRR/citas + costos deterministas). `--modo completo` requiere cuota de LLM.
- La cuenta de OpenRouter puede estar sin créditos/cupo: los `null` en `tests/eval/golden_results.jsonl` y las secciones "pendiente" del README son intencionales. No inventes resultados; medí antes de actualizar el README o `docs/resultados/`.
- Correr la evaluación reescribe `tests/eval/golden_results.jsonl` (archivo versionado): revisá el diff antes de commitear.
- `scripts/comparar_retrievers.py` y `scripts/analizar_trazas.py` requieren índice y/o trazas locales ya generadas.

## Configuración

- Copiar `.env.example` a `.env`; `.env` está ignorado y nunca debe commitearse.
- Clave `sk-or-...` → OpenRouter automático, embeddings locales (fastembed) y modelos `:free` con fallbacks. Clave `sk-...` + `OPENAI_BASE_URL` → OpenAI directo y `text-embedding-3-small`.
- Ruff: line-length 100, target py310. Mypy: Python 3.12, `ignore_missing_imports`.
