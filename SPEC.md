# SPEC — Asesor de Alquileres e Inmobiliaria (TFI AI Engineering)

Documento técnico de referencia. El detalle de uso, resultados reales y evidencia está en [README.md](README.md); las decisiones están en [`docs/decisiones/`](docs/decisiones/).

## 1. Problema y alcance

Asistente de IA para consultas sobre alquileres en Argentina que combina un corpus normativo/modelo con datos estructurados de inmuebles, contratos y visitas.

**Hace:**
1. Responde consultas sobre el corpus con RAG híbrido (densa + BM25) citando documento y página.
2. Calcula el costo mensual del inquilino de un inmueble (`alquiler + expensas habituales + comisión única/12 solo si el contrato la pone a su cargo`; excluye impuesto inmobiliario y expensas extraordinarias).
3. Verifica si una cláusula contractual es válida/aplicable según el corpus (salida `APLICA` / `NO_APLICA`, explicación y citas).
4. Agenda visitas como acción de escritura que requiere aprobación humana (queda `pendiente_aprobacion` hasta `/aprobar` o `/rechazar`).
5. Expone `agendar_visita` como servidor MCP (stdio) y todo el sistema vía API FastAPI.
6. Orquesta con un agente LangGraph con estado, ruteo condicional y checkpointer SQLite.

**No hace (fuera de alcance):** firma digital, pagos, interfaz gráfica/streaming, autenticación/roles, OCR de PDFs, scraping, WhatsApp, asesoramiento legal vinculante ni memoria conversacional con anáforas (el estado se persiste por `sesion_id`, pero cada turno se enruta con el mensaje actual).

## 2. Arquitectura hexagonal

Diagrama: [`docs/arquitectura.png`](docs/arquitectura.png).

- `domain/`: dataclasses inmutables y errores; **cero imports externos** (solo stdlib).
- `application/ports/`: interfaces ABC (`LLMPort`, `RetrieverPort`, `RepositoryPort`, `ApprovalPort`, `TracerPort`).
- `application/use_cases/`: lógica de negocio. Los casos de uso puros usan solo stdlib + dominio + puertos; el paquete `agent/` importa `langgraph` y `langchain_core` (excepción deliberada por el requisito del grafo, aislada tras `AgenteConversacional`).
- `application/seguridad.py`, `application/pii.py`: detección de prompt injection y enmascarado de PII, sin dependencias externas.
- `adapters/inbound/`: API FastAPI y servidor MCP; validan entrada y delegan en los casos de uso vía `config`.
- `adapters/outbound/`: implementaciones concretas de los puertos.
- `config.py`: composition root; construye adaptadores, casos de uso y agente, e inicializa (importa los `.txt` a SQLite si la DB está vacía, carga el índice y precarga el embedder).

### Tabla puerto → adaptador

| Puerto | Responsabilidad | Adaptador(es) real(es) |
|---|---|---|
| `LLMPort` | Generar texto y embeddings | `OpenAILLM` (OpenAI u OpenRouter; chat con fallbacks) + `LocalEmbeddings` (fastembed ONNX cuando el proveedor es OpenRouter) |
| `RetrieverPort` | Búsqueda híbrida con citas | `FaissBm25Retriever` (FAISS `IndexFlatIP` + BM25Okapi + RRF, umbral denso) |
| `RepositoryPort` | Datos estructurados y visitas | `SqliteRepository` (poblado desde `.txt` por `importador_txt.py`) |
| `ApprovalPort` | Solicitudes de aprobación humana | `SqliteRepository` (misma clase implementa ambos puertos) |
| `TracerPort` | Pasos, latencias, tokens y costos | `Tracer` (JSONL local con PII enmascarada) |

### Estructura real de carpetas

```text
├── README.md / SPEC.md / pyproject.toml
├── Dockerfile / docker-compose.yml / .dockerignore
├── .env.example / .gitignore
├── .github/workflows/ci.yml
├── docs/
│   ├── arquitectura.png
│   ├── decisiones/adr-001..003
│   └── resultados/ (comparacion_retrievers.json, smoke_sin_llm.json,
│                    smoke_llm.json, traza_agente_ejemplo.json,
│                    fuera_corpus.json, ejemplo_recuperacion.json)
├── data/
│   ├── documentos/ (11 .txt con marcas [[Pagina N]], 29 páginas:
│   │                ccyc_locaciones, ley_27737, guia_inquilino,
│   │                glosario_clausulas, reglamento_expensas, contrato_modelo
│   │                y contratos/contrato_001..005)
│   ├── estructurado/catalogo_inmuebles.txt (10 inmuebles)
│   └── golden_set.jsonl (20 ítems)
│   # generados y en .gitignore: datos.db, index/, checkpoints.db,
│   # fastembed_cache/, trazas.jsonl
├── scripts/ (indexar.py, importar_datos.py, inicializar.py, analizar_trazas.py,
│             comparar_retrievers.py)
├── src/asesor_alquileres/
│   ├── rutas.py
│   ├── domain/ (models.py, errors.py, reglas.py)
│   ├── application/ (pii.py, seguridad.py, costos.py, tracer_nulo.py,
│   │                 ports/, use_cases/, use_cases/agent/)
│   ├── adapters/inbound/ (api/{main,routes,schemas}.py, esquemas.py, mcp_server.py)
│   ├── adapters/outbound/ (openai_llm.py, local_embeddings.py,
│   │                        faiss_bm25_retriever.py, sqlite_repository.py,
│   │                        importador_txt.py, tracer.py)
│   └── config.py
└── tests/ (conftest.py, fakes.py, utilidades.py, unit/, integration/, eval/)
```

## 3. Dominio (`domain/`)

- `models.py`: `Inmueble`, `Contrato`, `Visita`, `CostoMensual`, `SolicitudAprobacion` (dataclasses `frozen=True`) y enums `EstadoVisita`, `EstadoSolicitud`, `AccionAprobacion`.
- `reglas.py`: validaciones compartidas de estado de solicitudes y visitas.
- `errors.py`: `DomainError`; `EntradaInvalida` (con `FechaInvalida`, `ContenidoNoPermitido`); `InmuebleNoEncontrado`, `ContratoNoEncontrado`, `VisitaNoEncontrada`, `SolicitudNoEncontrada`, `SolicitudYaResuelta`, `ClausulaNoAplicable`, `VisitaYaAprobada`, `AprobacionRequerida`.
- La API mapea errores de dominio a HTTP: 404 (no encontrado), 409 (ya resuelto/aprobada), 400 (`EntradaInvalida`/`ValueError`), 422 (`ClausulaNoAplicable`), 403 (`AprobacionRequerida`).

## 4. Puertos y casos de uso

### Puertos
- `LLMPort`: `generar(mensajes, temperatura) -> str` con mensajes en formato OpenAI (`{"role": "system"|"user", "content": ...}`); `embedding(texto) -> list[float]`.
- `RetrieverPort`: `buscar(consulta, k) -> list[ResultadoBusqueda]` (`contenido`, `documento`, `pagina`, `score`).
- `RepositoryPort`: `obtener_inmueble`, `obtener_contrato`, `guardar_visita`, `obtener_visitas_pendientes`, `aprobar_visita`, `rechazar_visita`.
- `ApprovalPort`: `solicitar_aprobacion(accion, contexto) -> id`, `obtener_solicitud`, `resolver_solicitud`, `listar_solicitudes_pendientes`.
- `TracerPort`: `registrar_paso(nombre, latencia_ms, tokens_entrada, tokens_salida, costo_usd, metadata)`; `trazar(nombre, pasos, metadata)`.

### Casos de uso

| Caso de uso | Entrada | Salida | Puertos |
|---|---|---|---|
| `ResponderConsulta.ejecutar(pregunta, k=5)` | pregunta | `respuesta`, `citas`, `documentos` (o mensaje de no encontrado si el retriever devuelve vacío) | LLM, Retriever, Tracer |
| `CalcularCostoAlquiler.ejecutar(inmueble_id)` | id de inmueble | `CostoMensual` con detalle | Repository, Tracer |
| `VerificarClausula.ejecutar(contrato_id, texto_clausula)` | contrato + cláusula | `aplica` (`bool\|None`), `explicacion`, `citas` | Repository, Retriever, LLM, Tracer |
| `AgendarVisita.ejecutar(inmueble_id, solicitante_id, fecha_propuesta)` | datos de visita | visita `pendiente_aprobacion` + `id_solicitud_aprobacion` | Repository, Approval, Tracer |
| `ResolverAprobacion.ejecutar(solicitud_id, aprobada, aprobado_por)` | id + decisión + responsable | solicitud resuelta y visita `aprobada`/`rechazada` | Repository, Approval, Tracer |

Reglas de negocio: `inmueble_id` y `solicitante_id` no vacíos; fecha estrictamente futura; inmueble existente y `disponible=True`; `aprobado_por` obligatorio; una solicitud ya resuelta no se vuelve a resolver; la cláusula puede devolver `aplica=None` si la respuesta del LLM no empieza con `APLICA`/`NO_APLICA`.

## 5. Agente LangGraph (`application/use_cases/agent/`)

- `state.py`: `AgentState` con `mensajes` (reducer `operator.add`), `consulta_original`, `intencion`, `parametros`, `contexto_rag`, `herramienta_a_ejecutar`, `requiere_aprobacion`, `id_aprobacion_pendiente`, `respuesta_final`, `citas`.
- `nodes.py`: `router` (LLM clasifica intención y extrae parámetros; fallback por palabras clave), `retriever` (top-5 híbrido), `tools_ejecutor` (costo, cláusula o visita), `human_in_loop` (informa/crea solicitud pendiente), `responder` (reutiliza respuesta de herramienta, saludo, mensaje de no encontrado o síntesis RAG con citas).
- `routes.py`: `router` → `retriever` (`consulta_documento`), `tools_ejecutor` (`calcular_costo`, `verificar_clausula`, `agendar_visita`) o `responder` (resto); `tools_ejecutor` → `human_in_loop` si `requiere_aprobacion`, si no `responder`; `human_in_loop` → `responder`; `retriever` → `responder`; `responder` → `END`.
- `grafo.py`: arma y compila el grafo; envuelve cada nodo para registrar `agente.<nodo>` en el tracer. Sin checkpointer usa `MemorySaver`.
- `servicio.py`: `AgenteConversacional.ejecutar(mensaje, sesion_id, parametros)` bloquea injection antes del grafo, invoca con `thread_id=sesion_id`, registra `conversacion` (lista de pasos) y `agente.ejecutar`.
- Persistencia: en producción `config.crear_agente()` usa `SqliteSaver` sobre `data/checkpoints.db` (con `setup()`).

## 6. Herramientas

| Herramienta | Tipo | Entrada validada | Salida | Errores | Canal |
|---|---|---|---|---|---|
| `calcular_costo` | lectura | `inmueble_id` (Pydantic min_length=1; debe existir) | `CostoMensual` | 400 por entrada inválida; 404 `InmuebleNoEncontrado` | API `/costo`, agente |
| `verificar_clausula` | lectura | `contrato_id`, `texto_clausula` (min_length=1) | `aplica`, `explicacion`, `citas` | 404 contrato; 422 `ClausulaNoAplicable`; injection bloqueada | API `/clausula`, agente |
| `agendar_visita` | escritura con aprobación | `inmueble_id`, `solicitante_id`, `fecha_propuesta` (ISO futura; inmueble disponible) | visita pendiente + id de solicitud | 400 fecha pasada/entrada inválida/inmueble no disponible; 404 inmueble; 409 resolver dos veces | API `/visita`, agente, **MCP** (`agendar_visita`) |
| `consultar_corpus` (RAG) | lectura | `pregunta` (min_length=1) | respuesta + citas + documentos | injection bloqueada; sin evidencia → mensaje de no encontrado | `/consulta`, `/agente` |

Detalles de validación: la API valida con modelos Pydantic (`schemas.py`); el servidor MCP valida con `VisitaRequest` (`adapters/inbound/esquemas.py`, Pydantic) y revisa injection en `inmueble_id`/`solicitante_id`; los casos de uso aplican las reglas de dominio. La aprobación humana se resuelve por `POST /aprobar/{id_solicitud}` o `POST /rechazar/{id_solicitud}` con `aprobado_por`.

## 7. RAG

- **Corpus:** 11 documentos `.txt` en `data/documentos/` (CCyC vigente 2026 arts. 1187–1226, Ley 27.737, guía del inquilino, glosario de cláusulas, reglamento de expensas, contrato modelo y 5 contratos), 29 páginas, 60 chunks. Las páginas se delimitan con `[[Pagina N]]`. La indexación es recursiva e incluye `contratos/`; el nombre de documento es la ruta relativa POSIX (`contratos/contrato_001.txt`).
- **Chunking:** 150 palabras por chunk, solapamiento 30, siempre dentro de una página para no perder la cita. Se justifica porque las páginas son cortas (~235 palabras por archivo en promedio) y las cláusulas son específicas.
- **Indexación:** `scripts/indexar.py`; `FaissBm25Retriever.indexar` genera embeddings de cada chunk, los normaliza L2 y los guarda en `faiss.IndexFlatIP` (similitud coseno); BM25Okapi sobre tokens `\w+` en minúsculas; persiste `faiss.index`, `chunks.pkl`, `bm25.pkl` y `meta.json`.
- **Consulta:** top `k=5`; candidatos `k*3` por método; fusión RRF con `rrf_k=60`; **umbral denso** `umbral_denso=0.40` sobre la mejor similitud coseno: si no se alcanza, no hay evidencia y se devuelve vacío (calibrado 2026: golden ≥ 0.6118 y preguntas fuera ≤ 0.2738).
- **Métodos separados** para comparación: `buscar_denso`, `buscar_bm25`, `buscar` (híbrido). `scripts/comparar_retrievers.py` los evalúa sobre las 17 preguntas con citas esperadas (15 `rag` + 2 `clausula`).
- **Citas:** cada resultado lleva `documento` y `pagina`; los prompts piden `[Documento, p. X]`. La respuesta de la API devuelve todas las citas recuperadas (top-5).

## 8. Infraestructura

- **FastAPI** (`adapters/inbound/api/`): `GET /salud`; `POST /consulta`, `/costo`, `/clausula`, `/visita`, `/agente`; `GET /solicitudes/pendientes`, `/visitas/pendientes`; `POST /aprobar/{id_solicitud}`, `/rechazar/{id_solicitud}`. Documentación OpenAPI en `/docs`. `lifespan` ejecuta `config.inicializar()`: importa los `.txt` a SQLite si la DB está vacía, carga índice, precarga embedder y compila el agente.
- **MCP** (`adapters/inbound/mcp_server.py`): usa `mcp` 2.x; `on_list_tools` expone `agendar_visita` con JSON Schema; `on_call_tool` valida, revisa injection, llama al caso de uso y devuelve `CallToolResult` (`is_error` en fallos). Transporte stdio.
- **Docker:** `Dockerfile` (python:3.12-slim + `libgomp1`, instala paquete y copia scripts, `data/documentos`, `data/estructurado` y golden set; corre como usuario no root UID/GID 1000; el índice y la DB se generan en el volumen `./data`). `docker-compose.yml` define `init` (corre `scripts/inicializar.py`, reconstruye el índice si la huella del corpus/modelo no coincide, y debe terminar bien), `api` (puerto 8000, healthcheck `/salud`, depende de `init`) y `mcp` (perfil opcional `mcp`, stdio, depende de `init`). No hay servicio de vector store ni DB separado: FAISS y SQLite son archivos embebidos persistidos en `./data`.
- **Variables:** ver `.env.example`. `OPENAI_API_KEY`; `OPENAI_BASE_URL`, `LLM_MODEL`, `LLM_FALLBACK_MODELS`, `EMBEDDING_MODEL`; `DB_PATH`, `INDEX_DIR`, `CHECKPOINTS_PATH`, `TRAZAS_PATH`, `DATOS_DIR`, `PROYECTO_DIR`, `FASTEMBED_CACHE_DIR`, `TRAZAS_HABILITADAS`; `LANGCHAIN_TRACING_V2`/`LANGSMITH_TRACING` se fuerzan a `false` porque la trazabilidad es local.

## 9. Datos estructurados

`SqliteRepository` crea las tablas `inmuebles`, `contratos`, `visitas`, `solicitudes_aprobacion` (más metadatos de migración). La fuente versionada son `data/estructurado/catalogo_inmuebles.txt` (10 inmuebles) y las cabeceras clave: valor de `data/documentos/contratos/*.txt` (5 contratos). `adapters/outbound/importador_txt.py` sincroniza ambos con upsert y elimina los IDs que ya no están en las fuentes, sin tocar `visitas` ni `solicitudes_aprobacion`. `scripts/importar_datos.py` fuerza la re-sincronización; `scripts/inicializar.py` solo importa si la DB está vacía. SQLite es un derivado reconstruible, no la fuente de verdad.

## 10. Calidad, evaluación, trazas y seguridad

- **Tests:** 131 tests (`tests/unit` + `tests/integration`); SQLite, corpus, retriever y tracer son reales (SQLite temporal importada desde los `.txt`, `FakeLLM` como único doble para embeddings/respuestas deterministas) y no hay red. `conftest.py` desactiva LangSmith. `ruff` y `mypy` configurados en `pyproject.toml`.
- **Golden set:** 20 ítems en `data/golden_set.jsonl` (15 `rag`, 3 `costo`, 2 `clausula`). `tests/eval/run_golden.py` tiene `--modo recuperacion` (mide Hit@5, MRR y citas con índice real; respuesta RAG/cláusula queda `null` sin LLM) y `--modo completo` (agrega síntesis y evaluación de respuesta). Los costos se evalúan siempre de forma determinista. Corrida real del 2026-12-23 en modo `completo` (OpenRouter gratuito): Hit@5=1.0000, MRR=0.9706, F1 citas=0.5114; 20/20 respuestas evaluadas, F1 respuesta=0.4679 y tasa correcta=0.35 (`rag` 0.3722/0.2667, `clausula` 0.3872/0.0 con polaridad correcta en ambas, `costo` 1.0000/1.0000). El F1 de tokens con umbral 0.5 penaliza respuestas correctas pero concisas; algunas respuestas copiaron el literal `[Documento, p. X]`.
- **Trazas:** `Tracer` escribe JSONL en `data/trazas.jsonl`; pasos de embedding, retriever, casos de uso, seguridad, grafo (`agente.<nodo>`) y LLM (tokens/latencia/costo); `scripts/analizar_trazas.py` agrega por paso y día. Snapshot real del 2026-12-23: 1011 eventos, 4 trazas `conversacion`, 28 llamadas `llm.generar`, 34.005/12.387 tokens, costo 0 USD (modelo gratuito); muestra real en `docs/resultados/traza_agente_ejemplo.json`.
- **Costos:** `max_tokens=2000`, `top-k=5`, modelos gratuitos por defecto, fallbacks, embeddings locales y herramientas deterministas. El costo se estima en `application/costos.py` con `PRECIOS_LLM_POR_1000` y `PRECIOS_EMBEDDING_POR_1000` (modelos pagos conocidos; gratuitos = 0).
- **Prompt injection:** `detectar_inyeccion` normaliza acentos/minúsculas y aplica patrones (ignorar instrucciones, system prompt, cambio de rol, etiquetas `<system>`, fences, jailbreak); se evalúa antes de retrieval/LLM en `/consulta`, `/clausula`, `/agente` y en MCP; los prompts además instruyen ignorar instrucciones embebidas en el contexto.
- **PII:** `enmascarar` reemplaza emails, DNI, teléfonos y nombres etiquetados; `Tracer` la aplica recursivamente antes de persistir. Los datos operativos crudos permanecen en SQLite (necesarios para las herramientas).

## 11. CI y decisiones

- **CI** (`.github/workflows/ci.yml`): en push/PR a `main`, job `calidad` (Python 3.12: `ruff check`, `mypy src`, `pytest tests/unit tests/integration -q`) y job `docker` (build de imagen y smoke con `docker compose up -d --build` usando clave dummy `sk-or-...` para índice con embeddings locales; exporta `APP_UID`/`APP_GID` del runner para el bind mount `./data`; valida `/salud` con `rag_cargado`/`agente_listo`, `/costo` con total 340000.0 y `/consulta` fuera de corpus sin LLM; logs y teardown). El repositorio está publicado en `https://github.com/valentinopagani/TFI-IA-ENGINEERING`; ambos jobs pasaron en GitHub en el run 51387229235 (`https://github.com/valentinopagani/TFI-IA-ENGINEERING/actions/runs/51387229235`, commit `30b32aa`), tras corregir el fallo de permisos del bind mount `./data` del primer run.
- **ADRs:** `adr-001-hexagonal-openai.md` (hexagonal, alternativa: acoplar casos de uso a LangChain/OpenAI); `adr-002-openrouter-embeddings-locales.md` (OpenRouter gratuito + fastembed local, alternativa: solo OpenAI); `adr-003-trazabilidad-local-costos.md` (JSONL local con PII enmascarada, alternativa: LangSmith/Langfuse).

## 12. Estado de la corrida y limitaciones conocidas

- Verificado localmente: 131 tests, `ruff` y `mypy`; índice y DB reales; smoke sin LLM (`docs/resultados/smoke_sin_llm.json`); golden en modo recuperación (Hit@5=1.0000, MRR=0.9706, F1 citas=0.5114; costos 3/3) y comparación de retrievers (`docs/resultados/`).
- **Corrida real con LLM (2026-12-23):** el cupo gratuito de OpenRouter se renovó y se generó la evidencia real: golden en modo `completo` (`tests/eval/golden_results.jsonl`, 20/20 evaluados, F1 respuesta=0.4679, tasa correcta=0.35), smoke HTTP con `/consulta` RAG con cita, `/clausula` (`aplica=false`) y dos turnos de `/agente` (`docs/resultados/smoke_llm.json`), y traza real con 28 llamadas `llm.generar`, 34.005 tokens de entrada y 12.387 de salida (`docs/resultados/traza_agente_ejemplo.json`, `data/trazas.jsonl`). La corrida destapó y permitió corregir tres bugs que `FakeLLM` no detectaba: claves de mensajes `rol/contenido` → `role/content`, LangSmith forzado a `false` en `config.py` y la intención del router registrada con el valor del turno anterior en `grafo.py`. Limitación de calidad: el modelo gratuito es conciso (F1 bajo contra respuestas esperadas largas) y a veces copia `[Documento, p. X]` literal.
- **Docker:** verificado real en Docker Desktop + WSL2 (`docs/resultados/docker_smoke.json`): build OK, `init` reconstruyó el índice con huella, API healthy con `rag_cargado=true`, `/costo`=340000.0, `/consulta` fuera de corpus sin LLM, MCP `initialize` OK; archivos generados en `data/` con UID/GID 1000. En CI ambos jobs pasaron en el run 51387229235 tras corregir los permisos del bind mount `./data` con `APP_UID`/`APP_GID` del runner.
- **Git remoto:** publicado en `https://github.com/valentinopagani/TFI-IA-ENGINEERING`; rama `main` con upstream `origin/main`.
