# ADR-001: Arquitectura hexagonal con puertos y adaptadores

- **Estado:** aceptado
- **Fecha:** 2026-12-21

## Contexto
La consigna exige que el dominio no dependa de ninguna tecnología externa y que las herramientas, el RAG, la persistencia y la trazabilidad puedan probarse sin red. Además, el sistema debe correr con un proveedor de LLM compatible con OpenAI (OpenAI directo u OpenRouter) y con un servidor MCP como adaptador de entrada.

## Decisión
Se adopta arquitectura hexagonal (puertos y adaptadores) con `config.py` como composition root:

- `domain/` (`models.py`, `errors.py`): dataclasses inmutables y errores de negocio; **cero imports externos** (solo stdlib).
- `application/ports/`: interfaces ABC (`LLMPort`, `RetrieverPort`, `RepositoryPort`, `ApprovalPort`, `TracerPort`).
- `application/use_cases/` y `application/seguridad.py` / `pii.py`: lógica pura que depende solo de stdlib, dominio y puertos. La única excepción deliberada es el paquete `application/use_cases/agent/`, que importa `langgraph` y `langchain_core` porque el grafo con estado es el requisito explícito; queda aislado detrás de `AgenteConversacional`.
- `adapters/outbound/`: `OpenAILLM` (API compatible con OpenAI; OpenAI u OpenRouter), `LocalEmbeddings` (fastembed ONNX), `FaissBm25Retriever`, `SqliteRepository` (implementa `RepositoryPort` y `ApprovalPort`), `importador_txt` (sincroniza SQLite desde los `.txt` versionados) y `Tracer` (JSONL).
- `adapters/inbound/`: API FastAPI y servidor MCP (`agendar_visita`), ambos delegan en los mismos casos de uso.
- `config.py` construye e inyecta los adaptadores concretos y compila el grafo.

El acceso al LLM se hace con el SDK `openai` apuntando a una `base_url` configurable: si la clave empieza con `sk-or-` se detecta OpenRouter automáticamente; con `OPENAI_BASE_URL` puede forzarse OpenAI u otro proveedor compatible.

## Alternativa descartada
**Acoplar los casos de uso directamente a LangChain (chains/agents de alto nivel) y a OpenAI.** Se descartó porque:
- dificulta probar dominio y casos de uso sin red (habría que mockear cadenas completas);
- mezcla prompts, acceso a datos y reglas de negocio;
- el requisito pide explícitamente estado, rutas condicionales y persistencia del agente: LangGraph con un grafo propio y checkpointer SQLite lo cubre de forma más explícita y testeable;
- obligaría a usar embeddings de OpenAI, mientras que el proveedor gratuito elegido (OpenRouter) no ofrece endpoint de embeddings.

## Consecuencias
- Positivas: tests unitarios rápidos y sin red, adaptadores reemplazables (por ejemplo, cambiar FAISS por otro índice o SQLite por Postgres sin tocar casos de uso), y composición explícita en un solo archivo.
- Negativas: más archivos y algo de código de mapeo entre adaptadores y dominio; el paquete del agente sí queda acoplado a la API de LangGraph/LangChain Core, aceptado por requisito y aislado del resto.
- No se versionan claves: `.env` está en `.gitignore` y `.env.example` documenta las variables sin valores.
