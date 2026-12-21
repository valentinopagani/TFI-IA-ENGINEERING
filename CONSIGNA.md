## Objetivo
El Trabajo Final Integrador cierra el curso. La propuesta es que diseñes, construyas y documentes un sistema de IA sobre un tema que elijas, integrando los contenidos vistos: modelos de lenguaje, prompts, LangChain, RAG, agentes, LangGraph, MCP, observabilidad y backend. No se valora el tamaño del proyecto, sino qué tan bien está pensado. Es preferible un sistema con pocas piezas, bien conectadas y con evidencia de que funcionan. Además, el repositorio te va a servir como portfolio para mostrar en entrevistas laborales.

## ¿Qué hay que construir?
Un asistente de IA que resuelva un problema real o verosímil. El tema es libre, pero el asistente tiene que consultar documentos propios o públicos (como mínimo, 5 documentos o 30 páginas) y trabajar sobre datos estructurados, que pueden estar en una base SQLite, un CSV o una API. El proyecto debe incluir:
- Un problema, usuarios y alcance bien definidos, es decir, qué resuelve el sistema y qué queda afuera.
- Arquitectura hexagonal (puertos y adaptadores), de modo que el dominio no dependa de ninguna tecnología externa.
- Un RAG sobre tu corpus, con búsqueda híbrida (densa y BM25), cuyas respuestas citen documento y página.
- Al menos tres herramientas que consulten o modifiquen datos. Las entradas tienen que estar validadas, y toda acción que escriba información debe pedir confirmación humana antes de ejecutarse. Por lo menos una herramienta tiene que exponerse como servidor MCP.
- Un agente con estado en LangGraph, con ruteo condicional y persistencia.
- Un backend en FastAPI que exponga el sistema, junto con su docker-compose. Alcanza con el código de la API, sin interfaz ni streaming.
- Tests, un golden set de evaluación, trazas con su análisis, control de costos, defensa ante prompt injection y enmascarado de datos personales.
- Todo alojado en GitHub, con la documentación en el README, historial de commits y CI.

Para el trabajo se recomienda el uso de la API de OpenAI, la misma del curso, pero está permitido utilizar cualquier tipo de modelo. Tampoco es necesario incorporar todo lo estudiado. Elegí lo que mejor responda a tu problema y justificá cada decisión, por ejemplo por qué usaste ese tamaño de chunk, ese adaptador o esa herramienta.

## Arquitectura a seguir
mi-proyecto/
│
├── README.md                  # Qué hace, diagrama, cómo correrlo, resultados
├── pyproject.toml             # Dependencias, lint y tests
├── Dockerfile
├── docker-compose.yml         # API + vector store + servicios de soporte
├── .env.example               # Variables SIN valores secretos
├── .gitignore                 # .env, índices, __pycache__
│
├── .github/
│   └── workflows/
│       └── ci.yml             # lint + tests + build de imagen
│
├── docs/
│   ├── arquitectura.png       # Diagrama hexagonal propio
│   └── decisiones/            # ADRs: por qué elegí X sobre Y
│
├── data/
│   ├── documentos/            # Corpus del RAG (PDF, DOCX...)
│   ├── golden_set.jsonl       # Preguntas y respuestas esperadas
│   └── datos.db               # Datos de las herramientas (SQLite)
│
├── src/
│   └── mi_proyecto/
│       │
│       ├── domain/            # NÚCLEO: cero imports externos
│       │   ├── models.py
│       │   └── errors.py
│       │
│       ├── application/
│       │   ├── ports/         # Interfaces (contratos)
│       │   │   ├── llm_port.py
│       │   │   ├── retriever_port.py
│       │   │   └── repository_port.py
│       │   │
│       │   └── use_cases/     # Responder consulta.py, solicitar_tramite.py
│       │       ├── agent/
│       │       │   └── grafo LangGraph: estado, nodos, rutas
│       │
│       ├── adapters/
│       │   │
│       │   ├── inbound/       # Quién nos llama
│       │   │   ├── api/       # (FastAPI): endpoints
│       │   │   └── mcp_server.py
│       │   │
│       │   └── outbound/      # A quién llamamos
│       │       ├── openai_llm.py
│       │       ├── faiss_bm25_retriever.py
│       │       ├── sqlite_repository.py
│       │       └── tracer.py  # (Langfuse o LangSmith)
│       │
│       └── config.py          # Composition root: conecta todo
│
├── tests/
│   ├── unit/                  # Dominio y casos de uso, sin red
│   ├── integration/           # API con el LLM mockeado
│   └── eval/                  # Corre el golden set y mide
│
└── scripts/
    └── indexar.py             # Construye y persiste el índice

## ¿Qué debe incluir la documentación?
Problema y alcance en el README: contexto, el enunciado en una frase, tres casos de uso con una pregunta de ejemplo cada uno y una lista de límites (qué no hace y por qué).
Arquitectura en README y docs/: diagrama propio de puertos y adaptadores, la estructura de carpetas real, una tabla puerto-adaptador y al menos un ADR con una decisión justificada y la alternativa descartada.
RAG en README: corpus, parámetros de chunking y de k con su justificación, un caso comparado (búsqueda densa sola frente a híbrida), un ejemplo de respuesta con cita y un ejemplo de pregunta fuera del corpus en la que el sistema responde que no sabe.
Herramientas y agente en README: tabla de herramientas (qué hace, entrada, salida, errores), diagrama del grafo con sus rutas condicionales, el punto de aprobación humana y la traza de una conversación de ejemplo.
Calidad, trazas y seguridad en README y tests/: resultados del golden set (recuperación y respuesta por separado), el CI en verde, un prompt injection bloqueado, un dato personal enmascarado y un análisis de las trazas: qué pasos hizo el agente en una o más consultas, cuánto tardó, cuánto costó y qué problema o mejora encontraste al mirarlas.

## Condiciones del repositorio
El docente va a clonar el repositorio y revisar que:
- el README incluya los comandos para ejecutarlo y un ejemplo de uso;
- haya varios commits con mensajes claros que muestren cómo evolucionó el trabajo (un único commit con todo resta puntos);
- no haya claves en el código ni en el historial, exista un .env.example y el .env esté incluido en .gitignore;
- el proyecto se levante con docker-compose up;
- haya un workflow de GitHub Actions que corra lint y tests en cada push;
- exista al menos un registro de decisión de arquitectura (ADR) en docs/decisiones/.
