# ADR-003: Trazabilidad local en JSONL con PII enmascarada y costos explícitos

- **Estado:** aceptado
- **Fecha:** 2026-12-21

## Contexto
La consigna pide trazas con análisis (pasos del agente, latencia, costo), control de costos, defensa ante prompt injection y enmascarado de datos personales. El proyecto debe poder correr con Docker y sin servicios en la nube adicionales. LangSmith/Langfuse agregan dependencia externa y una clave más; además, en este entorno LangSmith devolvía `403` al no tener traza habilitada.

## Decisión
- Implementar el puerto `TracerPort` con un adaptador propio `Tracer` que escribe eventos JSONL en `data/trazas.jsonl` (archivo ignorado por git), protegido con un lock de hilo. Cada evento `paso` guarda `timestamp`, `nombre`, `latencia_ms`, `tokens_entrada`, `tokens_salida`, `costo_usd` y `metadata`; las trazas de conversación agregan una línea `tipo: "traza"` con `nombre: "conversacion"` y la lista ordenada de `pasos` del turno.
- Enmascarar PII en el **Tracer** antes de serializar (`application/pii.py`): emails → `[EMAIL_ENMASCARADO]`, DNI → `DNI: ********`, teléfonos → `[TELEFONO_ENMASCARADO]` y nombres etiquetados (`nombre:`, `inquilino:`, etc.) → `[NOMBRE_ENMASCARADO]`. Se aplica recursivamente sobre metadata y pasos.
- Registrar la decisión de seguridad: cada bloqueo por prompt injection emite el paso `seguridad.inyeccion_bloqueada` (consulta ya enmascarada en disco) en `/consulta`, `/clausula` y `/agente`.
- `scripts/analizar_trazas.py` agrega eventos por paso (n, promedio, p95, máximo, tokens, costo) y por día; admite `--json`.
- Costos: límite de `max_tokens=2000`, temperatura 0/0.2, `top-k=5` fijo para acotar el contexto, herramientas deterministas (el costo no pasa por el LLM), embeddings locales sin costo y modelo gratuito por defecto. El adaptador `OpenAILLM` registra tokens y costo estimado por llamada; los modelos `:free` cuestan 0 USD y se contabilizan solo tokens/latencia.
- No se usa LangSmith: `docker-compose.yml` y `tests/conftest.py` fuerzan `LANGCHAIN_TRACING_V2=false` y `LANGSMITH_TRACING=false` para evitar ruido y dependencia.

## Alternativa descartada
**LangSmith (o Langfuse) como backend de trazas**, que incluso aparecía como sugerencia en la consigna. Se descartó porque:
- requiere otra clave y salida a Internet, y en las pruebas con la configuración disponible devolvía errores `403` al intentar trazar;
- el análisis pedido (pasos, latencia, costo, detección de cuellos de botella) se obtiene con un JSONL local y un script propio;
- enviar consultas de usuarios a un servicio externo amplía la superficie de exposición de PII. Con JSONL local el enmascarado ocurre antes de escribir en disco y es auditable.

## Consecuencias
- Positivas: cero costo/cuota por observabilidad, funciona offline y en Docker sin credenciales extra, el formato es fácil de inspeccionar y de agregar.
- Negativas: no hay UI de trazas ni correlación distribuida; el archivo crece sin rotación (para un TFI es suficiente, en producción habría que rotarlo o enviarlo a un colector); el costo de modelos gratuitos es 0 y el de modelos desconocidos también se estima en 0, por lo que la estimación de costo solo es exacta para los modelos listados en `PRECIOS_LLM_POR_1000` y `PRECIOS_EMBEDDING_POR_1000` (`application/costos.py`).
