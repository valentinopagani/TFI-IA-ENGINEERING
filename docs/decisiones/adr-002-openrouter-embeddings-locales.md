# ADR-002: OpenRouter con modelos gratuitos y embeddings locales (fastembed)

- **Estado:** aceptado
- **Fecha:** 2026-12-21

## Contexto
El adaptador de LLM necesita un proveedor de chat y embeddings para el RAG. La cuenta disponible no tiene créditos y usa una clave de OpenRouter (`sk-or-...`), cuyo nivel gratuito permite modelos `:free` con cupo diario. OpenRouter expone una API compatible con OpenAI para chat, pero **no ofrece endpoint de embeddings**. Además, los modelos gratuitos pueden devolver `429`, `402`, `5xx` o contenido vacío en momentos de saturación.

## Decisión
- `OpenAILLM` detecta `sk-or-` (o `OPENAI_BASE_URL`) y usa `https://openrouter.ai/api/v1` con el SDK `openai`.
- Modelo por defecto en OpenRouter: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`. Fallbacks configurables con `LLM_FALLBACK_MODELS`; por defecto: `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3.5-lightning:free` y `liquid/lfm-3-1.7b:free`.
- Ante errores `402/404/429/5xx` o respuesta vacía se reintenta con el siguiente modelo de la lista. Cada llamada registra modelo, si fue fallback, latencia, tokens y costo estimado.
- Embeddings: si el proveedor es OpenRouter se usa `LocalEmbeddings` (fastembed/ONNX) con `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones, multilingüe para consultas en español). Caché en `data/fastembed_cache/` (ignorada por git), carga con `local_files_only=True` y `precalentar()` al iniciar la app.
- `max_tokens=2000` por llamada como tope de costo/latencia.

## Alternativa descartada
**Usar solo OpenAI (`gpt-4o-mini` + `text-embedding-3-small`) como adaptador único.** Se descartó en la práctica porque la cuenta disponible es de OpenRouter sin créditos: los modelos pagos devuelven `402 Insufficient credits` y no hay endpoint de embeddings. Además, un corpus pequeño de 16 chunks no justifica depender de la red para vectorizar consultas.

También se descartó **vectorizar con un modelo de embeddings descargado de la API de OpenAI/OpenRouter** por el mismo motivo (sin créditos) y **usar solo BM25** porque se pierden coincidencias semánticas (por ejemplo, preguntas parafraseadas sobre "descontar" vs "deducir").

## Consecuencias
- Positivas: el sistema funciona sin créditos mientras haya cupo gratuito; los embeddings son locales, deterministas, sin costo por token y sin red en consulta; los fallbacks aumentan la disponibilidad ante saturación de un modelo.
- Negativas: el nivel gratuito de OpenRouter tiene un límite diario (`free-models-per-day`, 50 requests/día en cuentas sin créditos): al agotarse, el chat no está disponible hasta el reinicio diario UTC o hasta agregar créditos. El costo de modelos `:free` es 0 USD; los precios de la tabla de costos solo aplican a modelos pagos conocidos.
- La primera carga del modelo ONNX en un proceso nuevo tarda decenas de segundos (medido: hasta ~167 s en frío en este entorno). Se mitiga precargando al inicio y cacheando localmente, pero el arranque inicial sigue siendo lento.
- Si se usa OpenAI directo (`OPENAI_BASE_URL` + clave `sk-...`), los embeddings pasan a la API de OpenAI sin cambiar casos de uso.
