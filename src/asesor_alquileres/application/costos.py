"""Cálculo de costos estimados de LLM y embeddings (USD)."""

# Precio en USD por cada 1000 tokens (entrada, salida) de modelos de chat
PRECIOS_LLM_POR_1000: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1-mini": (0.0004, 0.0016),
}

# Precio en USD por cada 1000 tokens de embeddings
PRECIOS_EMBEDDING_POR_1000: dict[str, float] = {
    "text-embedding-3-small": 0.00002,
}


def calcular_costo_llm(modelo: str, tokens_entrada: int, tokens_salida: int) -> float:
    """Costo aproximado de una llamada de chat en USD (0 si el modelo no está tarifado)."""
    base = modelo.split("/")[-1]
    precio_entrada, precio_salida = PRECIOS_LLM_POR_1000.get(base, (0.0, 0.0))
    return (tokens_entrada / 1000) * precio_entrada + (tokens_salida / 1000) * precio_salida


def calcular_costo_embedding(modelo: str, tokens: int) -> float:
    """Costo aproximado de una llamada de embeddings en USD."""
    base = modelo.split("/")[-1]
    precio = PRECIOS_EMBEDDING_POR_1000.get(base, 0.0)
    return (tokens / 1000) * precio
