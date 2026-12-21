"""Puerto de trazabilidad (trazas de ejecución, latencias, tokens y costos)."""

from abc import ABC, abstractmethod
from typing import Any


class TracerPort(ABC):
    """Contrato mínimo para registrar trazas sin depender de una tecnología."""

    @abstractmethod
    def registrar_paso(
        self,
        nombre: str,
        latencia_ms: float,
        tokens_entrada: int = 0,
        tokens_salida: int = 0,
        costo_usd: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Registra un paso individual (llamada a LLM, búsqueda, tool, etc.)."""

    @abstractmethod
    def trazar(
        self,
        nombre: str,
        pasos: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Registra una traza completa agrupando varios pasos."""
