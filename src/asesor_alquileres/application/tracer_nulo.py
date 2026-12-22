"""Implementación nula del puerto de trazabilidad (patrón Null Object)."""

from typing import Any

from asesor_alquileres.application.ports.tracer_port import TracerPort


class NullTracer(TracerPort):
    """Tracer que no hace nada; evita condicionales `if tracer` en los consumidores."""

    def registrar_paso(
        self,
        nombre: str,
        latencia_ms: float,
        tokens_entrada: int = 0,
        tokens_salida: int = 0,
        costo_usd: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        pass

    def trazar(
        self,
        nombre: str,
        pasos: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        pass
