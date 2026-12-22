"""Resultados tipados e inmutables de los casos de uso."""

from dataclasses import dataclass, field
from typing import Any

from asesor_alquileres.domain.models import (
    EstadoVisita,
    SolicitudAprobacion,
    Visita,
)


@dataclass(frozen=True)
class ResultadoConsulta:
    respuesta: str
    citas: list[dict[str, Any]] = field(default_factory=list)
    documentos: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ResultadoClausula:
    aplica: bool | None
    explicacion: str
    citas: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ResultadoVisita:
    visita: Visita
    id_solicitud_aprobacion: str
    estado: EstadoVisita


@dataclass(frozen=True)
class ResultadoResolucion:
    solicitud: SolicitudAprobacion
    visita: Visita | None
