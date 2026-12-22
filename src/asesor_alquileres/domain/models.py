"""Modelos de dominio (dataclasses inmutables, sin dependencias externas)."""

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any


class EstadoVisita(str, Enum):
    """Estados posibles de una visita."""

    PENDIENTE_APROBACION = "pendiente_aprobacion"
    APROBADA = "aprobada"
    RECHAZADA = "rechazada"
    REALIZADA = "realizada"


class EstadoSolicitud(str, Enum):
    """Estados posibles de una solicitud de aprobación humana."""

    PENDIENTE = "pendiente"
    APROBADA = "aprobada"
    RECHAZADA = "rechazada"


class AccionAprobacion(str, Enum):
    """Acciones de escritura que requieren aprobación humana."""

    AGENDAR_VISITA = "agendar_visita"


@dataclass(frozen=True)
class Inmueble:
    id: str
    direccion: str
    ciudad: str
    precio_alquiler_mensual: float
    expensas_habituales_mensuales: float
    impuesto_inmobiliario_anual: float
    comision_inmobiliaria_una_vez: float
    disponible: bool


@dataclass(frozen=True)
class Contrato:
    id: str
    inquilino_id: str
    inmueble_id: str
    fecha_inicio: date
    fecha_fin: date
    deposito_en_garantia: float
    alquiler_mensual: float
    expensas_a_cargo_del_inquilino: bool
    comision_a_cargo_del_inquilino: bool
    path_documento: str   # ruta relativa al documento del contrato
    pagina_firma: int


@dataclass(frozen=True)
class Visita:
    id: str
    inmueble_id: str
    solicitante_id: str
    fecha_propuesta: datetime
    estado: EstadoVisita
    aprobada_por: str | None = None


@dataclass(frozen=True)
class CostoMensual:
    alquiler: float
    expensas: float
    comision_amortizada: float
    total: float
    detalle: str


@dataclass(frozen=True)
class SolicitudAprobacion:
    """Solicitud de confirmación humana para una acción de escritura."""

    id: str
    accion: AccionAprobacion
    contexto: dict[str, Any]
    estado: EstadoSolicitud
    creado_en: datetime
    resuelta_por: str | None = None
    resuelta_en: datetime | None = None

    @property
    def pendiente(self) -> bool:
        return self.estado == EstadoSolicitud.PENDIENTE
