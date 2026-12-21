"""Modelos de dominio (dataclasses inmutables, sin dependencias externas)."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class Inmueble:
    id: str
    direccion: str
    ciudad: str
    precio_alquiler_mensual: float
    expensas_mensuales: float
    impuesto_inmobiliario_anual: float
    comision_inmobiliaria_una_vez: float  # se amortiza en 12 meses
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
    path_documento: str   # ruta al PDF/DOCX del contrato firmado
    pagina_firma: int


@dataclass(frozen=True)
class Visita:
    id: str
    inmueble_id: str
    solicitante_id: str
    fecha_propuesta: datetime
    estado: str  # pendiente_aprobacion, aprobada, rechazada, realizada
    aprobada_por: str | None = None


@dataclass(frozen=True)
class CostoMensual:
    alquiler: float
    expensas: float
    impuestos: float
    comision_amortizada: float
    total: float
    detalle: str


@dataclass(frozen=True)
class SolicitudAprobacion:
    """Solicitud de confirmación humana para una acción de escritura."""

    id: str
    accion: str
    contexto: dict[str, Any]
    estado: str  # pendiente, aprobada, rechazada
    creado_en: datetime
    resuelta_por: str | None = None
    resuelta_en: datetime | None = None

    @property
    def pendiente(self) -> bool:
        return self.estado == "pendiente"
