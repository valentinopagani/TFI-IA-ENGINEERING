"""Reglas de dominio reutilizables para validar estados de visitas y solicitudes."""

from asesor_alquileres.domain.errors import (
    SolicitudNoEncontrada,
    SolicitudYaResuelta,
    VisitaNoEncontrada,
    VisitaYaAprobada,
)
from asesor_alquileres.domain.models import EstadoSolicitud, EstadoVisita


def validar_solicitud_pendiente(solicitud_id: str, estado: EstadoSolicitud | str | None) -> None:
    """Lanza el error de dominio adecuado si la solicitud no existe o ya fue resuelta."""
    if estado is None:
        raise SolicitudNoEncontrada(f"No se encontró la solicitud {solicitud_id}")
    if estado != EstadoSolicitud.PENDIENTE:
        raise SolicitudYaResuelta(
            f"La solicitud {solicitud_id} ya fue resuelta ({estado})."
        )


def validar_visita_pendiente(visita_id: str, estado: EstadoVisita | str | None) -> None:
    """Lanza el error de dominio adecuado si la visita no existe o no está pendiente."""
    if estado is None:
        raise VisitaNoEncontrada(f"No se encontró la visita {visita_id}")
    if estado != EstadoVisita.PENDIENTE_APROBACION:
        raise VisitaYaAprobada(
            f"La visita {visita_id} no está pendiente de aprobación (estado: {estado})."
        )
