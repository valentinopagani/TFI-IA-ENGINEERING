"""Caso de uso: agendar una visita a un inmueble (acción de escritura, requiere aprobación)."""

import time
from datetime import datetime
from uuid import uuid4

from asesor_alquileres.application.ports.approval_port import ApprovalPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.domain.errors import FechaInvalida, InmuebleNoEncontrado
from asesor_alquileres.domain.models import Visita


class AgendarVisita:
    def __init__(
        self,
        repository: RepositoryPort,
        approval: ApprovalPort,
        tracer: TracerPort | None = None,
    ):
        self.repository = repository
        self.approval = approval
        self.tracer = tracer

    def ejecutar(
        self,
        inmueble_id: str,
        solicitante_id: str,
        fecha_propuesta: datetime,
    ) -> dict:
        t0 = time.perf_counter()
        if not inmueble_id or not solicitante_id:
            raise ValueError("inmueble_id y solicitante_id son obligatorios")

        ahora = (
            datetime.now(fecha_propuesta.tzinfo)
            if fecha_propuesta.tzinfo is not None
            else datetime.now()
        )
        if fecha_propuesta <= ahora:
            raise FechaInvalida(
                "La fecha propuesta para la visita debe ser posterior a la fecha actual."
            )

        inmueble = self.repository.obtener_inmueble(inmueble_id)
        if inmueble is None:
            raise InmuebleNoEncontrado(f"No se encontró el inmueble {inmueble_id}")

        if not inmueble.disponible:
            raise ValueError(f"El inmueble {inmueble_id} no está disponible.")

        visita_id = str(uuid4())
        visita = Visita(
            id=visita_id,
            inmueble_id=inmueble_id,
            solicitante_id=solicitante_id,
            fecha_propuesta=fecha_propuesta,
            estado="pendiente_aprobacion",
        )

        visita_guardada = self.repository.guardar_visita(visita)

        solicitud_id = self.approval.solicitar_aprobacion(
            accion="agendar_visita",
            contexto={
                "visita_id": visita_id,
                "inmueble_id": inmueble_id,
                "solicitante_id": solicitante_id,
                "fecha_propuesta": fecha_propuesta.isoformat(),
            },
        )

        if self.tracer:
            self.tracer.registrar_paso(
                "use_case.agendar_visita",
                (time.perf_counter() - t0) * 1000,
                metadata={
                    "inmueble_id": inmueble_id,
                    "solicitante_id": solicitante_id,
                    "visita_id": visita_id,
                    "solicitud_id": solicitud_id,
                },
            )

        return {
            "visita": visita_guardada,
            "id_solicitud_aprobacion": solicitud_id,
            "estado": "pendiente_aprobacion",
        }
