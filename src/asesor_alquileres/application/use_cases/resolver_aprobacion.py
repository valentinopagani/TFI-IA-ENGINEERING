"""Caso de uso: aprobar o rechazar una solicitud de confirmación humana."""

import time

from asesor_alquileres.application.ports.approval_port import ApprovalPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.application.use_cases.resultados import ResultadoResolucion
from asesor_alquileres.domain.errors import VisitaNoEncontrada
from asesor_alquileres.domain.models import AccionAprobacion, Visita
from asesor_alquileres.domain.reglas import validar_solicitud_pendiente


class ResolverAprobacion:
    """Resuelve una solicitud pendiente y aplica el efecto de dominio asociado.

    Para `agendar_visita`: si se aprueba, la visita pasa a `aprobada`; si se rechaza,
    pasa a `rechazada`. En ambos casos la solicitud deja de estar pendiente.
    """

    def __init__(
        self,
        repository: RepositoryPort,
        approval: ApprovalPort,
        tracer: TracerPort | None = None,
    ):
        self.repository = repository
        self.approval = approval
        self.tracer = tracer or NullTracer()

    def ejecutar(
        self, solicitud_id: str, aprobada: bool, aprobado_por: str
    ) -> ResultadoResolucion:
        t0 = time.perf_counter()
        if not aprobado_por or not aprobado_por.strip():
            raise ValueError("aprobado_por es obligatorio")

        solicitud = self.approval.obtener_solicitud(solicitud_id)
        validar_solicitud_pendiente(
            solicitud_id, solicitud.estado if solicitud is not None else None
        )

        visita: Visita | None = None
        if solicitud is not None and solicitud.accion == AccionAprobacion.AGENDAR_VISITA:
            visita_id = solicitud.contexto.get("visita_id")
            if not visita_id:
                raise VisitaNoEncontrada(
                    "La solicitud no tiene visita_id asociada en su contexto."
                )
            if aprobada:
                visita = self.repository.aprobar_visita(visita_id, aprobado_por)
            else:
                visita = self.repository.rechazar_visita(visita_id, aprobado_por)

        resuelta = self.approval.resolver_solicitud(solicitud_id, aprobada, aprobado_por)

        self.tracer.registrar_paso(
            "use_case.resolver_aprobacion",
            (time.perf_counter() - t0) * 1000,
            metadata={
                "solicitud_id": solicitud_id,
                "aprobada": aprobada,
                "estado": resuelta.estado.value,
            },
        )

        return ResultadoResolucion(solicitud=resuelta, visita=visita)
