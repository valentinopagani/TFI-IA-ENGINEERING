"""Contenedor tipado de los casos de uso que inyecta el composition root."""

from dataclasses import dataclass

from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.calcular_costo_alquiler import (
    CalcularCostoAlquiler,
)
from asesor_alquileres.application.use_cases.resolver_aprobacion import ResolverAprobacion
from asesor_alquileres.application.use_cases.responder_consulta import ResponderConsulta
from asesor_alquileres.application.use_cases.verificar_clausula import VerificarClausula


@dataclass(frozen=True)
class CasosDeUso:
    """Casos de uso disponibles para los adaptadores inbound y el agente."""

    responder_consulta: ResponderConsulta
    calcular_costo: CalcularCostoAlquiler
    verificar_clausula: VerificarClausula
    agendar_visita: AgendarVisita
    resolver_aprobacion: ResolverAprobacion
