"""Caso de uso: calcular el costo mensual del inquilino para un inmueble.

Costo del inquilino = alquiler + expensas habituales + comisión inmobiliaria
amortizada solo si el contrato vigente del inmueble la pone a su cargo.
No incluye el impuesto inmobiliario (a cargo del propietario) ni las expensas
extraordinarias no habituales (art. 1209 CCyC).
"""

import time

from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.domain.errors import InmuebleNoEncontrado
from asesor_alquileres.domain.models import CostoMensual


class CalcularCostoAlquiler:
    def __init__(self, repository: RepositoryPort, tracer: TracerPort | None = None):
        self.repository = repository
        self.tracer = tracer or NullTracer()

    def ejecutar(self, inmueble_id: str) -> CostoMensual:
        t0 = time.perf_counter()
        inmueble = self.repository.obtener_inmueble(inmueble_id)
        if inmueble is None:
            raise InmuebleNoEncontrado(f"No se encontró el inmueble {inmueble_id}")

        contrato = self.repository.obtener_contrato_por_inmueble(inmueble_id)
        alquiler = inmueble.precio_alquiler_mensual
        expensas = inmueble.expensas_habituales_mensuales
        comision_a_cargo_del_inquilino = bool(
            contrato is not None and contrato.comision_a_cargo_del_inquilino
        )
        comision_amortizada = (
            inmueble.comision_inmobiliaria_una_vez / 12
            if comision_a_cargo_del_inquilino
            else 0.0
        )
        total = alquiler + expensas + comision_amortizada

        detalle_comision = (
            f"Comisión amortizada (única/12): ${comision_amortizada:,.2f}"
            if comision_a_cargo_del_inquilino
            else "Comisión inmobiliaria a cargo del propietario"
        )
        detalle = (
            f"Alquiler: ${alquiler:,.2f} + "
            f"Expensas habituales: ${expensas:,.2f} + "
            f"{detalle_comision} = "
            f"Total: ${total:,.2f}"
        )

        self.tracer.registrar_paso(
            "use_case.calcular_costo",
            (time.perf_counter() - t0) * 1000,
            metadata={
                "inmueble_id": inmueble_id,
                "total": total,
                "comision_a_cargo_del_inquilino": comision_a_cargo_del_inquilino,
            },
        )

        return CostoMensual(
            alquiler=alquiler,
            expensas=expensas,
            comision_amortizada=comision_amortizada,
            total=total,
            detalle=detalle,
        )
