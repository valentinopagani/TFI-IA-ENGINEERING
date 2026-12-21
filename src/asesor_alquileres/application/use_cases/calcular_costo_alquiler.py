"""Caso de uso: calcular el costo mensual total de un inmueble."""

import time

from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.domain.errors import InmuebleNoEncontrado
from asesor_alquileres.domain.models import CostoMensual


class CalcularCostoAlquiler:
    def __init__(self, repository: RepositoryPort, tracer: TracerPort | None = None):
        self.repository = repository
        self.tracer = tracer

    def ejecutar(self, inmueble_id: str) -> CostoMensual:
        t0 = time.perf_counter()
        inmueble = self.repository.obtener_inmueble(inmueble_id)
        if inmueble is None:
            raise InmuebleNoEncontrado(f"No se encontró el inmueble {inmueble_id}")

        alquiler = inmueble.precio_alquiler_mensual
        expensas = inmueble.expensas_mensuales
        impuestos = inmueble.impuesto_inmobiliario_anual / 12
        comision_amortizada = inmueble.comision_inmobiliaria_una_vez / 12
        total = alquiler + expensas + impuestos + comision_amortizada

        detalle = (
            f"Alquiler: ${alquiler:,.2f} + "
            f"Expensas: ${expensas:,.2f} + "
            f"Impuestos (anual/12): ${impuestos:,.2f} + "
            f"Comisión amortizada (única/12): ${comision_amortizada:,.2f} = "
            f"Total: ${total:,.2f}"
        )

        if self.tracer:
            self.tracer.registrar_paso(
                "use_case.calcular_costo",
                (time.perf_counter() - t0) * 1000,
                metadata={"inmueble_id": inmueble_id, "total": total},
            )

        return CostoMensual(
            alquiler=alquiler,
            expensas=expensas,
            impuestos=impuestos,
            comision_amortizada=comision_amortizada,
            total=total,
            detalle=detalle,
        )
