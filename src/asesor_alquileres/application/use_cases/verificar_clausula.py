"""Caso de uso: verificar si una cláusula aplica según el contrato y el corpus normativo."""

import time

from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.retriever_port import RetrieverPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.seguridad import (
    MENSAJE_BLOQUEO,
    bloquear_si_inyeccion,
)
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.application.use_cases.prompts import (
    PROMPT_SISTEMA_CLAUSULA,
    formatear_contexto,
)
from asesor_alquileres.application.use_cases.resultados import ResultadoClausula
from asesor_alquileres.domain.errors import ClausulaNoAplicable, ContratoNoEncontrado


def _parsear_aplica(respuesta: str) -> bool | None:
    """Interpreta la primera línea que devuelve el LLM ('APLICA' o 'NO_APLICA')."""
    for linea in respuesta.upper().splitlines():
        limpia = linea.strip().strip("*#: ")
        if not limpia:
            continue
        if limpia.startswith(("NO_APLICA", "NO APLICA")):
            return False
        if limpia.startswith("APLICA"):
            return True
        break
    return None


class VerificarClausula:
    def __init__(
        self,
        repository: RepositoryPort,
        retriever: RetrieverPort,
        llm: LLMPort,
        tracer: TracerPort | None = None,
    ):
        self.repository = repository
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer or NullTracer()

    def ejecutar(self, contrato_id: str, texto_clausula: str) -> ResultadoClausula:
        if bloquear_si_inyeccion(
            texto_clausula,
            self.tracer,
            {"contrato_id": contrato_id, "canal": "clausula"},
        ):
            return ResultadoClausula(aplica=None, explicacion=MENSAJE_BLOQUEO)

        t0 = time.perf_counter()
        contrato = self.repository.obtener_contrato(contrato_id)
        if contrato is None:
            raise ContratoNoEncontrado(f"No se encontró el contrato {contrato_id}")

        resultados = self.retriever.buscar(texto_clausula, k=5)
        self.tracer.registrar_paso(
            "use_case.verificar_clausula.retriever",
            (time.perf_counter() - t0) * 1000,
            metadata={"contrato_id": contrato_id, "resultados": len(resultados)},
        )

        if not resultados:
            raise ClausulaNoAplicable(
                "No se encontró evidencia normativa en el corpus para evaluar la cláusula."
            )

        contexto = formatear_contexto(
            (r.documento, r.pagina, r.contenido) for r in resultados
        )
        mensajes = [
            {"rol": "sistema", "contenido": PROMPT_SISTEMA_CLAUSULA},
            {
                "rol": "usuario",
                "contenido": (
                    f"Cláusula a verificar:\n{texto_clausula}\n\n"
                    f"Contrato: {contrato.id}, inmueble {contrato.inmueble_id}, "
                    f"vigente desde {contrato.fecha_inicio} hasta {contrato.fecha_fin}.\n\n"
                    f"Contexto normativo:\n{contexto}"
                ),
            },
        ]

        t1 = time.perf_counter()
        respuesta = self.llm.generar(mensajes, temperatura=0.0)
        self.tracer.registrar_paso(
            "use_case.verificar_clausula.llm",
            (time.perf_counter() - t1) * 1000,
            metadata={"modelo": getattr(self.llm, "modelo", "desconocido")},
        )

        lineas = respuesta.strip().splitlines()
        explicacion = "\n".join(lineas[1:]).strip() if len(lineas) > 1 else respuesta
        if not explicacion:
            explicacion = respuesta

        return ResultadoClausula(
            aplica=_parsear_aplica(respuesta),
            explicacion=explicacion,
            citas=[{"documento": r.documento, "pagina": r.pagina} for r in resultados],
        )
