"""Caso de uso: responder una consulta sobre contratos/leyes mediante RAG híbrido."""

import time

from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.retriever_port import RetrieverPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.seguridad import (
    MENSAJE_BLOQUEO,
    bloquear_si_inyeccion,
)
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.application.use_cases.prompts import (
    MENSAJE_SIN_INFORMACION_CORPUS,
    construir_mensajes_rag,
    formatear_contexto,
)
from asesor_alquileres.application.use_cases.resultados import ResultadoConsulta


class ResponderConsulta:
    def __init__(
        self,
        llm: LLMPort,
        retriever: RetrieverPort,
        tracer: TracerPort | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.tracer = tracer or NullTracer()

    def ejecutar(self, pregunta: str, k: int = 5) -> ResultadoConsulta:
        if bloquear_si_inyeccion(pregunta, self.tracer, {"canal": "consulta"}):
            return ResultadoConsulta(respuesta=MENSAJE_BLOQUEO)

        t0 = time.perf_counter()
        resultados = self.retriever.buscar(pregunta, k=k)
        self.tracer.registrar_paso(
            "use_case.responder_consulta.retriever",
            (time.perf_counter() - t0) * 1000,
            metadata={"pregunta": pregunta, "resultados": len(resultados)},
        )

        if not resultados:
            return ResultadoConsulta(respuesta=MENSAJE_SIN_INFORMACION_CORPUS)

        contexto = formatear_contexto(
            (r.documento, r.pagina, r.contenido) for r in resultados
        )
        mensajes = construir_mensajes_rag(pregunta, contexto)

        t1 = time.perf_counter()
        respuesta = self.llm.generar(mensajes, temperatura=0.2)
        self.tracer.registrar_paso(
            "use_case.responder_consulta.llm",
            (time.perf_counter() - t1) * 1000,
            metadata={"modelo": getattr(self.llm, "modelo", "desconocido")},
        )

        return ResultadoConsulta(
            respuesta=respuesta,
            citas=[{"documento": r.documento, "pagina": r.pagina} for r in resultados],
            documentos=[r.documento for r in resultados],
        )
