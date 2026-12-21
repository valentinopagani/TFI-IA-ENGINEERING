"""Servicio que ejecuta el agente conversacional con seguridad y trazabilidad."""

import time
from typing import Any

from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.seguridad import MENSAJE_BLOQUEO, detectar_inyeccion


class AgenteConversacional:
    """Envuelve el grafo LangGraph compilado y normaliza la respuesta para la API."""

    def __init__(self, grafo, tracer: TracerPort | None = None):
        self.grafo = grafo
        self.tracer = tracer

    def ejecutar(
        self,
        mensaje: str,
        sesion_id: str = "default",
        parametros: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if detectar_inyeccion(mensaje):
            if self.tracer:
                self.tracer.registrar_paso(
                    "seguridad.inyeccion_bloqueada",
                    0.0,
                    metadata={
                        "consulta": mensaje,
                        "sesion_id": sesion_id,
                        "canal": "agente",
                    },
                )
            return {
                "respuesta": MENSAJE_BLOQUEO,
                "intencion": "bloqueada",
                "citas": [],
                "requiere_aprobacion": False,
                "id_aprobacion_pendiente": None,
                "sesion_id": sesion_id,
            }

        t0 = time.perf_counter()
        # Se resetean los campos de salida de cada turno; `mensajes` se acumula vía reducer.
        entrada: dict[str, Any] = {
            "consulta_original": mensaje,
            "parametros": parametros or {},
            "contexto_rag": [],
            "citas": [],
            "herramienta_a_ejecutar": None,
            "requiere_aprobacion": False,
            "id_aprobacion_pendiente": None,
            "respuesta_final": None,
        }
        resultado = self.grafo.invoke(
            entrada,
            config={"configurable": {"thread_id": sesion_id}},
        )
        latencia_total_ms = (time.perf_counter() - t0) * 1000
        intencion = resultado.get("intencion") or "desconocida"

        if self.tracer:
            # Traza de conversación del turno: refleja el camino real recorrido en el grafo
            pasos: list[dict[str, Any]] = [{"nodo": "router", "intencion": intencion}]
            if intencion == "consulta_documento":
                pasos.append(
                    {
                        "nodo": "retriever",
                        "resultados": len(resultado.get("contexto_rag") or []),
                    }
                )
            elif intencion in ("calcular_costo", "verificar_clausula", "agendar_visita"):
                pasos.append(
                    {
                        "nodo": "tools_ejecutor",
                        "herramienta": resultado.get("herramienta_a_ejecutar") or intencion,
                    }
                )
                if resultado.get("requiere_aprobacion"):
                    pasos.append(
                        {
                            "nodo": "human_in_loop",
                            "solicitud_id": resultado.get("id_aprobacion_pendiente"),
                        }
                    )
            pasos.append({"nodo": "responder"})

            metadata = {
                "sesion_id": sesion_id,
                "intencion": intencion,
                "requiere_aprobacion": bool(resultado.get("requiere_aprobacion")),
                "id_aprobacion_pendiente": resultado.get("id_aprobacion_pendiente"),
                "cantidad_citas": len(resultado.get("citas") or []),
                "latencia_total_ms": round(latencia_total_ms, 2),
            }
            self.tracer.trazar("conversacion", pasos, metadata=metadata)
            self.tracer.registrar_paso(
                "agente.ejecutar", latencia_total_ms, metadata=metadata
            )

        return {
            "respuesta": resultado.get("respuesta_final") or "",
            "intencion": resultado.get("intencion") or "desconocida",
            "citas": resultado.get("citas") or [],
            "requiere_aprobacion": bool(resultado.get("requiere_aprobacion")),
            "id_aprobacion_pendiente": resultado.get("id_aprobacion_pendiente"),
            "sesion_id": sesion_id,
        }
