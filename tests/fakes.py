"""Dobles de prueba compartidos (sin red ni disco) para tests unitarios e integración."""

from dataclasses import replace
from datetime import date, datetime

from asesor_alquileres.application.ports.approval_port import ApprovalPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.retriever_port import ResultadoBusqueda
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.domain.errors import (
    SolicitudNoEncontrada,
    SolicitudYaResuelta,
    VisitaNoEncontrada,
    VisitaYaAprobada,
)
from asesor_alquileres.domain.models import (
    Contrato,
    Inmueble,
    SolicitudAprobacion,
    Visita,
)

INMUEBLE_DEMO = Inmueble(
    id="inmueble_001",
    direccion="Av. Corrientes 1234",
    ciudad="CABA",
    precio_alquiler_mensual=250000.0,
    expensas_mensuales=45000.0,
    impuesto_inmobiliario_anual=360000.0,
    comision_inmobiliaria_una_vez=180000.0,
    disponible=True,
)

INMUEBLE_NO_DISPONIBLE = Inmueble(
    id="inmueble_005",
    direccion="Rivadavia 1010",
    ciudad="Mendoza",
    precio_alquiler_mensual=170000.0,
    expensas_mensuales=28000.0,
    impuesto_inmobiliario_anual=220000.0,
    comision_inmobiliaria_una_vez=110000.0,
    disponible=False,
)

CONTRATO_DEMO = Contrato(
    id="contrato_001",
    inquilino_id="inquilino_001",
    inmueble_id="inmueble_001",
    fecha_inicio=date(2025, 1, 1),
    fecha_fin=date(2027, 1, 1),
    deposito_en_garantia=250000.0,
    alquiler_mensual=250000.0,
    expensas_a_cargo_del_inquilino=True,
    path_documento="contratos/contrato_inquilino_001.pdf",
    pagina_firma=12,
)


class FakeRepository(RepositoryPort, ApprovalPort):
    """Repositorio + aprobaciones en memoria: misma semántica que SqliteRepository."""

    def __init__(self, inmuebles=None, contratos=None):
        self.inmuebles = {
            i.id: i for i in (inmuebles if inmuebles is not None else [INMUEBLE_DEMO])
        }
        self.contratos = {
            c.id: c for c in (contratos if contratos is not None else [CONTRATO_DEMO])
        }
        self.visitas = {}
        self.solicitudes = {}
        self._secuencia = 0

    # --- RepositoryPort ---
    def obtener_inmueble(self, id: str) -> Inmueble | None:
        return self.inmuebles.get(id)

    def obtener_contrato(self, id: str) -> Contrato | None:
        return self.contratos.get(id)

    def guardar_visita(self, visita: Visita) -> Visita:
        self.visitas[visita.id] = visita
        return visita

    def obtener_visita(self, id: str) -> Visita | None:
        return self.visitas.get(id)

    def obtener_visitas_pendientes(self):
        return [
            v for v in self.visitas.values() if v.estado == "pendiente_aprobacion"
        ]

    def _resolver_visita(self, id: str, estado: str, por: str) -> Visita:
        visita = self.visitas.get(id)
        if visita is None:
            raise VisitaNoEncontrada(f"No se encontró la visita {id}")
        if visita.estado != "pendiente_aprobacion":
            raise VisitaYaAprobada(
                f"La visita {id} no está pendiente de aprobación (estado: {visita.estado})."
            )
        actualizada = replace(visita, estado=estado, aprobada_por=por)
        self.visitas[id] = actualizada
        return actualizada

    def aprobar_visita(self, id: str, por: str) -> Visita:
        return self._resolver_visita(id, "aprobada", por)

    def rechazar_visita(self, id: str, por: str) -> Visita:
        return self._resolver_visita(id, "rechazada", por)

    # --- ApprovalPort ---
    def solicitar_aprobacion(self, accion: str, contexto: dict) -> str:
        self._secuencia += 1
        solicitud_id = f"solicitud_{self._secuencia}"
        self.solicitudes[solicitud_id] = SolicitudAprobacion(
            id=solicitud_id,
            accion=accion,
            contexto=dict(contexto),
            estado="pendiente",
            creado_en=datetime.now(),
        )
        return solicitud_id

    def obtener_solicitud(self, id_solicitud: str) -> SolicitudAprobacion | None:
        return self.solicitudes.get(id_solicitud)

    def esta_aprobada(self, id_solicitud: str) -> bool:
        solicitud = self.solicitudes.get(id_solicitud)
        return bool(solicitud and solicitud.estado == "aprobada")

    def resolver_solicitud(
        self, id_solicitud: str, aprobada: bool, por: str
    ) -> SolicitudAprobacion:
        solicitud = self.solicitudes.get(id_solicitud)
        if solicitud is None:
            raise SolicitudNoEncontrada(f"No se encontró la solicitud {id_solicitud}")
        if solicitud.estado != "pendiente":
            raise SolicitudYaResuelta(
                f"La solicitud {id_solicitud} ya fue resuelta ({solicitud.estado})."
            )
        actualizada = replace(
            solicitud,
            estado="aprobada" if aprobada else "rechazada",
            resuelta_por=por,
            resuelta_en=datetime.now(),
        )
        self.solicitudes[id_solicitud] = actualizada
        return actualizada

    def listar_solicitudes_pendientes(self):
        return [s for s in self.solicitudes.values() if s.estado == "pendiente"]


class FakeLLM:
    """LLM falso con respuestas encoladas (o una por defecto) y registro de llamadas."""

    modelo = "fake-model"
    modelo_embed = "fake-embed"
    proveedor = "fake"

    def __init__(self, respuestas=None, respuesta="Respuesta de prueba [ley_27551.txt, p. 12]."):
        self.respuestas = list(respuestas or [])
        self.respuesta = respuesta
        self.llamadas = []

    def generar(self, mensajes, temperatura=0.0):
        self.llamadas.append({"mensajes": mensajes, "temperatura": temperatura})
        if self.respuestas:
            return self.respuestas.pop(0)
        return self.respuesta

    def embedding(self, texto):
        """Embedding determinista de 8 dimensiones (sin red) para probar el retriever."""
        vector = [0.0] * 8
        for i, byte in enumerate(texto.encode("utf-8")):
            vector[i % 8] += (byte % 7) + 1
        return vector


class FakeRetriever:
    def __init__(self, resultados=None):
        if resultados is None:
            resultados = [
                ResultadoBusqueda(
                    contenido="Está prohibido deducir el depósito del último mes.",
                    documento="ley_27551.txt",
                    pagina=12,
                    score=0.9,
                )
            ]
        self.resultados = resultados
        self.consultas = []

    def buscar(self, consulta, k=5):
        self.consultas.append(consulta)
        return self.resultados[:k]

    def cargar(self, ruta=None):
        return bool(self.resultados)

    def esta_cargado(self):
        return bool(self.resultados)


class FakeTracer(TracerPort):
    def __init__(self):
        self.pasos = []
        self.trazas = []

    def registrar_paso(
        self,
        nombre,
        latencia_ms,
        tokens_entrada=0,
        tokens_salida=0,
        costo_usd=0.0,
        metadata=None,
    ):
        self.pasos.append(
            {
                "nombre": nombre,
                "latencia_ms": latencia_ms,
                "tokens_entrada": tokens_entrada,
                "tokens_salida": tokens_salida,
                "costo_usd": costo_usd,
                "metadata": metadata or {},
            }
        )

    def trazar(self, nombre, pasos, metadata=None):
        self.trazas.append({"nombre": nombre, "pasos": pasos, "metadata": metadata or {}})
