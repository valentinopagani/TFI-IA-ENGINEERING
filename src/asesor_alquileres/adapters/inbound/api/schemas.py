"""Modelos Pydantic de request/response de la API FastAPI."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ConsultaRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, description="Pregunta del usuario sobre contratos/leyes")


class ConsultaResponse(BaseModel):
    respuesta: str
    citas: list[dict] = Field(default_factory=list)
    documentos: list[str] = Field(default_factory=list)


class CostoRequest(BaseModel):
    inmueble_id: str = Field(..., min_length=1, description="ID del inmueble")


class CostoResponse(BaseModel):
    alquiler: float
    expensas: float
    impuestos: float
    comision_amortizada: float
    total: float
    detalle: str


class ClausulaRequest(BaseModel):
    contrato_id: str = Field(..., min_length=1, description="ID del contrato")
    texto_clausula: str = Field(..., min_length=1, description="Texto de la cláusula a verificar")


class ClausulaResponse(BaseModel):
    aplica: bool | None = None
    explicacion: str
    citas: list[dict] = Field(default_factory=list)


class VisitaRequest(BaseModel):
    inmueble_id: str = Field(..., min_length=1)
    solicitante_id: str = Field(..., min_length=1)
    fecha_propuesta: datetime


class VisitaOut(BaseModel):
    id: str
    inmueble_id: str
    solicitante_id: str
    fecha_propuesta: str
    estado: str
    aprobada_por: str | None = None


class VisitaResponse(BaseModel):
    visita: VisitaOut
    id_solicitud_aprobacion: str
    estado: str


class AprobarRequest(BaseModel):
    aprobado_por: str = Field(..., min_length=1, description="Quién aprueba/rechaza")


class ResolucionResponse(BaseModel):
    estado: str
    solicitud_id: str
    visita_id: str | None = None
    visita_estado: str | None = None


class VisitaPendienteResponse(BaseModel):
    id: str
    inmueble_id: str
    solicitante_id: str
    fecha_propuesta: str
    estado: str
    aprobada_por: str | None = None


class SolicitudPendienteResponse(BaseModel):
    id: str
    accion: str
    contexto: dict[str, Any]
    estado: str
    creado_en: str


class AgenteRequest(BaseModel):
    mensaje: str = Field(..., min_length=1, description="Mensaje del usuario")
    sesion_id: str = Field(default="default", min_length=1, description="ID de conversación (thread_id)")
    parametros: dict[str, Any] | None = Field(
        default=None,
        description="Parámetros explícitos opcionales (inmueble_id, solicitante_id, fecha_propuesta, ...)",
    )


class AgenteResponse(BaseModel):
    respuesta: str
    intencion: str
    citas: list[dict] = Field(default_factory=list)
    requiere_aprobacion: bool = False
    id_aprobacion_pendiente: str | None = None
    sesion_id: str


class SaludResponse(BaseModel):
    estado: str
    rag_cargado: bool
    agente_listo: bool
    proveedor_llm: str
