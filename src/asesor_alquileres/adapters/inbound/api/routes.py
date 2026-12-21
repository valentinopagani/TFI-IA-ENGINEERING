"""Endpoints de la API: consulta, costo, clausula, visita, aprobaciones y agente."""

from fastapi import APIRouter

from asesor_alquileres.adapters.inbound.api.schemas import (
    AgenteRequest,
    AgenteResponse,
    AprobarRequest,
    ClausulaRequest,
    ClausulaResponse,
    ConsultaRequest,
    ConsultaResponse,
    CostoRequest,
    CostoResponse,
    ResolucionResponse,
    SaludResponse,
    SolicitudPendienteResponse,
    VisitaOut,
    VisitaPendienteResponse,
    VisitaRequest,
    VisitaResponse,
)
from asesor_alquileres.config import config

router = APIRouter()


@router.get("/salud", response_model=SaludResponse)
def salud():
    return SaludResponse(
        estado="ok",
        rag_cargado=bool(config.rag_cargado),
        agente_listo=config.agente is not None,
        proveedor_llm=getattr(config.llm, "proveedor", "desconocido"),
    )


@router.post("/consulta", response_model=ConsultaResponse)
def consulta(req: ConsultaRequest):
    resultado = config.use_cases["responder_consulta"].ejecutar(req.pregunta)
    return ConsultaResponse(
        respuesta=resultado["respuesta"],
        citas=resultado.get("citas", []),
        documentos=resultado.get("documentos", []),
    )


@router.post("/costo", response_model=CostoResponse)
def costo(req: CostoRequest):
    resultado = config.use_cases["calcular_costo"].ejecutar(req.inmueble_id)
    return CostoResponse(
        alquiler=resultado.alquiler,
        expensas=resultado.expensas,
        impuestos=resultado.impuestos,
        comision_amortizada=resultado.comision_amortizada,
        total=resultado.total,
        detalle=resultado.detalle,
    )


@router.post("/clausula", response_model=ClausulaResponse)
def clausula(req: ClausulaRequest):
    resultado = config.use_cases["verificar_clausula"].ejecutar(
        req.contrato_id, req.texto_clausula
    )
    return ClausulaResponse(
        aplica=resultado.get("aplica"),
        explicacion=resultado["explicacion"],
        citas=resultado.get("citas", []),
    )


@router.post("/visita", response_model=VisitaResponse)
def visita(req: VisitaRequest):
    resultado = config.use_cases["agendar_visita"].ejecutar(
        inmueble_id=req.inmueble_id,
        solicitante_id=req.solicitante_id,
        fecha_propuesta=req.fecha_propuesta,
    )
    visita_guardada = resultado["visita"]
    return VisitaResponse(
        visita=VisitaOut(
            id=visita_guardada.id,
            inmueble_id=visita_guardada.inmueble_id,
            solicitante_id=visita_guardada.solicitante_id,
            fecha_propuesta=visita_guardada.fecha_propuesta.isoformat(),
            estado=visita_guardada.estado,
            aprobada_por=visita_guardada.aprobada_por,
        ),
        id_solicitud_aprobacion=resultado["id_solicitud_aprobacion"],
        estado=resultado["estado"],
    )


def _resolver(id_solicitud: str, aprobada: bool, aprobado_por: str) -> ResolucionResponse:
    resultado = config.use_cases["resolver_aprobacion"].ejecutar(
        id_solicitud, aprobada=aprobada, aprobado_por=aprobado_por
    )
    solicitud = resultado["solicitud"]
    visita = resultado["visita"]
    return ResolucionResponse(
        estado=solicitud.estado,
        solicitud_id=solicitud.id,
        visita_id=visita.id if visita else None,
        visita_estado=visita.estado if visita else None,
    )


@router.post("/aprobar/{id_solicitud}", response_model=ResolucionResponse)
def aprobar(id_solicitud: str, req: AprobarRequest):
    return _resolver(id_solicitud, True, req.aprobado_por)


@router.post("/rechazar/{id_solicitud}", response_model=ResolucionResponse)
def rechazar(id_solicitud: str, req: AprobarRequest):
    return _resolver(id_solicitud, False, req.aprobado_por)


@router.get("/visitas/pendientes", response_model=list[VisitaPendienteResponse])
def pendientes():
    visitas = config.repository.obtener_visitas_pendientes()
    return [
        VisitaPendienteResponse(
            id=v.id,
            inmueble_id=v.inmueble_id,
            solicitante_id=v.solicitante_id,
            fecha_propuesta=v.fecha_propuesta.isoformat(),
            estado=v.estado,
            aprobada_por=v.aprobada_por,
        )
        for v in visitas
    ]


@router.get("/solicitudes/pendientes", response_model=list[SolicitudPendienteResponse])
def solicitudes_pendientes():
    solicitudes = config.repository.listar_solicitudes_pendientes()
    return [
        SolicitudPendienteResponse(
            id=s.id,
            accion=s.accion,
            contexto=s.contexto,
            estado=s.estado,
            creado_en=s.creado_en.isoformat(),
        )
        for s in solicitudes
    ]


@router.post("/agente", response_model=AgenteResponse)
def agente(req: AgenteRequest):
    if config.agente is None:
        config.agente = config.crear_agente()
    resultado = config.agente.ejecutar(
        req.mensaje, sesion_id=req.sesion_id, parametros=req.parametros
    )
    return AgenteResponse(**resultado)
