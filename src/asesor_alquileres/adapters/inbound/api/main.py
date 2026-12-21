"""FastAPI app — adaptador inbound HTTP."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from asesor_alquileres.adapters.inbound.api.routes import router
from asesor_alquileres.config import config
from asesor_alquileres.domain.errors import (
    AprobacionRequerida,
    ClausulaNoAplicable,
    ContratoNoEncontrado,
    DomainError,
    EntradaInvalida,
    InmuebleNoEncontrado,
    SolicitudNoEncontrada,
    SolicitudYaResuelta,
    VisitaNoEncontrada,
    VisitaYaAprobada,
)

# Mapeo de errores de dominio a códigos HTTP (el 500 queda solo para fallas inesperadas)
_MAPA_HTTP = (
    (InmuebleNoEncontrado, 404),
    (ContratoNoEncontrado, 404),
    (VisitaNoEncontrada, 404),
    (SolicitudNoEncontrada, 404),
    (SolicitudYaResuelta, 409),
    (VisitaYaAprobada, 409),
    (EntradaInvalida, 400),
    (ClausulaNoAplicable, 422),
    (AprobacionRequerida, 403),
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Arranque: siembra la DB si está vacía, carga el índice RAG y compila el agente
    config.inicializar()
    yield


app = FastAPI(
    title="Asesor de Alquileres e Inmobiliaria",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(DomainError)
async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
    status_code = 400
    for clase, codigo in _MAPA_HTTP:
        if isinstance(exc, clase):
            status_code = codigo
            break
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})
