"""Servidor MCP que expone la herramienta agendar_visita.

Usa la API de `mcp` 2.x: los handlers `on_list_tools` / `on_call_tool` se pasan al
constructor de `Server` y devuelven `ListToolsResult` / `CallToolResult`.
"""

import asyncio
import json
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError

from asesor_alquileres.application.seguridad import MENSAJE_BLOQUEO, detectar_inyeccion
from asesor_alquileres.config import config
from asesor_alquileres.domain.errors import DomainError

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

    _MCP_DISPONIBLE = True
except ImportError:  # pragma: no cover
    _MCP_DISPONIBLE = False


class AgendarVisitaInput(BaseModel):
    """Validación de entrada de la herramienta MCP (misma validación que la API)."""

    inmueble_id: str = Field(..., min_length=1)
    solicitante_id: str = Field(..., min_length=1)
    fecha_propuesta: datetime


def _texto(payload: dict, is_error: bool = False):
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, default=str))],
        is_error=is_error,
    )


async def ejecutar_agendar_visita(arguments: dict):
    """Lógica real de la herramienta MCP: valida, controla injection y llama al caso de uso."""
    try:
        datos = AgendarVisitaInput.model_validate(arguments or {})
    except ValidationError as exc:
        return _texto(
            {"error": "Entrada inválida", "detalles": json.loads(exc.json())}, is_error=True
        )

    if detectar_inyeccion(datos.inmueble_id) or detectar_inyeccion(datos.solicitante_id):
        return _texto({"error": MENSAJE_BLOQUEO}, is_error=True)

    try:
        resultado = config.use_cases["agendar_visita"].ejecutar(
            inmueble_id=datos.inmueble_id,
            solicitante_id=datos.solicitante_id,
            fecha_propuesta=datos.fecha_propuesta,
        )
    except (DomainError, ValueError) as exc:
        return _texto({"error": str(exc)}, is_error=True)

    return _texto(
        {
            "visita": {
                "id": resultado["visita"].id,
                "estado": resultado["visita"].estado,
            },
            "id_solicitud_aprobacion": resultado["id_solicitud_aprobacion"],
            "estado": "pendiente_aprobacion",
        }
    )


async def _listar_tools(ctx, params):
    return ListToolsResult(
        tools=[
            Tool(
                name="agendar_visita",
                description=(
                    "Agenda una visita a un inmueble. Crea la visita en estado "
                    "pendiente_aprobacion y una solicitud de confirmación humana."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "inmueble_id": {"type": "string", "minLength": 1},
                        "solicitante_id": {"type": "string", "minLength": 1},
                        "fecha_propuesta": {"type": "string", "format": "date-time"},
                    },
                    "required": ["inmueble_id", "solicitante_id", "fecha_propuesta"],
                },
            )
        ]
    )


async def _llamar_tool(ctx, params):
    if params.name != "agendar_visita":
        return _texto({"error": f"Herramienta desconocida: {params.name}"}, is_error=True)
    return await ejecutar_agendar_visita(params.arguments or {})


def crear_servidor():
    """Crea el servidor MCP con la herramienta registrada (reutilizable en tests)."""
    if not _MCP_DISPONIBLE:
        raise RuntimeError(
            "El paquete 'mcp' no está instalado. Instálalo con: pip install mcp"
        )
    return Server(
        "asesor-alquileres-mcp",
        on_list_tools=_listar_tools,
        on_call_tool=_llamar_tool,
    )


async def main():
    server = crear_servidor()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
