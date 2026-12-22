"""Esquemas Pydantic compartidos por los adaptadores inbound (API y MCP)."""

from datetime import datetime

from pydantic import BaseModel, Field


class VisitaRequest(BaseModel):
    """Entrada para agendar una visita (misma validación en API y MCP)."""

    inmueble_id: str = Field(..., min_length=1)
    solicitante_id: str = Field(..., min_length=1)
    fecha_propuesta: datetime
