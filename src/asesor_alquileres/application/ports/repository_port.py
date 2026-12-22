"""Puerto de acceso a datos estructurados (inmuebles, contratos, visitas)."""

from abc import ABC, abstractmethod

from asesor_alquileres.domain.models import Contrato, Inmueble, Visita


class RepositoryPort(ABC):
    """Puerto de lectura/escritura de datos estructurados."""

    @abstractmethod
    def obtener_inmueble(self, inmueble_id: str) -> Inmueble | None:
        ...

    @abstractmethod
    def obtener_contrato(self, contrato_id: str) -> Contrato | None:
        ...

    @abstractmethod
    def obtener_contrato_por_inmueble(self, inmueble_id: str) -> Contrato | None:
        ...

    @abstractmethod
    def guardar_visita(self, visita: Visita) -> Visita:
        ...

    @abstractmethod
    def obtener_visitas_pendientes(self) -> list[Visita]:
        ...

    @abstractmethod
    def aprobar_visita(self, visita_id: str, aprobado_por: str) -> Visita:
        ...

    @abstractmethod
    def rechazar_visita(self, visita_id: str, aprobado_por: str) -> Visita:
        ...
