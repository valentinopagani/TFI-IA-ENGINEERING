"""Puerto de acceso a datos estructurados (inmuebles, contratos, visitas)."""

from abc import ABC, abstractmethod

from asesor_alquileres.domain.models import Contrato, Inmueble, Visita


class RepositoryPort(ABC):
    """Puerto de lectura/escritura de datos estructurados."""

    @abstractmethod
    def obtener_inmueble(self, id: str) -> Inmueble | None:
        ...

    @abstractmethod
    def obtener_contrato(self, id: str) -> Contrato | None:
        ...

    @abstractmethod
    def guardar_visita(self, visita: Visita) -> Visita:
        ...

    @abstractmethod
    def obtener_visita(self, id: str) -> Visita | None:
        ...

    @abstractmethod
    def obtener_visitas_pendientes(self) -> list[Visita]:
        ...

    @abstractmethod
    def aprobar_visita(self, id: str, por: str) -> Visita:
        ...

    @abstractmethod
    def rechazar_visita(self, id: str, por: str) -> Visita:
        ...
