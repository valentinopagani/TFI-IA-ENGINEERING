"""Puerto de confirmación humana antes de acciones de escritura."""

from abc import ABC, abstractmethod

from asesor_alquileres.domain.models import SolicitudAprobacion


class ApprovalPort(ABC):
    """Gestiona solicitudes de aprobación humana (human-in-the-loop)."""

    @abstractmethod
    def solicitar_aprobacion(self, accion: str, contexto: dict) -> str:
        """Registra una solicitud pendiente y devuelve su id."""

    @abstractmethod
    def obtener_solicitud(self, id_solicitud: str) -> SolicitudAprobacion | None:
        ...

    @abstractmethod
    def esta_aprobada(self, id_solicitud: str) -> bool:
        ...

    @abstractmethod
    def resolver_solicitud(
        self, id_solicitud: str, aprobada: bool, por: str
    ) -> SolicitudAprobacion:
        """Marca la solicitud como aprobada o rechazada."""

    @abstractmethod
    def listar_solicitudes_pendientes(self) -> list[SolicitudAprobacion]:
        ...
