from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ResultadoBusqueda:
    contenido: str
    documento: str
    pagina: int
    score: float


class RetrieverPort(ABC):
    """Puerto de búsqueda híbrida (densa + BM25) con citas de documento y página."""

    @abstractmethod
    def buscar(self, consulta: str, k: int) -> list[ResultadoBusqueda]:
        ...
