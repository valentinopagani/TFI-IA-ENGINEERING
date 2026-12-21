from abc import ABC, abstractmethod


class LLMPort(ABC):
    """Puerto para generación de texto y embeddings."""

    @abstractmethod
    def generar(self, mensajes: list[dict[str, str]], temperatura: float) -> str:
        ...

    @abstractmethod
    def embedding(self, texto: str) -> list[float]:
        ...
