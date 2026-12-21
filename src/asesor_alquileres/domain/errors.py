"""Errores de dominio (sin dependencias externas)."""


class DomainError(Exception):
    """Error base del dominio."""


class EntradaInvalida(DomainError):
    """La entrada del usuario no cumple una regla de negocio (HTTP 400)."""


class FechaInvalida(EntradaInvalida):
    """La fecha propuesta para una visita no es válida (p. ej. está en el pasado)."""


class ContenidoNoPermitido(EntradaInvalida):
    """Se detectó un intento de prompt injection en la entrada."""


class InmuebleNoEncontrado(DomainError):
    pass


class ContratoNoEncontrado(DomainError):
    pass


class VisitaNoEncontrada(DomainError):
    pass


class SolicitudNoEncontrada(DomainError):
    pass


class SolicitudYaResuelta(DomainError):
    pass


class ClausulaNoAplicable(DomainError):
    pass


class VisitaYaAprobada(DomainError):
    pass


class AprobacionRequerida(DomainError):
    pass
