"""Tests unitarios de la capa de dominio (sin red)."""

from dataclasses import FrozenInstanceError
from datetime import date, datetime

import pytest

from asesor_alquileres.domain.errors import (
    AprobacionRequerida,
    ClausulaNoAplicable,
    ContratoNoEncontrado,
    DomainError,
    InmuebleNoEncontrado,
    VisitaYaAprobada,
)
from asesor_alquileres.domain.models import Contrato, CostoMensual, Inmueble, Visita


def test_inmueble_es_inmutable():
    i = Inmueble(
        id="i1",
        direccion="Calle 1",
        ciudad="CABA",
        precio_alquiler_mensual=100000.0,
        expensas_habituales_mensuales=20000.0,
        impuesto_inmobiliario_anual=120000.0,
        comision_inmobiliaria_una_vez=60000.0,
        disponible=True,
    )
    assert i.id == "i1"
    assert i.precio_alquiler_mensual == 100000.0
    assert i.expensas_habituales_mensuales == 20000.0
    with pytest.raises(FrozenInstanceError):
        i.precio_alquiler_mensual = 200000.0  # frozen


def test_contrato_fechas():
    c = Contrato(
        id="c1",
        inquilino_id="q1",
        inmueble_id="i1",
        fecha_inicio=date(2025, 1, 1),
        fecha_fin=date(2026, 1, 1),
        deposito_en_garantia=100000.0,
        alquiler_mensual=100000.0,
        expensas_a_cargo_del_inquilino=True,
        comision_a_cargo_del_inquilino=False,
        path_documento="contratos/contrato_001.txt",
        pagina_firma=1,
    )
    assert c.fecha_inicio < c.fecha_fin
    assert c.comision_a_cargo_del_inquilino is False


def test_visita_estado_pendiente():
    v = Visita(
        id="v1",
        inmueble_id="i1",
        solicitante_id="s1",
        fecha_propuesta=datetime(2025, 2, 10, 10, 0),
        estado="pendiente_aprobacion",
    )
    assert v.estado == "pendiente_aprobacion"
    assert v.aprobada_por is None


def test_costo_mensual_campos():
    c = CostoMensual(
        alquiler=100000.0,
        expensas=20000.0,
        comision_amortizada=5000.0,
        total=125000.0,
        detalle="detalle",
    )
    assert c.total == 125000.0
    assert not hasattr(c, "impuestos")


def test_errores_heredan_de_domain_error():
    for exc in [
        InmuebleNoEncontrado,
        ContratoNoEncontrado,
        ClausulaNoAplicable,
        VisitaYaAprobada,
        AprobacionRequerida,
    ]:
        assert issubclass(exc, DomainError)
        e = exc("mensaje")
        assert str(e) == "mensaje"
