"""Tests de integración del repositorio SQLite real (archivo temporal, sin red)."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from asesor_alquileres.adapters.outbound.seed_data import sembrar, sembrar_si_vacia
from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.resolver_aprobacion import ResolverAprobacion
from asesor_alquileres.domain.errors import (
    FechaInvalida,
    SolicitudNoEncontrada,
    SolicitudYaResuelta,
    VisitaYaAprobada,
)

FUTURO = datetime.now() + timedelta(days=30)


@pytest.fixture
def db_path(tmp_path):
    ruta = tmp_path / "datos.db"
    assert sembrar(str(ruta), force=True) is True
    return str(ruta)


@pytest.fixture
def repo(db_path):
    return SqliteRepository(db_path)


def test_seed_es_idempotente(db_path, repo):
    assert repo.contar_inmuebles() == 10
    assert sembrar_si_vacia(db_path) is False
    assert repo.contar_inmuebles() == 10
    assert sembrar(str(db_path), force=True) is True
    assert repo.contar_inmuebles() == 10


def test_repo_lee_inmuebles_y_contratos(repo):
    inmueble = repo.obtener_inmueble("inmueble_001")
    assert inmueble is not None
    assert inmueble.disponible is True
    assert inmueble.precio_alquiler_mensual == 250000.0
    assert repo.obtener_inmueble("inmueble_005").disponible is False
    assert repo.obtener_inmueble("no_existe") is None

    contrato = repo.obtener_contrato("contrato_001")
    assert contrato is not None
    assert contrato.fecha_inicio.isoformat() == "2025-01-01"
    assert contrato.fecha_fin.isoformat() == "2027-01-01"
    assert contrato.expensas_a_cargo_del_inquilino is True
    assert repo.obtener_contrato("no_existe") is None


def test_visitas_semilla(repo):
    pendientes = repo.obtener_visitas_pendientes()
    assert [v.id for v in pendientes] == ["visita_001"]
    assert repo.obtener_visita("visita_002").estado == "aprobada"
    assert repo.obtener_visita("no_existe") is None


def test_operaciones_concurrentes_desde_varios_hilos(repo):
    # Regresión del bug original: sqlite3.ProgrammingError por compartir conexión entre hilos
    def consultar(_):
        return repo.obtener_inmueble("inmueble_001")

    with ThreadPoolExecutor(max_workers=8) as pool:
        resultados = list(pool.map(consultar, range(32)))
    assert all(r is not None and r.id == "inmueble_001" for r in resultados)


def test_flujo_completo_agendar_y_aprobar(repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    solicitud_id = creada["id_solicitud_aprobacion"]
    visita_id = creada["visita"].id

    solicitud = repo.obtener_solicitud(solicitud_id)
    assert solicitud is not None
    assert solicitud.pendiente is True
    assert solicitud.contexto["visita_id"] == visita_id
    assert any(s.id == solicitud_id for s in repo.listar_solicitudes_pendientes())
    assert any(v.id == visita_id for v in repo.obtener_visitas_pendientes())

    resolver = ResolverAprobacion(repository=repo, approval=repo)
    resultado = resolver.ejecutar(solicitud_id, aprobada=True, aprobado_por="corredor_001")
    assert resultado["solicitud"].estado == "aprobada"
    assert resultado["solicitud"].resuelta_por == "corredor_001"
    assert resultado["solicitud"].resuelta_en is not None
    assert resultado["visita"].estado == "aprobada"
    assert repo.esta_aprobada(solicitud_id) is True
    assert repo.obtener_visita(visita_id).estado == "aprobada"
    assert repo.listar_solicitudes_pendientes() == []
    assert all(v.id != visita_id for v in repo.obtener_visitas_pendientes())

    with pytest.raises(SolicitudYaResuelta):
        resolver.ejecutar(solicitud_id, aprobada=True, aprobado_por="corredor_001")


def test_flujo_completo_agendar_y_rechazar(repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    solicitud_id = creada["id_solicitud_aprobacion"]
    visita_id = creada["visita"].id

    resolver = ResolverAprobacion(repository=repo, approval=repo)
    resultado = resolver.ejecutar(solicitud_id, aprobada=False, aprobado_por="corredor_001")
    assert resultado["solicitud"].estado == "rechazada"
    assert resultado["visita"].estado == "rechazada"
    assert repo.esta_aprobada(solicitud_id) is False
    assert repo.obtener_visita(visita_id).estado == "rechazada"


def test_agendar_visita_fecha_pasada_no_persiste(repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    with pytest.raises(FechaInvalida):
        agendar.ejecutar("inmueble_001", "s1", datetime.now() - timedelta(days=1))
    assert len(repo.obtener_visitas_pendientes()) == 1  # solo la semilla


def test_resolver_visita_ya_resuelta(repo):
    with pytest.raises(VisitaYaAprobada):
        repo.aprobar_visita("visita_002", "corredor_001")


def test_resolver_solicitud_inexistente(repo):
    with pytest.raises(SolicitudNoEncontrada):
        repo.resolver_solicitud("no_existe", True, "corredor_001")


def test_migracion_agrega_columnas_a_esquema_viejo(tmp_path):
    ruta = tmp_path / "vieja.db"
    con = sqlite3.connect(ruta)
    con.execute(
        "CREATE TABLE solicitudes_aprobacion ("
        "id TEXT PRIMARY KEY, accion TEXT, contexto TEXT, estado TEXT, creado_en TEXT)"
    )
    con.commit()
    con.close()

    repo = SqliteRepository(str(ruta))
    solicitud_id = repo.solicitar_aprobacion("agendar_visita", {"visita_id": "v1"})
    resuelta = repo.resolver_solicitud(solicitud_id, True, "corredor_001")
    assert resuelta.estado == "aprobada"
    assert resuelta.resuelta_por == "corredor_001"
    assert resuelta.resuelta_en is not None

    con = sqlite3.connect(ruta)
    columnas = {fila[1] for fila in con.execute("PRAGMA table_info(solicitudes_aprobacion)")}
    con.close()
    assert {"resuelta_por", "resuelta_en"} <= columnas
