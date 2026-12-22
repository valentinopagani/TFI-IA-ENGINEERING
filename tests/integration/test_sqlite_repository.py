"""Tests de integración del repositorio SQLite real y del importador `.txt`."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from asesor_alquileres.adapters.outbound.importador_txt import (
    importar_datos,
    importar_si_vacio,
)
from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.resolver_aprobacion import (
    ResolverAprobacion,
)
from asesor_alquileres.domain.errors import (
    FechaInvalida,
    SolicitudNoEncontrada,
    SolicitudYaResuelta,
    VisitaYaAprobada,
)
from asesor_alquileres.domain.models import (
    AccionAprobacion,
    EstadoSolicitud,
    EstadoVisita,
)
from asesor_alquileres.rutas import ruta_datos_por_defecto

FUTURO = datetime.now() + timedelta(days=30)


@pytest.fixture
def db_path(tmp_path):
    ruta = tmp_path / "datos.db"
    resumen = importar_datos(str(ruta), ruta_datos_por_defecto())
    assert resumen == {"inmuebles": 10, "contratos": 5}
    return str(ruta)


@pytest.fixture
def repo(db_path):
    return SqliteRepository(db_path)


def _visita_en_db(db_path: str, visita_id: str) -> dict | None:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        fila = con.execute(
            "SELECT * FROM visitas WHERE id = ?", (visita_id,)
        ).fetchone()
    finally:
        con.close()
    return dict(fila) if fila else None


def test_importacion_es_idempotente(db_path, repo):
    assert repo.contar_inmuebles() == 10
    assert repo.contar_contratos() == 5
    assert importar_si_vacio(db_path, ruta_datos_por_defecto()) is False
    assert repo.contar_inmuebles() == 10
    assert importar_datos(db_path, ruta_datos_por_defecto()) == {
        "inmuebles": 10,
        "contratos": 5,
    }
    assert repo.contar_inmuebles() == 10
    assert repo.contar_contratos() == 5


def test_importacion_no_borra_visitas_ni_solicitudes(db_path, repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    importar_datos(db_path, ruta_datos_por_defecto())
    assert repo.contar_visitas() == 1
    assert repo.obtener_solicitud(creada.id_solicitud_aprobacion) is not None


def test_repo_lee_inmuebles_y_contratos(repo):
    inmueble = repo.obtener_inmueble("inmueble_001")
    assert inmueble is not None
    assert inmueble.disponible is True
    assert inmueble.precio_alquiler_mensual == 280000.0
    assert inmueble.expensas_habituales_mensuales == 45000.0
    assert repo.obtener_inmueble("inmueble_005").disponible is False
    assert repo.obtener_inmueble("no_existe") is None

    contrato = repo.obtener_contrato("contrato_001")
    assert contrato is not None
    assert contrato.fecha_inicio.isoformat() == "2025-01-01"
    assert contrato.fecha_fin.isoformat() == "2027-01-01"
    assert contrato.expensas_a_cargo_del_inquilino is True
    assert contrato.comision_a_cargo_del_inquilino is True
    assert contrato.path_documento == "contratos/contrato_001.txt"
    assert repo.obtener_contrato("contrato_002").comision_a_cargo_del_inquilino is False
    assert repo.obtener_contrato("no_existe") is None
    assert repo.obtener_contrato_por_inmueble("inmueble_001").id == "contrato_001"


def test_visitas_arrancan_vacias(repo):
    assert repo.contar_visitas() == 0
    assert repo.obtener_visitas_pendientes() == []
    assert repo.listar_solicitudes_pendientes() == []


def test_operaciones_concurrentes_desde_varios_hilos(repo):
    # Regresión del bug original: sqlite3.ProgrammingError por compartir conexión entre hilos
    def consultar(_):
        return repo.obtener_inmueble("inmueble_001")

    with ThreadPoolExecutor(max_workers=8) as pool:
        resultados = list(pool.map(consultar, range(32)))
    assert all(r is not None and r.id == "inmueble_001" for r in resultados)


def test_flujo_completo_agendar_y_aprobar(repo, db_path):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    solicitud_id = creada.id_solicitud_aprobacion
    visita_id = creada.visita.id

    solicitud = repo.obtener_solicitud(solicitud_id)
    assert solicitud is not None
    assert solicitud.pendiente is True
    assert solicitud.contexto["visita_id"] == visita_id
    assert any(s.id == solicitud_id for s in repo.listar_solicitudes_pendientes())
    assert any(v.id == visita_id for v in repo.obtener_visitas_pendientes())

    resolver = ResolverAprobacion(repository=repo, approval=repo)
    resultado = resolver.ejecutar(
        solicitud_id, aprobada=True, aprobado_por="corredor_001"
    )
    assert resultado.solicitud.estado == EstadoSolicitud.APROBADA
    assert resultado.solicitud.resuelta_por == "corredor_001"
    assert resultado.solicitud.resuelta_en is not None
    assert resultado.visita is not None
    assert resultado.visita.estado == EstadoVisita.APROBADA
    resuelta = repo.obtener_solicitud(solicitud_id)
    assert resuelta is not None
    assert resuelta.estado == EstadoSolicitud.APROBADA
    visita = _visita_en_db(db_path, visita_id)
    assert visita is not None
    assert visita["estado"] == "aprobada"
    assert repo.listar_solicitudes_pendientes() == []
    assert all(v.id != visita_id for v in repo.obtener_visitas_pendientes())

    with pytest.raises(SolicitudYaResuelta):
        resolver.ejecutar(solicitud_id, aprobada=True, aprobado_por="corredor_001")


def test_flujo_completo_agendar_y_rechazar(repo, db_path):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    solicitud_id = creada.id_solicitud_aprobacion
    visita_id = creada.visita.id

    resolver = ResolverAprobacion(repository=repo, approval=repo)
    resultado = resolver.ejecutar(
        solicitud_id, aprobada=False, aprobado_por="corredor_001"
    )
    assert resultado.solicitud.estado == EstadoSolicitud.RECHAZADA
    assert resultado.visita is not None
    assert resultado.visita.estado == EstadoVisita.RECHAZADA
    resuelta = repo.obtener_solicitud(solicitud_id)
    assert resuelta is not None
    assert resuelta.estado == EstadoSolicitud.RECHAZADA
    visita = _visita_en_db(db_path, visita_id)
    assert visita is not None
    assert visita["estado"] == "rechazada"


def test_agendar_visita_fecha_pasada_no_persiste(repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    with pytest.raises(FechaInvalida):
        agendar.ejecutar(
            "inmueble_001", "s1", datetime.now() - timedelta(days=1)
        )
    assert repo.contar_visitas() == 0


def test_resolver_visita_ya_resuelta(repo):
    agendar = AgendarVisita(repository=repo, approval=repo)
    creada = agendar.ejecutar("inmueble_001", "s1", FUTURO)
    repo.aprobar_visita(creada.visita.id, "corredor_001")
    with pytest.raises(VisitaYaAprobada):
        repo.aprobar_visita(creada.visita.id, "corredor_001")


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
    con.execute(
        "CREATE TABLE inmuebles ("
        "id TEXT PRIMARY KEY, direccion TEXT, ciudad TEXT, "
        "precio_alquiler_mensual REAL, expensas_mensuales REAL, "
        "impuesto_inmobiliario_anual REAL, comision_inmobiliaria_una_vez REAL, "
        "disponible INTEGER)"
    )
    con.execute(
        "CREATE TABLE contratos ("
        "id TEXT PRIMARY KEY, inquilino_id TEXT, inmueble_id TEXT, "
        "fecha_inicio TEXT, fecha_fin TEXT, deposito_en_garantia REAL, "
        "alquiler_mensual REAL, expensas_a_cargo_del_inquilino INTEGER, "
        "path_documento TEXT, pagina_firma INTEGER)"
    )
    con.commit()
    con.close()

    repo = SqliteRepository(str(ruta))
    solicitud_id = repo.solicitar_aprobacion(
        AccionAprobacion.AGENDAR_VISITA, {"visita_id": "v1"}
    )
    resuelta = repo.resolver_solicitud(solicitud_id, True, "corredor_001")
    assert resuelta.estado == EstadoSolicitud.APROBADA
    assert resuelta.resuelta_por == "corredor_001"
    assert resuelta.resuelta_en is not None

    con = sqlite3.connect(ruta)
    columnas_solicitudes = {
        fila[1]
        for fila in con.execute("PRAGMA table_info(solicitudes_aprobacion)")
    }
    columnas_inmuebles = {
        fila[1] for fila in con.execute("PRAGMA table_info(inmuebles)")
    }
    columnas_contratos = {
        fila[1] for fila in con.execute("PRAGMA table_info(contratos)")
    }
    con.close()
    assert {"resuelta_por", "resuelta_en"} <= columnas_solicitudes
    assert "expensas_habituales_mensuales" in columnas_inmuebles
    assert "comision_a_cargo_del_inquilino" in columnas_contratos
