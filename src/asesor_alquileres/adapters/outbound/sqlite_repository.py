"""Adaptador de repositorio y aprobaciones sobre SQLite.

Thread-safe: abre una conexión corta por operación (contextmanager), de modo que
puede usarse desde el threadpool de FastAPI, MCP o scripts sin compartir estados.
"""

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any
from uuid import uuid4

from asesor_alquileres.application.ports.approval_port import ApprovalPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.domain.models import (
    AccionAprobacion,
    Contrato,
    EstadoSolicitud,
    EstadoVisita,
    Inmueble,
    SolicitudAprobacion,
    Visita,
)
from asesor_alquileres.domain.reglas import (
    validar_solicitud_pendiente,
    validar_visita_pendiente,
)


class SqliteRepository(RepositoryPort, ApprovalPort):
    def __init__(self, db_path: str = "data/datos.db"):
        self.db_path = db_path
        directorio = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(directorio, exist_ok=True)
        self._crear_tablas()

    @contextmanager
    def _conexion(self) -> Iterator[sqlite3.Connection]:
        """Conexión nueva por operación; commit si todo va bien, rollback si hay error."""
        con = sqlite3.connect(self.db_path, timeout=15)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _crear_tablas(self) -> None:
        with self._conexion() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS inmuebles (
                    id TEXT PRIMARY KEY,
                    direccion TEXT,
                    ciudad TEXT,
                    precio_alquiler_mensual REAL,
                    expensas_habituales_mensuales REAL,
                    impuesto_inmobiliario_anual REAL,
                    comision_inmobiliaria_una_vez REAL,
                    disponible INTEGER
                );
                CREATE TABLE IF NOT EXISTS contratos (
                    id TEXT PRIMARY KEY,
                    inquilino_id TEXT,
                    inmueble_id TEXT,
                    fecha_inicio TEXT,
                    fecha_fin TEXT,
                    deposito_en_garantia REAL,
                    alquiler_mensual REAL,
                    expensas_a_cargo_del_inquilino INTEGER,
                    comision_a_cargo_del_inquilino INTEGER,
                    path_documento TEXT,
                    pagina_firma INTEGER
                );
                CREATE TABLE IF NOT EXISTS visitas (
                    id TEXT PRIMARY KEY,
                    inmueble_id TEXT,
                    solicitante_id TEXT,
                    fecha_propuesta TEXT,
                    estado TEXT,
                    aprobada_por TEXT,
                    creado_en TEXT
                );
                CREATE TABLE IF NOT EXISTS solicitudes_aprobacion (
                    id TEXT PRIMARY KEY,
                    accion TEXT,
                    contexto TEXT,
                    estado TEXT,
                    creado_en TEXT,
                    resuelta_por TEXT,
                    resuelta_en TEXT
                );
                """
            )
            self._migrar_esquema(con)

    def _migrar_esquema(self, con: sqlite3.Connection) -> None:
        """Migración liviana para bases creadas con versiones anteriores del esquema."""
        columnas_inmuebles = {
            fila["name"]
            for fila in con.execute("PRAGMA table_info(inmuebles)").fetchall()
        }
        if (
            "expensas_mensuales" in columnas_inmuebles
            and "expensas_habituales_mensuales" not in columnas_inmuebles
        ):
            con.execute(
                "ALTER TABLE inmuebles RENAME COLUMN expensas_mensuales "
                "TO expensas_habituales_mensuales"
            )

        columnas_contratos = {
            fila["name"]
            for fila in con.execute("PRAGMA table_info(contratos)").fetchall()
        }
        if "comision_a_cargo_del_inquilino" not in columnas_contratos:
            con.execute(
                "ALTER TABLE contratos ADD COLUMN comision_a_cargo_del_inquilino "
                "INTEGER NOT NULL DEFAULT 0"
            )

        columnas_solicitudes = {
            fila["name"]
            for fila in con.execute(
                "PRAGMA table_info(solicitudes_aprobacion)"
            ).fetchall()
        }
        for columna in ("resuelta_por", "resuelta_en"):
            if columna not in columnas_solicitudes:
                con.execute(
                    f"ALTER TABLE solicitudes_aprobacion ADD COLUMN {columna} TEXT"
                )

    # --- RepositoryPort ---

    def obtener_inmueble(self, inmueble_id: str) -> Inmueble | None:
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM inmuebles WHERE id = ?", (inmueble_id,)
            ).fetchone()
        if not fila:
            return None
        return Inmueble(
            id=fila["id"],
            direccion=fila["direccion"],
            ciudad=fila["ciudad"],
            precio_alquiler_mensual=fila["precio_alquiler_mensual"],
            expensas_habituales_mensuales=fila["expensas_habituales_mensuales"],
            impuesto_inmobiliario_anual=fila["impuesto_inmobiliario_anual"],
            comision_inmobiliaria_una_vez=fila["comision_inmobiliaria_una_vez"],
            disponible=bool(fila["disponible"]),
        )

    def _fila_a_contrato(self, fila: sqlite3.Row) -> Contrato:
        return Contrato(
            id=fila["id"],
            inquilino_id=fila["inquilino_id"],
            inmueble_id=fila["inmueble_id"],
            fecha_inicio=date.fromisoformat(fila["fecha_inicio"]),
            fecha_fin=date.fromisoformat(fila["fecha_fin"]),
            deposito_en_garantia=fila["deposito_en_garantia"],
            alquiler_mensual=fila["alquiler_mensual"],
            expensas_a_cargo_del_inquilino=bool(fila["expensas_a_cargo_del_inquilino"]),
            comision_a_cargo_del_inquilino=bool(
                fila["comision_a_cargo_del_inquilino"]
            ),
            path_documento=fila["path_documento"],
            pagina_firma=fila["pagina_firma"],
        )

    def obtener_contrato(self, contrato_id: str) -> Contrato | None:
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM contratos WHERE id = ?", (contrato_id,)
            ).fetchone()
        return self._fila_a_contrato(fila) if fila else None

    def obtener_contrato_por_inmueble(self, inmueble_id: str) -> Contrato | None:
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM contratos WHERE inmueble_id = ? "
                "ORDER BY fecha_inicio DESC, id LIMIT 1",
                (inmueble_id,),
            ).fetchone()
        return self._fila_a_contrato(fila) if fila else None

    def _fila_a_visita(self, fila: sqlite3.Row) -> Visita:
        return Visita(
            id=fila["id"],
            inmueble_id=fila["inmueble_id"],
            solicitante_id=fila["solicitante_id"],
            fecha_propuesta=datetime.fromisoformat(fila["fecha_propuesta"]),
            estado=EstadoVisita(fila["estado"]),
            aprobada_por=fila["aprobada_por"],
        )

    def guardar_visita(self, visita: Visita) -> Visita:
        with self._conexion() as con:
            con.execute(
                "INSERT INTO visitas "
                "(id, inmueble_id, solicitante_id, fecha_propuesta, estado, aprobada_por, "
                "creado_en) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    visita.id,
                    visita.inmueble_id,
                    visita.solicitante_id,
                    visita.fecha_propuesta.isoformat(),
                    visita.estado.value,
                    visita.aprobada_por,
                    datetime.now().isoformat(),
                ),
            )
        return visita

    def obtener_visitas_pendientes(self) -> list[Visita]:
        with self._conexion() as con:
            filas = con.execute(
                "SELECT * FROM visitas WHERE estado = ? ORDER BY fecha_propuesta",
                (EstadoVisita.PENDIENTE_APROBACION.value,),
            ).fetchall()
        return [self._fila_a_visita(fila) for fila in filas]

    def _resolver_visita(
        self, visita_id: str, nuevo_estado: EstadoVisita, aprobado_por: str
    ) -> Visita:
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM visitas WHERE id = ?", (visita_id,)
            ).fetchone()
            validar_visita_pendiente(visita_id, fila["estado"] if fila else None)
            con.execute(
                "UPDATE visitas SET estado = ?, aprobada_por = ? WHERE id = ?",
                (nuevo_estado.value, aprobado_por, visita_id),
            )
            actualizada = con.execute(
                "SELECT * FROM visitas WHERE id = ?", (visita_id,)
            ).fetchone()
        return self._fila_a_visita(actualizada)

    def aprobar_visita(self, visita_id: str, aprobado_por: str) -> Visita:
        return self._resolver_visita(visita_id, EstadoVisita.APROBADA, aprobado_por)

    def rechazar_visita(self, visita_id: str, aprobado_por: str) -> Visita:
        return self._resolver_visita(visita_id, EstadoVisita.RECHAZADA, aprobado_por)

    # --- ApprovalPort ---

    def solicitar_aprobacion(
        self, accion: AccionAprobacion, contexto: dict[str, Any]
    ) -> str:
        solicitud_id = str(uuid4())
        with self._conexion() as con:
            con.execute(
                "INSERT INTO solicitudes_aprobacion "
                "(id, accion, contexto, estado, creado_en, resuelta_por, resuelta_en) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    solicitud_id,
                    accion.value if isinstance(accion, AccionAprobacion) else accion,
                    json.dumps(contexto, ensure_ascii=False, default=str),
                    EstadoSolicitud.PENDIENTE.value,
                    datetime.now().isoformat(),
                    None,
                    None,
                ),
            )
        return solicitud_id

    def _fila_a_solicitud(self, fila: sqlite3.Row) -> SolicitudAprobacion:
        return SolicitudAprobacion(
            id=fila["id"],
            accion=AccionAprobacion(fila["accion"]),
            contexto=json.loads(fila["contexto"]) if fila["contexto"] else {},
            estado=EstadoSolicitud(fila["estado"]),
            creado_en=datetime.fromisoformat(fila["creado_en"]),
            resuelta_por=fila["resuelta_por"],
            resuelta_en=(
                datetime.fromisoformat(fila["resuelta_en"])
                if fila["resuelta_en"]
                else None
            ),
        )

    def obtener_solicitud(self, id_solicitud: str) -> SolicitudAprobacion | None:
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM solicitudes_aprobacion WHERE id = ?", (id_solicitud,)
            ).fetchone()
        return self._fila_a_solicitud(fila) if fila else None

    def resolver_solicitud(
        self, id_solicitud: str, aprobada: bool, resuelto_por: str
    ) -> SolicitudAprobacion:
        nuevo_estado = (
            EstadoSolicitud.APROBADA if aprobada else EstadoSolicitud.RECHAZADA
        )
        ahora = datetime.now().isoformat()
        with self._conexion() as con:
            fila = con.execute(
                "SELECT * FROM solicitudes_aprobacion WHERE id = ?", (id_solicitud,)
            ).fetchone()
            validar_solicitud_pendiente(id_solicitud, fila["estado"] if fila else None)
            con.execute(
                "UPDATE solicitudes_aprobacion SET estado = ?, resuelta_por = ?, resuelta_en = ? "
                "WHERE id = ?",
                (nuevo_estado.value, resuelto_por, ahora, id_solicitud),
            )
            actualizada = con.execute(
                "SELECT * FROM solicitudes_aprobacion WHERE id = ?", (id_solicitud,)
            ).fetchone()
        return self._fila_a_solicitud(actualizada)

    def listar_solicitudes_pendientes(self) -> list[SolicitudAprobacion]:
        with self._conexion() as con:
            filas = con.execute(
                "SELECT * FROM solicitudes_aprobacion WHERE estado = ? ORDER BY creado_en",
                (EstadoSolicitud.PENDIENTE.value,),
            ).fetchall()
        return [self._fila_a_solicitud(fila) for fila in filas]

    # --- utilidades internas (no forman parte de los puertos) ---

    def contar_inmuebles(self) -> int:
        with self._conexion() as con:
            return int(con.execute("SELECT COUNT(*) FROM inmuebles").fetchone()[0])

    def contar_contratos(self) -> int:
        with self._conexion() as con:
            return int(con.execute("SELECT COUNT(*) FROM contratos").fetchone()[0])

    def contar_visitas(self) -> int:
        with self._conexion() as con:
            return int(con.execute("SELECT COUNT(*) FROM visitas").fetchone()[0])
