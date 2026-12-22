"""Importa los datos estructurados versionados en `.txt` hacia SQLite.

Fuentes únicas (versionadas en git):
- `data/estructurado/catalogo_inmuebles.txt` (bloques `[[inmueble]]` clave: valor).
- `data/documentos/contratos/*.txt`: cabecera clave: valor previa a `[[Pagina 1]]`.

SQLite es un derivado reconstruible: el importador sincroniza inmuebles y
contratos (upsert + eliminación de IDs que ya no están en las fuentes) sin tocar
`visitas` ni `solicitudes_aprobacion`.
"""

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.rutas import ruta_datos_por_defecto

MARCA_INMUEBLE = "[[inmueble]]"
MARCA_PAGINA = "[[Pagina"

CAMPOS_INMUEBLE = (
    "id",
    "direccion",
    "ciudad",
    "precio_alquiler_mensual",
    "expensas_habituales_mensuales",
    "impuesto_inmobiliario_anual",
    "comision_inmobiliaria_una_vez",
    "disponible",
)
CAMPOS_CONTRATO = (
    "id",
    "inquilino_id",
    "inmueble_id",
    "fecha_inicio",
    "fecha_fin",
    "deposito_en_garantia",
    "alquiler_mensual",
    "expensas_a_cargo_del_inquilino",
    "comision_a_cargo_del_inquilino",
    "path_documento",
    "pagina_firma",
)


def _parsear_bool(valor: str, campo: str, origen: str) -> bool:
    normalizado = valor.strip().lower()
    if normalizado in {"true", "1", "si", "sí", "yes"}:
        return True
    if normalizado in {"false", "0", "no"}:
        return False
    raise ValueError(f"Valor booleano inválido para {campo} en {origen}: {valor!r}")


def _parsear_monto(valor: str, campo: str, origen: str) -> float:
    limpio = valor.strip().replace("$", "").replace(" ", "")
    try:
        return float(limpio)
    except ValueError as exc:
        raise ValueError(
            f"Monto inválido para {campo} en {origen}: {valor!r}"
        ) from exc


def _parsear_entero(valor: str, campo: str, origen: str) -> int:
    try:
        return int(valor.strip())
    except ValueError as exc:
        raise ValueError(
            f"Entero inválido para {campo} en {origen}: {valor!r}"
        ) from exc


def _parsear_fecha(valor: str, campo: str, origen: str) -> date:
    try:
        return date.fromisoformat(valor.strip())
    except ValueError as exc:
        raise ValueError(
            f"Fecha ISO inválida (YYYY-MM-DD) para {campo} en {origen}: {valor!r}"
        ) from exc


def _leer_pares(clave_valor: Iterable[str], origen: str) -> dict[str, str]:
    datos: dict[str, str] = {}
    for linea_cruda in clave_valor:
        linea = linea_cruda.strip()
        if not linea or linea.startswith("#"):
            continue
        if ":" not in linea:
            raise ValueError(f"Línea sin formato 'clave: valor' en {origen}: {linea!r}")
        clave, valor = linea.split(":", 1)
        clave = clave.strip()
        if not clave:
            raise ValueError(f"Clave vacía en {origen}: {linea!r}")
        datos[clave] = valor.strip()
    return datos


def _validar_campos(
    datos: dict[str, str], campos: tuple[str, ...], origen: str
) -> dict[str, str]:
    faltantes = [campo for campo in campos if not datos.get(campo)]
    if faltantes:
        raise ValueError(
            f"Faltan campos obligatorios en {origen}: {', '.join(faltantes)}"
        )
    return {campo: datos[campo] for campo in campos}


def leer_catalogo_inmuebles(ruta: Path) -> list[dict[str, Any]]:
    """Parsea `catalogo_inmuebles.txt` y devuelve una lista de inmuebles tipados."""
    texto = ruta.read_text(encoding="utf-8")
    bloques: list[list[str]] = []
    actual: list[str] | None = None
    for linea in texto.splitlines():
        if linea.strip() == MARCA_INMUEBLE:
            if actual is not None:
                bloques.append(actual)
            actual = []
        elif actual is not None:
            actual.append(linea)
    if actual is not None:
        bloques.append(actual)
    if not bloques:
        raise ValueError(f"No se encontraron bloques {MARCA_INMUEBLE} en {ruta}")

    inmuebles: list[dict[str, Any]] = []
    vistos: set[str] = set()
    for indice, bloque in enumerate(bloques, 1):
        origen = f"{ruta} (bloque {indice})"
        datos = _validar_campos(
            _leer_pares(bloque, origen), CAMPOS_INMUEBLE, origen
        )
        inmueble_id = datos["id"]
        if inmueble_id in vistos:
            raise ValueError(f"ID de inmueble duplicado en {ruta}: {inmueble_id}")
        vistos.add(inmueble_id)
        inmuebles.append(
            {
                "id": inmueble_id,
                "direccion": datos["direccion"],
                "ciudad": datos["ciudad"],
                "precio_alquiler_mensual": _parsear_monto(
                    datos["precio_alquiler_mensual"],
                    "precio_alquiler_mensual",
                    origen,
                ),
                "expensas_habituales_mensuales": _parsear_monto(
                    datos["expensas_habituales_mensuales"],
                    "expensas_habituales_mensuales",
                    origen,
                ),
                "impuesto_inmobiliario_anual": _parsear_monto(
                    datos["impuesto_inmobiliario_anual"],
                    "impuesto_inmobiliario_anual",
                    origen,
                ),
                "comision_inmobiliaria_una_vez": _parsear_monto(
                    datos["comision_inmobiliaria_una_vez"],
                    "comision_inmobiliaria_una_vez",
                    origen,
                ),
                "disponible": _parsear_bool(
                    datos["disponible"], "disponible", origen
                ),
            }
        )
    return inmuebles


def _leer_cabecera_contrato(ruta: Path) -> dict[str, str]:
    """Devuelve los pares clave: valor anteriores a la primera marca `[[Pagina`."""
    cabecera: list[str] = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip().startswith(MARCA_PAGINA):
            break
        cabecera.append(linea)
    return _leer_pares(cabecera, str(ruta))


def leer_contratos(directorio: Path) -> list[dict[str, Any]]:
    """Parsea las cabeceras de `contratos/*.txt` y devuelve contratos tipados."""
    if not directorio.is_dir():
        raise ValueError(f"No existe el directorio de contratos: {directorio}")
    rutas = sorted(directorio.glob("*.txt"))
    if not rutas:
        raise ValueError(f"No se encontraron contratos .txt en {directorio}")

    contratos: list[dict[str, Any]] = []
    vistos: set[str] = set()
    for ruta in rutas:
        origen = str(ruta)
        datos = _validar_campos(
            _leer_cabecera_contrato(ruta), CAMPOS_CONTRATO, origen
        )
        contrato_id = datos["id"]
        if contrato_id in vistos:
            raise ValueError(f"ID de contrato duplicado en {directorio}: {contrato_id}")
        vistos.add(contrato_id)
        contratos.append(
            {
                "id": contrato_id,
                "inquilino_id": datos["inquilino_id"],
                "inmueble_id": datos["inmueble_id"],
                "fecha_inicio": _parsear_fecha(
                    datos["fecha_inicio"], "fecha_inicio", origen
                ),
                "fecha_fin": _parsear_fecha(datos["fecha_fin"], "fecha_fin", origen),
                "deposito_en_garantia": _parsear_monto(
                    datos["deposito_en_garantia"], "deposito_en_garantia", origen
                ),
                "alquiler_mensual": _parsear_monto(
                    datos["alquiler_mensual"], "alquiler_mensual", origen
                ),
                "expensas_a_cargo_del_inquilino": _parsear_bool(
                    datos["expensas_a_cargo_del_inquilino"],
                    "expensas_a_cargo_del_inquilino",
                    origen,
                ),
                "comision_a_cargo_del_inquilino": _parsear_bool(
                    datos["comision_a_cargo_del_inquilino"],
                    "comision_a_cargo_del_inquilino",
                    origen,
                ),
                "path_documento": datos["path_documento"],
                "pagina_firma": _parsear_entero(
                    datos["pagina_firma"], "pagina_firma", origen
                ),
            }
        )
    return contratos


def _eliminar_obsoletos(
    con: sqlite3.Connection, tabla: str, ids_vigentes: set[str]
) -> None:
    existentes = {fila[0] for fila in con.execute(f"SELECT id FROM {tabla}")}
    obsoletos = existentes - ids_vigentes
    for identificador in sorted(obsoletos):
        con.execute(f"DELETE FROM {tabla} WHERE id = ?", (identificador,))


def importar_datos(
    db_path: str, datos_dir: Path | str | None = None
) -> dict[str, int]:
    """Sincroniza SQLite con los `.txt` versionados (idempotente)."""
    datos = Path(datos_dir) if datos_dir is not None else ruta_datos_por_defecto()
    ruta_catalogo = datos / "estructurado" / "catalogo_inmuebles.txt"
    ruta_contratos = datos / "documentos" / "contratos"
    if not ruta_catalogo.is_file():
        raise FileNotFoundError(f"No existe el catálogo de inmuebles: {ruta_catalogo}")

    inmuebles = leer_catalogo_inmuebles(ruta_catalogo)
    contratos = leer_contratos(ruta_contratos)
    ids_inmuebles = {inmueble["id"] for inmueble in inmuebles}
    for contrato in contratos:
        if contrato["inmueble_id"] not in ids_inmuebles:
            raise ValueError(
                f"El contrato {contrato['id']} referencia un inmueble inexistente: "
                f"{contrato['inmueble_id']}"
            )

    # Garantiza tablas y migraciones antes de escribir.
    SqliteRepository(db_path)

    with closing(sqlite3.connect(db_path)) as con, con:
        for inmueble in inmuebles:
            con.execute(
                "INSERT INTO inmuebles ("
                "id, direccion, ciudad, precio_alquiler_mensual, "
                "expensas_habituales_mensuales, impuesto_inmobiliario_anual, "
                "comision_inmobiliaria_una_vez, disponible"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "direccion=excluded.direccion, ciudad=excluded.ciudad, "
                "precio_alquiler_mensual=excluded.precio_alquiler_mensual, "
                "expensas_habituales_mensuales=excluded.expensas_habituales_mensuales, "
                "impuesto_inmobiliario_anual=excluded.impuesto_inmobiliario_anual, "
                "comision_inmobiliaria_una_vez=excluded.comision_inmobiliaria_una_vez, "
                "disponible=excluded.disponible",
                (
                    inmueble["id"],
                    inmueble["direccion"],
                    inmueble["ciudad"],
                    inmueble["precio_alquiler_mensual"],
                    inmueble["expensas_habituales_mensuales"],
                    inmueble["impuesto_inmobiliario_anual"],
                    inmueble["comision_inmobiliaria_una_vez"],
                    int(inmueble["disponible"]),
                ),
            )
        for contrato in contratos:
            con.execute(
                "INSERT INTO contratos ("
                "id, inquilino_id, inmueble_id, fecha_inicio, fecha_fin, "
                "deposito_en_garantia, alquiler_mensual, "
                "expensas_a_cargo_del_inquilino, comision_a_cargo_del_inquilino, "
                "path_documento, pagina_firma"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "inquilino_id=excluded.inquilino_id, inmueble_id=excluded.inmueble_id, "
                "fecha_inicio=excluded.fecha_inicio, fecha_fin=excluded.fecha_fin, "
                "deposito_en_garantia=excluded.deposito_en_garantia, "
                "alquiler_mensual=excluded.alquiler_mensual, "
                "expensas_a_cargo_del_inquilino=excluded.expensas_a_cargo_del_inquilino, "
                "comision_a_cargo_del_inquilino=excluded.comision_a_cargo_del_inquilino, "
                "path_documento=excluded.path_documento, "
                "pagina_firma=excluded.pagina_firma",
                (
                    contrato["id"],
                    contrato["inquilino_id"],
                    contrato["inmueble_id"],
                    contrato["fecha_inicio"].isoformat(),
                    contrato["fecha_fin"].isoformat(),
                    contrato["deposito_en_garantia"],
                    contrato["alquiler_mensual"],
                    int(contrato["expensas_a_cargo_del_inquilino"]),
                    int(contrato["comision_a_cargo_del_inquilino"]),
                    contrato["path_documento"],
                    contrato["pagina_firma"],
                ),
            )
        _eliminar_obsoletos(con, "inmuebles", ids_inmuebles)
        _eliminar_obsoletos(con, "contratos", {c["id"] for c in contratos})

    return {"inmuebles": len(inmuebles), "contratos": len(contratos)}


def importar_si_vacio(
    db_path: str, datos_dir: Path | str | None = None
) -> bool:
    """Importa los `.txt` solo si faltan inmuebles o contratos. Devuelve si importó."""
    repo = SqliteRepository(db_path)
    if repo.contar_inmuebles() > 0 and repo.contar_contratos() > 0:
        return False
    importar_datos(db_path, datos_dir)
    return True
