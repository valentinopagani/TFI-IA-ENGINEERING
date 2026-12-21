"""Datos semilla de SQLite (10 inmuebles, 5 contratos y 3 visitas de ejemplo).

`scripts/seed_db.py` y el arranque de la API usan estas funciones; es idempotente.
"""

import os
import sqlite3
from datetime import date, datetime

INMUEBLES = [
    ("inmueble_001", "Av. Corrientes 1234", "CABA", 250000, 45000, 360000, 180000, 1),
    ("inmueble_002", "Calle Falsa 123", "La Plata", 180000, 30000, 240000, 120000, 1),
    ("inmueble_003", "San Martín 456", "Rosario", 220000, 40000, 300000, 150000, 1),
    ("inmueble_004", "Belgrano 789", "Córdoba", 200000, 35000, 280000, 140000, 1),
    ("inmueble_005", "Rivadavia 1010", "Mendoza", 170000, 28000, 220000, 110000, 0),
    ("inmueble_006", "9 de Julio 2020", "CABA", 320000, 60000, 420000, 240000, 1),
    ("inmueble_007", "Córdoba 555", "CABA", 280000, 50000, 380000, 210000, 1),
    ("inmueble_008", "Mitre 300", "La Plata", 190000, 32000, 260000, 130000, 1),
    ("inmueble_009", "San Luis 777", "Rosario", 210000, 38000, 290000, 160000, 1),
    ("inmueble_010", "Lavalle 999", "Córdoba", 160000, 25000, 200000, 100000, 1),
]

CONTRATOS = [
    ("contrato_001", "inquilino_001", "inmueble_001", date(2025, 1, 1), date(2027, 1, 1), 250000, 250000, True, "contratos/contrato_inquilino_001.pdf", 12),
    ("contrato_002", "inquilino_002", "inmueble_002", date(2024, 6, 1), date(2027, 6, 1), 180000, 180000, True, "contratos/contrato_inquilino_002.pdf", 8),
    ("contrato_003", "inquilino_003", "inmueble_003", date(2025, 3, 1), date(2028, 3, 1), 220000, 220000, False, "contratos/contrato_inquilino_003.pdf", 15),
    ("contrato_004", "inquilino_004", "inmueble_004", date(2024, 9, 1), date(2027, 9, 1), 200000, 200000, True, "contratos/contrato_inquilino_004.pdf", 10),
    ("contrato_005", "inquilino_005", "inmueble_005", date(2025, 1, 15), date(2028, 1, 15), 170000, 170000, False, "contratos/contrato_inquilino_005.pdf", 6),
]

VISITAS = [
    ("visita_001", "inmueble_001", "solicitante_001", "2025-02-10T10:00:00", "pendiente_aprobacion", None),
    ("visita_002", "inmueble_002", "solicitante_002", "2025-02-12T14:00:00", "aprobada", "corredor_001"),
    ("visita_003", "inmueble_003", "solicitante_003", "2025-02-15T11:00:00", "rechazada", None),
]


def ruta_db_por_defecto() -> str:
    """Raíz del proyecto (…/data/datos.db) salvo que DB_PATH esté definido."""
    env = os.getenv("DB_PATH")
    if env:
        return env
    raiz = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    ))))
    return os.path.join(raiz, "data", "datos.db")


def sembrar(db_path: str, force: bool = False) -> bool:
    """Crea las tablas y carga los datos semilla si la base está vacía.

    Devuelve True si insertó datos. No borra el archivo (seguro con procesos abiertos).
    """
    from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository

    repo = SqliteRepository(db_path)  # garantiza tablas y migraciones
    if not force and repo.contar_inmuebles() > 0:
        return False

    con = sqlite3.connect(db_path)
    try:
        for m in INMUEBLES:
            con.execute(
                "INSERT OR REPLACE INTO inmuebles VALUES (?, ?, ?, ?, ?, ?, ?, ?)", m
            )
        for c in CONTRATOS:
            con.execute(
                "INSERT OR REPLACE INTO contratos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c[0], c[1], c[2], c[3].isoformat(), c[4].isoformat(),
                    c[5], c[6], int(c[7]), c[8], c[9],
                ),
            )
        for v in VISITAS:
            con.execute(
                "INSERT OR REPLACE INTO visitas "
                "(id, inmueble_id, solicitante_id, fecha_propuesta, estado, aprobada_por, creado_en) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (*v, datetime.now().isoformat()),
            )
        con.commit()
    finally:
        con.close()
    return True


def sembrar_si_vacia(db_path: str) -> bool:
    return sembrar(db_path, force=False)
