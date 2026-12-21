"""Crea y puebla la base SQLite con los datos semilla (idempotente).

Uso: python scripts/seed_db.py
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from dotenv import load_dotenv

from asesor_alquileres.adapters.outbound.seed_data import (
    ruta_db_por_defecto,
    sembrar,
)


def main() -> None:
    load_dotenv(RAIZ / ".env")
    db_path = ruta_db_por_defecto()
    sembrar(db_path, force=True)
    print(f"Base de datos semilla lista en {db_path}")


if __name__ == "__main__":
    main()
