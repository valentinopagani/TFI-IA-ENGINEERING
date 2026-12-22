"""Reconstruye la base SQLite desde los datos versionados en `.txt` (idempotente).

Uso: python scripts/importar_datos.py
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from dotenv import load_dotenv

from asesor_alquileres.adapters.outbound.importador_txt import importar_datos
from asesor_alquileres.rutas import ruta_datos_por_defecto, ruta_db_por_defecto


def main() -> None:
    load_dotenv(RAIZ / ".env")
    db_path = ruta_db_por_defecto()
    resumen = importar_datos(db_path, ruta_datos_por_defecto())
    print(
        f"SQLite sincronizada en {db_path}: "
        f"{resumen['inmuebles']} inmuebles, {resumen['contratos']} contratos"
    )


if __name__ == "__main__":
    main()
