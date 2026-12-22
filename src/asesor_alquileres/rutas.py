"""Rutas por defecto del proyecto (independientes del composition root).

En Docker el paquete se instala en `site-packages`, por lo que `parents[2]` no es
la raíz de la app. `PROYECTO_DIR`, `DATOS_DIR` o el directorio de trabajo `/app`
resuelven los datos sin depender de dónde quedó instalado el módulo.
"""

import os
from pathlib import Path


def _detectar_raiz_proyecto() -> Path:
    env = os.getenv("PROYECTO_DIR")
    if env:
        return Path(env)
    candidato = Path(__file__).resolve().parents[2]
    if (candidato / "pyproject.toml").exists() or (candidato / "data").exists():
        return candidato
    cwd = Path.cwd()
    if (cwd / "data").exists() or (cwd / "scripts").exists():
        return cwd
    return candidato


RAIZ_PROYECTO = _detectar_raiz_proyecto()


def ruta_datos_por_defecto() -> Path:
    """Directorio de datos (`data/`): DATOS_DIR si está definida."""
    env = os.getenv("DATOS_DIR")
    if env:
        return Path(env)
    return RAIZ_PROYECTO / "data"


def ruta_db_por_defecto() -> str:
    """Ruta de la base SQLite por defecto (DB_PATH o DATOS_DIR/datos.db)."""
    return os.getenv("DB_PATH") or str(ruta_datos_por_defecto() / "datos.db")


def ruta_indice_por_defecto() -> str:
    """Directorio del índice híbrido (INDEX_DIR o DATOS_DIR/index)."""
    return os.getenv("INDEX_DIR") or str(ruta_datos_por_defecto() / "index")


def ruta_trazas_por_defecto() -> str:
    """Archivo JSONL de trazas locales (TRAZAS_PATH o DATOS_DIR/trazas.jsonl)."""
    return os.getenv("TRAZAS_PATH") or str(ruta_datos_por_defecto() / "trazas.jsonl")


def ruta_checkpoints_por_defecto() -> str:
    """Base SQLite de checkpoints LangGraph (CHECKPOINTS_PATH o DATOS_DIR/checkpoints.db)."""
    return os.getenv("CHECKPOINTS_PATH") or str(
        ruta_datos_por_defecto() / "checkpoints.db"
    )
