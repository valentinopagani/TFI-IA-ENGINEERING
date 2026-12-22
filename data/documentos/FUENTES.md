# Fuentes del corpus normativo y documental

Corpus vigente a diciembre de 2026. Los textos `.txt` de `data/documentos/` son la fuente
versionada que consumen el indexador RAG y el importador de datos estructurados.

## Normativa

- **Código Civil y Comercial de la Nación (Ley 26.994), Libro III, Título IV, Capítulo 4
  "Locación" (arts. 1187 a 1226), texto vigente 2026.** Se extrajo del texto actualizado
  de InfoLEG (`https://servicios.infoleg.gob.ar/infolegInternet/anexos/235000-239999/235975/texact.htm`),
  que incorpora las modificaciones del DNU 70/2023 (B.O. 21/12/2023) y la incorporación
  del art. 1222 por Ley 27.831 (B.O. 14/12/2026). Se quitaron las notas editoriales de
  sanción para dejar únicamente el texto articulado vigente. Se omitieron los arts. 1202,
  1204, 1204 bis y 1221 bis por estar derogados.
- **Ley 27.737 (B.O. 17/10/2023).** Texto oficial de InfoLEG
  (`https://servicios.infoleg.gob.ar/infolegInternet/anexos/390000-394999/391456/norma.htm`).
  Se incluye el art. 3 (modificación del art. 1201 del CCyC, vigente) y una nota de
  vigencia: los arts. 1, 2 y 4 de la ley fueron desplazados por el DNU 70/2023 al
  sustituirse los arts. 1198, 1199 y 1221 del CCyC, y la Ley 27.551 fue derogada por el
  art. 249 del DNU 70/2023.
- **DNU 70/2023 (B.O. 21/12/2023), arts. 255 a 263.** Fuente oficial:
  `https://servicios.infoleg.gob.ar/infolegInternet/anexos/395000-399999/395521/norma.htm`.
  Se usa como referencia de las sustituciones y derogaciones indicadas en la nota de
  vigencia; no se incorpora como documento separado para no duplicar el articulado.

## Documentos operativos y modelo

- `guia_inquilino.txt`, `glosario_clausulas.txt`, `reglamento_expensas.txt` y
  `contrato_modelo.txt` son documentos internos de referencia redactados para el
  asistente y alineados con el CCyC vigente 2026.
- `contratos/contrato_001.txt` a `contrato_005.txt` son contratos de locación de ejemplo
  con su ficha estructurada en la cabecera (previa a la primera marca `[[Pagina 1]]`).
  El importador lee esa ficha para reconstruir SQLite; el indexador indexa las páginas
  del contrato.
- `data/estructurado/catalogo_inmuebles.txt` contiene el catálogo de inmuebles con
  formato clave-valor, fuente única de la tabla `inmuebles`.

## Regeneración

```bash
python scripts/importar_datos.py   # reconstruye inmuebles y contratos en SQLite
python scripts/indexar.py          # reconstruye el índice FAISS + BM25
```
