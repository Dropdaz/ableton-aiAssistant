# Datos

Registro de cada dataset usado: origen, licencia, filtros aplicados y estadísticas.
Los archivos (MIDI en bruto y tokenizados) **no se suben a Git**: viven en `data/raw/`, `data/processed/` y en Google Drive.

## Datasets

| Nombre | URL | Licencia | Uso permitido | Tamaño | Estado |
|---|---|---|---|---|---|
| Groove MIDI Dataset (GMD) | https://magenta.tensorflow.org/datasets/groove | CC BY 4.0 (Google LLC) | Sí, con atribución | 1.150 MIDI, ~22.000 compases | Candidato principal (no descargado) |
| Off the Beaten Track (subconjunto Techno) | https://arxiv.org/abs/1804.09808 | **Sin verificar** | ? | 484 patrones techno | Revisar licencia y disponibilidad |
| WaivOps EDM-TECH (Patchbanks) | https://zenodo.org/records/17584890 | CC BY 4.0 | Sí, con atribución | 11.270 loops | **Solo audio WAV + JSON**, sin MIDI: descartado por ahora |
| Tegridy MIDI Dataset | https://github.com/asigalov61/Tegridy-MIDI-Dataset | CC BY-NC-SA | Solo no comercial | — | Descartado por ahora |
| Patrones sintéticos propios | (generados por reglas) | Propios | Sí | Ilimitado | Por diseñar en fase 1 |

Notas:
- GMD es batería tocada por humanos (rock, funk, latin, jazz...), **no techno**, pero conserva velocity y micro-timing reales: útil para aprender *groove* (hard groove) y como preentrenamiento.
- No existe (o no se ha encontrado) un dataset MIDI de techno grande, abierto y etiquetado. El techno se cubrirá con patrones sintéticos y, si su licencia lo permite, con el subconjunto de Off the Beaten Track.

## Filtros aplicados

_(pendiente)_

## Scripts

- `download.py` — descarga reproducible.
- `tokenize_midi.py` — limpieza, filtrado y tokenización con MidiTok. (No se llama `tokenize.py` para no chocar con el módulo `tokenize` de la biblioteca estándar.)
