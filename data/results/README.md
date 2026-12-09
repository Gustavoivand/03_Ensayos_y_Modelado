# Índice de resultados publicados

Solo se publican las corridas citadas en el plan de tesis; el resto de `data/results/` (pruebas de humo, verificaciones intermedias y registros `.log`) queda excluido por `.gitignore`. Todas las cifras son **preliminares**.

## Banco 2D con oráculo (Anexo A)

| Carpeta | Contenido |
|---|---|
| `geometria_gradient_v2_run/oracle/` | Oráculo exhaustivo: para cada pórtico A–D, los 625 diseños con su masa, ductilidad global μ, cortante máximo, criterio de término, censura y tiempo del *pushover* (`<pórtico>/<índice>.json`) y un resumen por pórtico (`<pórtico>.json`). Lo consultan todas las campañas 2D. |
| `geometria_gradient_v2_run/analysis*/` | Campaña de gradiente geométrico sobre el mismo banco (informe `Geometria_Gradiente_Primer_Grupo_A.md`): frentes de referencia, corridas y comparaciones pareadas. |
| `geometria_gradient_v2_run/*.json` | Identidad y verificación del cálculo del oráculo. |

## Campañas preliminares (Anexo B)

| Carpeta | Sección del plan | Archivos principales |
|---|---|---|
| `planar_oracle_suite_20261125/` | B.1 Primera campaña en el banco 2D | `summary.txt`, `summary.json`, `config_used.json`, trayectorias por pórtico y semilla |
| `window_ablation_2d_20261125/` | B.2 Ablación prerregistrada (commit `0f8cfe0`) | `summary.txt`, `summary.json`, `posthoc_fixed25_vs_chvei.json`, `provenance.json` |
| `confirm_fixed25_2d_20261125/` | B.3 Confirmación prerregistrada (commit `9242005`) | `summary.txt`, `summary.json`, `provenance.json` |
| `loka_suite_20261123/` | B.4 Suite BNH/SRN | `runs*.csv`, `summary*.json`, curvas de HV |
| `loka_suite_20261124_piso/` | B.4 Suite BNH/SRN, variante con piso | `paired_coverage_floor.txt`, `summary*.json` |

Las trayectorias se guardan como `<pórtico>/<semilla>/<método>.json`; cada archivo registra los diseños consultados por cada método en el orden de consulta.

## Ensayos exploratorios previos (Anexo B.5)

| Carpeta | Estudio |
|---|---|
| `orejon_hipotesis_n5_B10_s20261031/` | Exploración en los edificios 3D de Orejón ($n_0=5$, $B=10$) |
| `ensayo_02_portico_3pisos_deriva03_s20261101/` | Ensayo 02: pórtico 3D piloto, deriva 0,03 |
| `ensayo_03_portico_3pisos_deriva007_B50_s20261101/` | Ensayo 03: deriva 0,007, $B=50$ |
| `campana_007_B50_10semillas_multiseed/` | Campaña con deriva 0,007, $B=50$ y 10 semillas |
| `planar_20261102_B50_vm/` | Campaña en pórtico plano con referencia común |
| `orejon_censoring_pilot_20261107/` | Piloto de censura del *pushover* 3D |

Cada estudio tiene su informe en `informes/`.
