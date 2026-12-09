# Entrenamiento activo de modelo sustituto por geometría del frente de Pareto

Código, datos e informes de los **ensayos preliminares** del plan de tesis *Entrenamiento activo de modelo sustituto por geometría del frente de Pareto en optimización biobjetivo de funciones cheap-expensive* (Universidad Nacional de Ingeniería, Facultad de Ciencias).

La tesis estudia problemas biobjetivo en los que un objetivo es barato y exacto y el otro exige una evaluación costosa. Propone un **operador de región**: estima el frente con la media de un proceso gaussiano, elige un ancla geométrica (rodilla por cuerda o discrepancia de no convexidad) y restringe la adquisición CHVEI a una ventana del objetivo barato centrada en esa ancla. El caso de estudio es un pórtico de concreto armado: la masa es el objetivo barato y la ductilidad global, obtenida por análisis *pushover*, es el costoso.

> **Carácter de los resultados.** Todo lo que contiene este repositorio es preliminar: motivó y delimitó la propuesta del plan, pero no constituye resultados de la tesis. Las campañas definitivas se describen en la metodología del plan y usarán semillas nuevas.

## Correspondencia con los anexos del plan

| Anexo del plan | Resultados (`data/results/`) | Configuración (`config/`) | Script (`tests/`) | Informe (`informes/`) |
|---|---|---|---|---|
| A. Banco 2D con oráculo | `geometria_gradient_v2_run/oracle/` (4 pórticos × 625 diseños) | `geometria_20261103/gradient_v2.json` | `plot_frames_and_concepts_2d.py` | `Graficas_Comportamiento_2D/` |
| B.1 Primera campaña en el banco 2D | `planar_oracle_suite_20261125/` | `planar_oracle_suite_20261125.json` | `run_planar_oracle_suite.py` | `Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md` |
| B.2 Ablación prerregistrada | `window_ablation_2d_20261125/` | `window_ablation_2d.json` | `run_window_ablation_2d.py` | `Ablacion_Ventana_2D_20261125.md` |
| B.3 Confirmación prerregistrada | `confirm_fixed25_2d_20261125/` | `confirm_fixed25_2d.json` | `run_window_ablation_2d.py` | `Confirmacion_Ventana_Fija_2D_20261125.md` |
| B.4 Suite BNH/SRN | `loka_suite_20261123/`, `loka_suite_20261124_piso/` | `loka_suite_20261123*.json`, `loka_suite_20261124_piso.json` | `run_loka_suite.py` | `Suite_Loka_BNH_SRN_20261123.md` |
| B.5 Trayectoria de ensayos exploratorios | `orejon_hipotesis_*`, `ensayo_02_*`, `ensayo_03_*`, `campana_007_*`, `planar_20261102_B50_vm/`, `orejon_censoring_pilot_20261107/` | carpetas y archivos homónimos | `run_*.py` | informes homónimos |
| C. Auditorías independientes | — | — | `informes/auditorias/*/scripts/` | `informes/auditorias/` |

El índice detallado de los resultados está en [`data/results/README.md`](data/results/README.md).

## Prerregistro

Las dos campañas confirmatorias se ejecutaron después de fijar su configuración y su código en este historial:

| Campaña | Commit | Fecha |
|---|---|---|
| Ablación de la ley de radio (B.2) | `0f8cfe0` | 2026-11-25 |
| Confirmación de la ventana fija $r=0{,}25$ (B.3) | `9242005` | 2026-11-25 |

Cada carpeta de resultados incluye un `provenance.json` con el commit y las huellas SHA-256 de las entradas. Para inspeccionar lo que quedó fijado:

```bash
git show --stat 0f8cfe0
git show 9242005:config/confirm_fixed25_2d.json
```

## Estructura

```
config/          configuraciones de cada campaña (JSON)
data/
  e2k/           modelos ETABS (.e2k) de los pórticos de prueba
  referencias/   reconstrucción de los pesos de los edificios de Orejón (2025)
  seeds/         semillas registradas de las campañas
  results/       resultados publicados (ver índice)
docs/            guía del entorno ETABS → OpenSeesPy y de modelos propios
informes/        informes de cada ensayo, informe gráfico y auditorías
src/
  evaluator/     masa, pushover y curva de capacidad (OpenSeesPy)
  importer/      lectura de .e2k y construcción del modelo
  ml/            GP Matérn 5/2 con ARD y bosque aleatorio
  optimization/  geometría del frente, métricas, NSGA-II y dominancia
  experiments/   problemas (banco 2D, Orejón, Loka) y operador de región
tests/           ejecutores de campañas, análisis, figuras y pruebas unitarias
```

## Reproducir

Probado con Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt         # Linux
```

Las campañas del banco 2D **no ejecutan pushovers**: consultan el oráculo precalculado de `data/results/geometria_gradient_v2_run/oracle/`. Desde la raíz del repositorio:

```bash
python -X utf8 -m tests.run_planar_oracle_suite
python -X utf8 -m tests.run_window_ablation_2d --config config/window_ablation_2d.json
python -X utf8 -m tests.run_window_ablation_2d --config config/confirm_fixed25_2d.json
python -X utf8 -m tests.run_loka_suite --config config/loka_suite_20261123.json
python -X utf8 -m tests.plot_behavior_2d
python -X utf8 -m tests.plot_frames_and_concepts_2d
```

Los ejecutores aceptan opciones para pruebas reducidas (`--seeds` y `--output`; además `--frames` en el banco 2D y `--problems` y `--budget` en la suite BNH/SRN). Las pruebas unitarias se ejecutan con `python -m unittest discover tests`. Los ensayos 3D y el cálculo del oráculo requieren OpenSeesPy; la preparación de modelos está descrita en [`docs/ENTORNO_ETABS_OPENSEES.md`](docs/ENTORNO_ETABS_OPENSEES.md).

## Defectos conocidos

Las auditorías independientes (Anexo C del plan) identificaron defectos que se corregirán al inicio de la tesis y que aún están presentes en este código:

- **AH1.** En la ventana fija, el radio aplicado puede heredar el radio del paso anterior (`src/experiments/geometry_ablation.py`).
- **AH3.** La prueba de Wilcoxon no agrupa empates dentro de una tolerancia numérica.
- **AH5.** `provenance()` no registra todas las dependencias internas de `src/`.

Las cifras preliminares deben leerse con esas reservas, que están documentadas en los informes de auditoría.

## Fuentes de terceros

- Los edificios 3D y el catálogo de secciones se reconstruyen a partir de Orejón (2025); los datos derivados se identifican en `data/referencias/orejon/`.
- Los problemas BNH y SRN siguen el protocolo de Loka et al. (2024), y CHVEI y CHVPOI siguen a Loka et al. (2023).

Las referencias completas se encuentran en el plan de tesis.
