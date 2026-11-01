# Ambiente de Ensayos y Modelado — Optimización Estructural Biobjetivo (ETABS → OpenSeesPy)

Para ejecutar las nuevas réplicas A–D en una máquina virtual, sigue [la guía VM](../docs-local/OREJON_VM.md). Hay diez semillas con sus pools iniciales, perfiles B50/B100/B200 y uno opcional de población 200 con veinte generaciones nuevas; `tests/run_orejon_vm.py` guarda y reanuda por evaluación. El paquete portátil está en `dist/orejon_vm_20261101.zip`.

Para incorporar tus propios pórticos rectangulares sin modificar Python, sigue [MODELOS_PROPIOS.md](MODELOS_PROPIOS.md). El preparador `tests/prepare_experiment.py` inspecciona el `.e2k`, genera configuración y semillas, fija la caja de HV de ese modelo y puede evaluar su diseño inicial con el límite local elegido. El ejecutor multisemilla imprime al final una comparación legible con referencia común.

Framework experimental en Python para optimización biobjetivo de pórticos tridimensionales de concreto armado bajo presupuesto estricto de evaluaciones no lineales, integrando importación directa desde archivos `.e2k` de ETABS hacia `OpenSeesPy`, aprendizaje activo mediante modelos sustitutos (*Random Forest Regressor* implementado desde cero) y adquisición guiada por la geometría del frente de Pareto (*Knee Point* y *Convex Gap*) junto a `NSGA-II` propio.

> **Nota sobre resultados:** La carpeta `data/results/` está excluida deliberadamente del control de versiones (`.gitignore`) para permitir ejecutar corridas limpias dentro de una Máquina Virtual (VM) y contrastar su reproducibilidad frente a las corridas locales.

---

## 1. Estructura del Repositorio

```text
03_Ensayos_y_Modelado/
├── config/
│   ├── default_experiment.json       # Ensayo piloto (pórtico 3 pisos de validación)
│   ├── exp_4x4_2pisos.json           # Pórtico 3D 4x4 ejes - 2 pisos + 10 semillas óptimas
│   ├── exp_4x4_3pisos.json           # Pórtico 3D 4x4 ejes - 3 pisos + 10 semillas óptimas
│   └── exp_4x4_4pisos.json           # Pórtico 3D 4x4 ejes - 4 pisos + 10 semillas óptimas
├── data/
│   ├── e2k/                          # Modelos estructurales ETABS (.e2k) listos para correr
│   └── results/                      # Salidas CSV, JSON y gráficas PNG (ignorado por Git)
├── src/
│   ├── importer/                     # Parser .e2k, catálogo VAR-C/VAR-V y constructor OpenSeesPy 3D
│   ├── evaluator/                    # Pre-evaluación unitaria, Masa directa y Pushover bidireccional X/Y
│   ├── ml/                           # RandomForestRegressor implementado desde cero (split 70/30)
│   ├── optimization/                 # NSGA-II desde cero, geometría Pareto (Knee / Convex Gap) y HV/IGD+
│   └── experiments/                  # Orquestador comparativo de los 3 métodos bajo presupuesto fijo
├── tests/
│   ├── pre_evaluate.py               # Pre-evaluación sin iterar (amp=1 en X e Y: peso, modos y cortantes)
│   ├── test_e2k_and_opensees.py      # Pruebas unitarias de importación .e2k, pre-evaluación y Pushover 3D
│   ├── test_geometry_and_rf.py       # Pruebas unitarias de Random Forest, NSGA-II y geometría Pareto
│   ├── run_first_trial.py            # Ejecutor individual de un experimento (1 semilla)
│   └── run_multiseed_vm.py           # Ejecutor por lotes multirréplica para VM con guardado incremental
└── requirements.txt
```

---

## 2. Requisitos Previos Importantes

- **Python 3.12 (Recomendado: `3.12.x` de 64 bits):**
  En Windows, el binario oficial de `openseespy >= 3.8.0.0` (`openseespywin`) está compilado específicamente contra `python312.dll`. **No utilices Python 3.13 ni 3.14 en Windows**, ya que fallará la carga del módulo nativo (`DLL load failed while importing opensees`).
- **En Linux (Ubuntu/Debian VM):**
  Si usas una máquina virtual Linux, asegúrate de contar con Python 3.12 (o la versión soportada por `openseespylinux`) y las librerías numéricas base del sistema:
  ```bash
  sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv libgomp1 libgfortran5
  ```

---

## 3. Instalación del Entorno Virtual

Clona este repositorio en la Máquina Virtual y entra al directorio raíz del proyecto:

```bash
git clone <URL_DE_TU_REPO_PRIVADO> ensayos-tesis
cd ensayos-tesis
```

### Opción A — En Windows (PowerShell)

Si tienes Python 3.12 instalado en el sistema:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Alternativa automática con `uv` si la VM aún no tiene Python 3.12 instalado)*:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### Opción B — En Linux (Bash / Ubuntu / Debian)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Verificación Rápida del Entorno

Antes de lanzar corridas largas en la VM, verifica en ~1–2 segundos que `OpenSeesPy`, el importador `.e2k`, el regresor `RandomForest` y la geometría de Pareto funcionen correctamente:

```bash
python -m unittest discover -s tests -v
```

Deben aprobarse los **25 tests** (`OK`), cubriendo importación `.e2k`, simetría direccional de armaduras `PATTERN R-nd-nb`, calibración inicial de `Concrete01`, rechazo de curvas elásticas o truncadas, recuperación gravitacional exacta, Random Forest 70/30, dominancia restringida de Deb (2002), geometría de Pareto, huella SHA-256 de reanudación, referencia común multirréplica y contrato básico de entrada del preparador de modelos propios.

---

## 5. Cómo Ejecutar los Ensayos

Todos los comandos se ejecutan desde la raíz del repositorio con el entorno virtual activado.

### 5.0 Paso Previo: Pre-Evaluación Sísmica sin Iterar (`amplificador = 1.0` en X e Y)

Antes de lanzar una campaña de optimización, puedes ejecutar una **evaluación única sin iterar** sobre la semilla `.e2k` con `amplificador = 1.0` en ambas direcciones (`X` e `Y`). Esto te entrega en segundos (en consola y en JSON dentro de `data/results/`) los insumos para calcular tus amplificadores laterales con cualquier norma sísmica (ej. $Z, U, C, S, R$ en Perú E.030, ASCE 7, Eurocódigo 8) sin atar el código a una norma fija:

- **Peso sísmico total $P$** (en `tonf` y `kN`) y desglose por nivel.
- **Periodos fundamentales traslacionales $T_x, T_y$**, porcentajes de masa participativa y **cortantes basales modales unitarias** (`Sa = 1g` y `Sa = 1 m/s²`, análogas a combinaciones unitarias `DEVX`/`DEVY` en ETABS).
- **Cortantes basales estáticas unitarias** (`amplificador = 1` $\Rightarrow V_{\text{ref}} = P$).
- **Capacidad Pushover inicial** en `X` e `Y` ($V_y$, $V_{\max}$, $\Delta_y$, $\Delta_u$, $\mu_x$, $\mu_y$ y $\min(\mu_x, \mu_y)$).

```bash
# Opción 1: Pre-evaluar indicando el JSON de configuración
python tests/pre_evaluate.py --config config/exp_4x4_3pisos.json

# Opción 2: Pre-evaluar directamente cualquier archivo .e2k
python tests/pre_evaluate.py --e2k data/e2k/portico_3d_4x4_2pisos.e2k
```

Una vez calculadas tus cortantes estáticas normativas $V_{\text{norma},X}$ y $V_{\text{norma},Y}$ (en `tonf`), configura el bloque `"pushover"` en tu archivo JSON (o actualízalo automáticamente con `--update-config`):

```bash
# Opcional: escribir automáticamente amplifier_x y amplifier_y en el JSON a partir de V_norma [tonf]
python tests/pre_evaluate.py --config config/exp_4x4_3pisos.json --v-norma-x 53.67 --v-norma-y 53.67 --update-config
```

- Con `"demand_reference": "weight"` *(por defecto)*: `amplifier_x = V_norma_X / P` y `amplifier_y = V_norma_Y / P` (equivale directamente al coeficiente sísmico basal $C_{s,x}, C_{s,y}$, ej. $\frac{ZUCS}{R}$, y escala dinámicamente con el peso $P(x)$ de cada individuo evaluado).
- Con `"demand_reference": "modal_1g"`: `amplifier_x = V_norma_X / V_mod_X(1g)` y `amplifier_y = V_norma_Y / V_mod_Y(1g)`.
- Con `"direction": "BOTH"` y `"enforce_min_base_shear": true`: cada candidato se evalúa en `X` e `Y`, se adopta la ductilidad gobernante $\min(\mu_x, \mu_y)$ y se penalizan los diseños cuya capacidad resistente ($V_y$ o $V_{\max}$ según `"shear_capacity_metric"`) no alcance la cortante basal estática normativa en alguna dirección.

---

### 5.1 Ejecutar un ensayo individual (1 semilla, sin sobrescribir corridas históricas)

Ejecuta la configuración base (`config/default_experiment.json`, semilla `20261031`, $N_{\text{init}}=10$, presupuesto $B=30$) guardando la salida en una subcarpeta propia para preservar intacta cualquier corrida previa:

```bash
python tests/run_first_trial.py --output-subdir ensayo_02_verificado
```

También puedes ejecutar cualquier configuración 3D individual, ablaciones geométricas o sobrescribir hiperparámetros por consola:

```bash
python tests/run_first_trial.py --config config/exp_4x4_2pisos.json --seed 10074 --budget 40 --output-subdir prueba_2p_s10074
```

**Parámetros opcionales de `tests/run_first_trial.py`:**
- `--config`: Ruta al JSON de configuración (por defecto `config/default_experiment.json`).
- `--e2k`: Ruta alternativa a otro archivo `.e2k`.
- `--n-initial`: Tamaño de la muestra aleatoria inicial común ($\ge 10$).
- `--budget`: Presupuesto total máximo de evaluaciones en OpenSeesPy ($B$).
- `--direction`: Dirección Pushover (`X`, `Y` o `BOTH`).
- `--amp-x` / `--amp-y`: Amplificadores normativos independientes para `X` e `Y`.
- `--amplifier`: Amplificador normativo único (modo unidireccional legacy).
- `--periodic-random`: Cada cuántas iteraciones activas insertar un punto exploratorio aleatorio (`0` desactiva la exploración periódica).
- `--policy`: Política de adquisición geométrica (`conditional_geometry` por defecto, o ablaciones `knee_only` y `convex_gap_only`).
- `--grouping`: Agrupación de variables de decisión (`section`, `story_section` o `frame`).
- `--seed`: Semilla pseudoaleatoria entera.
- `--output-subdir`: Subcarpeta dentro de `data/results/` donde guardar los artefactos (protege contra sobrescritura accidental).
- `--overwrite`: Permite explícitamente reemplazar una subcarpeta de resultados ya existente.

---

### 5.2 Corridas Multirréplica en Máquina Virtual (Pórticos 3D de 2, 3 y 4 pisos)

El script `tests/run_multiseed_vm.py` ejecuta secuencialmente las semillas preseleccionadas (*Maximin space-filling*) de cada archivo `config/exp_4x4_*pisos.json` y guarda resultados atómicos tras cada semilla completada.

Si pausas el estado de la VM o detienes el proceso, al relanzar el comando con `--resume` el programa verifica tanto la marca final `RUN_COMPLETE.json` como la huella criptográfica `problem_fingerprint_sha256` (archivo `.e2k`, código fuente `src/` e hiperparámetros del experimento). Si una semilla quedó inconclusa la re-ejecuta limpiamente; si detecta que cambiaste el presupuesto o la configuración respecto a corridas previas, bloquea la mezcla accidental salvo que indiques `--output-tag <nuevo>` o `--force-overwrite`:

```bash
# Pórtico 3D de 4x4 ejes — 2 pisos (5 semillas, B = 40 c/u)
python tests/run_multiseed_vm.py --config config/exp_4x4_2pisos.json --num-seeds 5 --resume

# Pórtico 3D de 4x4 ejes — 3 pisos (5 semillas, B = 50 c/u)
python tests/run_multiseed_vm.py --config config/exp_4x4_3pisos.json --num-seeds 5 --resume

# Pórtico 3D de 4x4 ejes — 4 pisos (5 semillas, B = 60 c/u)
python tests/run_multiseed_vm.py --config config/exp_4x4_4pisos.json --num-seeds 5 --resume
```

- Puedes ajustar `--num-seeds` entre `1` y `10`, aislar campañas o ablaciones con `--output-tag <etiqueta>` (junto con `--policy` o `--periodic-random`), y modificar el presupuesto con `--budget <N>`.

---

## 6. Resumen de Configuraciones y Modelos `.e2k` Incluidos

Todos los modelos cumplen los mínimos reglamentarios de la **Norma Técnica E.060** (columnas mínimas de `25x25 cm` y vigas con peralte mínimo de `20 cm`):

| Archivo de Configuración | Modelo `.e2k` | Geometría 3D | Muestra Inicial ($N_0$) | Presupuesto ($B$) | Semilla Principal |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `config/default_experiment.json` | `data/e2k/portico_prueba_var.e2k` | Piloto 3 pisos | 10 | 30 | `20261031` |
| `config/exp_4x4_2pisos.json` | `data/e2k/portico_3d_4x4_2pisos.e2k` | 4×4 ejes, 2 pisos | 12 | 40 | `10074` (+9 semillas) |
| `config/exp_4x4_3pisos.json` | `data/e2k/portico_3d_4x4_3pisos.e2k` | 4×4 ejes, 3 pisos | 14 | 50 | `11908` (+9 semillas) |
| `config/exp_4x4_4pisos.json` | `data/e2k/portico_3d_4x4_4pisos.e2k` | 4×4 ejes, 4 pisos | 16 | 60 | `10813` (+9 semillas) |

---

## 7. Compatibilidad con CSI ETABS y Nomenclatura de Secciones `.e2k`

- **Versiones de ETABS compatibles:** Los archivos `.e2k` incluidos están calibrados contra la estructura nativa de **CSI ETABS Ultimate `22.4.0`** (`PROGRAM "ETABS" VERSION "22.4.0"`, unidades consistentes `Length: m`, `Force: tonf`, `Temperature: C`, bloques `$ FRAME OBJECT LOADS`, `$ ANALYSIS OPTIONS`, `$ MASS SOURCE`, `$ LOAD CASES` y cierre obligatorio `END`), por lo que se importan directamente (`File > Import > ETABS .e2k Text File...`) en **ETABS v22** (para abrirlos en versiones anteriores como v18–v21 basta ajustar la cadena `VERSION` de la línea 4). A la inversa, `e2k_parser.py` soporta archivos `.e2k` exportados desde **ETABS v16 hasta v22** (incluyendo rotación local de columnas `ANG` y cargas gravitacionales de losas `$ SHELL OBJECT LOADS` / `AREALOAD`).

Si exportas nuevos modelos desde ETABS hacia `data/e2k/`, el importador clasifica automáticamente el universo discreto de optimización según el nombre asignado a cada sección `FRAMESECTION`:

1. **Columnas variables (`VAR-C_`):** Deben iniciar con `VAR-C_` (o `VAR_C_`) y estar configuradas como tipo diseño columna (`TYPE "Column"`). Ejemplo: `VAR-C_25X25-V1`, `VAR-C_30X50-V1`. Sus elementos variarán únicamente dentro del subcatálogo de columnas `VAR-C`.
2. **Vigas variables (`VAR-V_`):** Deben iniciar con `VAR-V_` (o `VAR_V_`) y estar configuradas como tipo diseño viga (`TYPE "Beam"`). Ejemplo: `VAR-V_25X40-V1`, `VAR-V_30X60-V2`. Sus elementos variarán únicamente dentro del subcatálogo de vigas `VAR-V`.
3. **Secciones fijas:** Cualquier sección cuyo nombre **no** empiece con `VAR` (ej. `V-BORDE_25X20`, `C-FIJA_40X40`) se importa con sus propiedades mecánicas exactas, pero permanece invariante durante toda la optimización.

---

## 8. Archivos de Salida Generados

Al finalizar cada corrida, encontrarás en `data/results/<nombre_experimento>/`:

- `experiment_summary.json`: Métricas completas verificadas en OpenSeesPy (`HV_norm`, promedio de trayectoria `AUC_HV`, `IGD+` empírico relativo al frente combinado —o `null` si un método no alcanza soluciones factibles—, tiempos instrumentados, diagnósticos geométricos con cuerda/rodilla/objetivo, error prospectivo del sustituto y metadatos de procedencia SHA-256 + versiones del entorno).
- `capacity_curves.npz`: Archivo binario comprimido con todas las curvas Pushover $(\Delta, V_b)$ por evaluación y dirección (`X`, `Y` y gobernante), junto con su estado y causa exacta de terminación (`strength_drop_20pct`, `target_drift_cap`, `premature_numerical_failure`, etc.).
- `evaluations_log.csv`: Historial detallado evaluación por evaluación (vectores de entrada, masa sísmica nodal en toneladas, cortantes y demandas por dirección, violación de restricción `cv`, residuo de bilinealización y causa de parada).
- `pareto_and_hv_comparison.png`: Comparación visual de los frentes de Pareto reales y evolución del hipervolumen acumulado.
- `timing_and_surrogate_diagnostics.png`: Desglose de tiempos instrumentados por método y evolución del error RMSE del modelo sustituto sobre ductilidad física.
- `RUN_COMPLETE.json`: Marca final atómica de completitud con hashes SHA-256 (`problem_fingerprint_sha256`, `e2k_sha256`, `code_sha256`) usada por `--resume`.
- `multiseed_aggregate.json` *(en corridas con `run_multiseed_vm.py`)*: Estadísticos consolidados (media, desviación estándar, mediana, IQR y diferencias pareadas $\Delta\text{HV}$) reconstruidos sobre una **escala y referencia global común entre semillas** (`global_common_reference_by_method`), además del resumen relativo interno por semilla (`within_seed_relative_by_method`).

## Ensayo 02 corregido: semilla 20261101

La configuración `config/ensayo_02_deriva03_s20261101.json` evalúa el pórtico piloto en X/Y con demanda `0.15P`, límite exploratorio de deriva entre pisos `0.03`, 160 incrementos, n0=10 y B=30. La selección geométrica no incorpora exploración periódica en esta prueba. El 3 % es un parámetro del benchmark y no acredita cumplimiento normativo.

Los resultados completos están en `data/results/ensayo_02_portico_3pisos_deriva03_s20261101/`; `capacity_curves.npz` conserva curvas globales y matrices de deriva por piso, con diagnósticos independientes X/Y. En modo BOTH los indicadores de terminación globales corresponden al eje que gobierna la ductilidad. La rigidez secante final permite verificar el área bilineal de forma independiente.

La suite incluye regresiones de cambio de piso crítico, inversión de signo, límites inválidos y coherencia direccional. El [informe del ensayo](../04_Analisis_y_Discusion/Ensayo_02_Semilla_20261101.md) registra el resultado mixto: HV geométrico 0.787665, aleatorio 0.876392 y NSGA-II 0.708890. Los casos de esta semilla satisfacen los criterios implementados; quedan pendientes réplicas y validación física.

## Campaña de comparación con referencia fija

`config/campana_007_B50_10semillas.json` conserva diez semillas nuevas en `replicate_seeds`, generadas sin selección por respuesta ni Maximin. Se ejecutan con `python tests/run_multiseed_vm.py --config config/campana_007_B50_10semillas.json --num-seeds 10 --resume` desde esta carpeta. La clave anterior `recommended_optimal_seeds_10` sigue admitida para otras configuraciones.

El agregado usa `reference_bounds` fijados antes de las nuevas respuestas. Los HV individuales con escala local quedan como diagnóstico; para comparar semillas se usan los indicadores del agregado común. El [informe de diez réplicas](../04_Analisis_y_Discusion/Campana_007_B50_10_Semillas.md) presenta la comparación pareada, incertidumbre, factibilidad y tiempos. El geométrico gana 10/10 en HV frente a ambos controles bajo esta configuración, con mayor tiempo y menor tasa de factibilidad.
