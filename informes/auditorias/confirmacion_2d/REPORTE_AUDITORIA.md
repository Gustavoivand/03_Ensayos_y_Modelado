# Auditoría técnica independiente: ablación de ventana (`window_ablation_2d_20261125`) y confirmación prerregistrada (`confirm_fixed25_2d_20261125`) en el banco 2D con oráculo

**Fecha de auditoría:** 2026-11-25  
**Campañas auditadas:** `03_Ensayos_y_Modelado/data/results/window_ablation_2d_20261125/` ([Ablacion_Ventana_2D_20261125.md](../../04_Analisis_y_Discusion/Ablacion_Ventana_2D_20261125.md)) y `03_Ensayos_y_Modelado/data/results/confirm_fixed25_2d_20261125/` ([Confirmacion_Ventana_Fija_2D_20261125.md](../../04_Analisis_y_Discusion/Confirmacion_Ventana_Fija_2D_20261125.md)).  
**Material de respaldo:** `docs-local/auditoria-confirmacion-2d/{verificacion.json, scripts/01..07_*.py, rerun_ablation/, rerun_confirm/, figuras/diagnostico_auditoria_2d.png}`.

---

## 1. Resumen ejecutivo

- **Prerregistro y reproducibilidad (verificados):** Los commits `0f8cfe0` y `9242005` preceden en disco a las `720 + 720 = 1 440` trayectorias, sus huellas SHA-256 coinciden, las 60 semillas de confirmación son disjuntas de las 13 listas previas, las `23/23` pruebas pasan y la reejecución íntegra reproduce los `1 440` conjuntos de `design_id` y las `181/181` cifras reportadas con diferencia `0,0`.
- **Integridad del protocolo (verificada con matiz de implementación):** El envenenamiento activo con `NaN` en `132` corridas demuestra cero fugas del oráculo y desacoplamiento efectivo entre pórticos ($r = 0,030$), pero se detectó un defecto de **trinquete monótono** en `geometry_ablation.py:709-724`: cuando el piso de 3 elegibles supera $r_0$, las ventanas «fijas» (`expand=1,0`, `contract=1,0`) jamás regresan a $r_0$ (`23/7 200` pasos en `win_fixed25` de confirmación y `543/3 600` pasos en `49/120` corridas de `win_fixed10` en ablación).
- **Impacto de los errores detectados (no altera ninguna decisión):** Al corregir el trinquete en nuestra carpeta, `C1` permanece idéntico (`+5,46 pp [+2,35; +8,60]`, $p_{\text{bloq}} = 0,0009$), `P1` no cambia (`−1,50 pp`) y `P2` pasa de `+0,62` a `+0,75 pp` ($p_{\text{Holm}} = 1,000$); asimismo, una ruptura de empates por `1 ULP` en `wilcoxon_p` (`run_window_ablation_2d.py:224,230`) afecta `20` contrastes secundarios pero ninguno en `knee_chord_0.1`.
- **Dictamen sustantivo:** Se sostienen tanto el rechazo de la ley adaptativa de radio (que pierde `−2,29 pp` de HV frente a `win_fixed25` sin ganar rodilla) como la mejora confirmada pero modesta de `win_fixed25` sobre `CHVEI_ard` (`+5,46 pp` en cuerda, `+6,05` a `+6,55 pp` en cuatro métricas no circulares, equivalente a `+0,225` puntos de rodilla/corrida con `115/240` empates a cambio de `−1,78 pp` de HV concentrados en la cola pesada) y sobre `NSGA-II` a igual presupuesto (`+21,46 pp`).
- **Corrección documental requerida:** Debe armonizarse la sección «Consecuencia para la tesis» de `Ablacion_Ventana_2D_20261125.md:84-89` —cuya afirmación general contra toda guía geométrica excedía la potencia de $n=30$ semillas ($\text{MDE}_{80\,\%} \approx 7,1\text{--}8,6\text{ pp}$)— con la confirmación positiva de `win_fixed25`, declarando que el radio `0,25` se seleccionó post hoc en este mismo banco de 4 pórticos.

---

## 2. Alcance y método

La auditoría inspeccionó los dos ensayos ejecutados en el submódulo `03_Ensayos_y_Modelado` (rama `ablacion-ventana-2d`, `HEAD = 9242005c65379a6f239e5b8e3fb062334a1007cf`) sin modificar ningún archivo de `src/`, `config/`, `tests/`, `data/results/` ni `04_Analisis_y_Discusion/`, y sin efectuar operaciones de escritura en Git. En todo el documento se distingue entre **hecho verificado** (respaldado por comando o script y su salida en `verificacion.json`), **inferencia metodológica** (deducción estadística o geométrica a partir de lo verificado) y **propuesta** (recomendación de corrección o redacción).

Comandos ejecutados desde `d:\02.Estudios\1.UNI\2026-II\TESIS\03_Ensayos_y_Modelado` con Python 3.12 (`.venv\Scripts\python.exe -X utf8`, entorno sin SciPy):

```powershell
# 1. Auditoría forense de Git, marcas temporales NTFS, regeneración de summary.txt y disjuntitud de semillas
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\01_audit_git_and_chronology.py"

# 2. Ejecución de las cuatro suites de pruebas unitarias (23 pruebas)
.\.venv\Scripts\python.exe -X utf8 -m unittest -v tests.test_window_ablation_2d tests.test_planar_oracle_suite tests.test_mix_c_anchor tests.test_loka_suite

# 3. Reejecución íntegra aislada de ambas campañas (720 + 720 = 1 440 trayectorias) y chequeo SHA-256
.\.venv\Scripts\python.exe -X utf8 -m tests.run_window_ablation_2d --config config/window_ablation_2d.json --output "../docs-local/auditoria-confirmacion-2d/rerun_ablation"
.\.venv\Scripts\python.exe -X utf8 -m tests.run_window_ablation_2d --config config/confirm_fixed25_2d.json --output "../docs-local/auditoria-confirmacion-2d/rerun_confirm"
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\02_verify_reproducibility.py"

# 4. Recálculo 100 % independiente (sin importar módulos del proyecto) y auditoría exacta de funciones estadísticas
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\03_independent_recalc.py"

# 5. Envenenamiento activo con NaN, auditoría de radio/piso/trinquete, GP-ARD fino, semillas antiguas, NSGA-II y validez
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\04_audit_protocol_fairness_validity.py"

# 6. Barrido adicional de sensibilidad del radio fijo y consolidación de verificacion.json + figura diagnóstica
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\07_radius_sensitivity.py"
.\.venv\Scripts\python.exe -X utf8 "..\docs-local\auditoria-confirmacion-2d\scripts\05_build_verificacion_and_plots.py"
```

---

## 3. Prerregistro y cronología

### 3.1. Cronología verificada de commits y artefactos

Mediante `git log`, `git show --stat`, `git show <commit>:<ruta>` y las marcas temporales NTFS (`ctime` y `mtime`) leídas en `01_audit_git_and_chronology.py`, se verificó la secuencia temporal completa (huso `UTC-05:00`, fecha `2026-11-25`):

| Evento / artefacto | Hora exacta (`-05:00`) | Diferencia respecto al commit | Evidencia verificada |
|---|---|---:|---|
| Commit `0f8cfe0` (ablación) | `18:53:57.000` | `0,000 s` | `0f8cfe001ac233a9478a652e0c73b7140c5ecdf4` (75 archivos) |
| Inicio `window_ablation_2d_20261125.log` | `18:54:04.103` | `+7,103 s` | Creación del registro de ejecución |
| `window_ablation_2d_20261125/provenance.json` | `18:54:05.751` | `+8,751 s` | `uncommitted_inputs = []`, `git_head = 0f8cfe0...` |
| 720 trayectorias de la ablación | `18:54:08.860` → `18:56:11.094` | `+11,860 s` → `+134,094 s` | `720/720` escritas después del commit `0f8cfe0` |
| Cierre original de ablación (`summary` y `.log`) | `18:56:18.555` | `+141,555 s` | Duración total extremo a extremo: `134,5 s` (`125 s` de cómputo paralelo) |
| Análisis exploratorio `posthoc_fixed25_vs_chvei.json` | `19:15:32.064` | `+1 295,064 s` | Contraste post hoc `win_fixed25 − CHVEI_ard` sobre ablación |
| Regeneración de `summary.{json,txt}` de ablación | `19:19:46.155` | `+1 549,155 s` | Tras generalizar `analyze()` antes del segundo commit |
| Commit `9242005` (confirmación) | `19:20:31.000` | `0,000 s` | `9242005c65379a6f239e5b8e3fb062334a1007cf` (2 archivos modificados/añadidos) |
| Inicio `confirm_fixed25_2d_20261125.log` | `19:20:31.967` | `+0,967 s` | Creación del registro de confirmación |
| `confirm_fixed25_2d_20261125/provenance.json` | `19:20:33.648` | `+2,648 s` | `uncommitted_inputs = []`, `git_head = 9242005...` |
| 720 trayectorias de la confirmación | `19:20:37.060` → `19:22:31.876` | `+6,060 s` → `+120,876 s` | `720/720` escritas después del commit `9242005` |
| Cierre de confirmación (`summary.{json,txt}`) | `19:22:39.908` | `+128,908 s` | Sin ninguna modificación posterior (`ctime == mtime`) |

### 3.2. Verificación de huellas SHA-256 y cambios entre commits

| Archivo registrado en `provenance.json` | SHA-256 en `provenance.json` (ablación / confirmación) | Coincide con blob Git | Observación técnica |
|---|---|---|---|
| `config/window_ablation_2d.json` | `7865db7e...a14e1624` (abl.) | Exacto (`0f8cfe0`) | Sin cambios posteriores |
| `config/confirm_fixed25_2d.json` | `cda8d784...df47c2f` (conf.) | Exacto (`9242005`) | Creado antes de ejecutar confirmación |
| `tests/run_window_ablation_2d.py` | `7f007ded...64f055b7` (abl.) / `0841bd0a...163a369d` (conf.) | Exacto (`0f8cfe0` y `9242005`) | Generalizado únicamente en `analyze()` (`69+/11−` líneas) |
| `src/ml/gp_ard.py` | `dbf8e1dc...5442e` (ambas) | Exacto | Idéntico en ambas campañas |
| `src/experiments/geometry_ablation.py` | `edca112f...2ae9` (ambas) | Exacto tras `LF → CRLF` | Blob Git LF `a07ae228...`; copia de trabajo Windows CRLF `edca112f...` |
| `tests/orejon_chvei.py` | `21ecd9df...efcad` (ambas) | Exacto | Idéntico en ambas campañas |
| `tests/run_planar_oracle_suite.py` | `ad50fee7...a4857` (ambas) | Exacto | Idéntico en ambas campañas |
| `src/optimization/nsga2.py` | `552d2818...6ea19` (ambas) | Exacto | Idéntico en ambas campañas |

- **Verificación de la regeneración de `summary.txt` de la ablación (`19:19:46`):** El cotejo línea por línea entre la salida original preservada en `data/results/window_ablation_2d_20261125.log` (`18:56:18`) y el archivo `summary.txt` regenerado (`19:19:46`) demuestra que **ninguna cifra numérica cambió**. Las únicas diferencias textuales fueron añadir el sufijo `@50` a los nombres de los comparadores en las tres líneas prerregistradas (`win_fixed25` → `win_fixed25@50`, etc.) e insertar la línea `Contrastes que superan el criterio: {'P1': False, 'P2': False, 'P3': False}`.
- **Disjuntitud de semillas (verificada):** Las 30 semillas de la ablación y las 60 semillas de la confirmación tienen cardinalidad única (`30` y `60`) e intersección vacía (`0` coincidencias) entre sí, con las 30 semillas de `config/geometria_20261103/gradient_v2.json` y con las 13 listas históricas de semillas existentes en `03_Ensayos_y_Modelado/config/**/*.json`.

### 3.3. Evaluación crítica del alcance real del prerregistro en la confirmación

1. **Qué quedó protegido por el prerregistro (`confirm_fixed25_2d_20261125`):** La hipótesis puntual (`win_fixed25 > CHVEI_ard` en `knee_chord_0.1` a $B=50$), la regla de decisión conjunta sobre `C1` y `C2`, el código exacto y las 60 semillas nuevas quedaron fijados en `9242005` antes de evaluar una sola corrida. Esto **elimina el sesgo de reutilización de datos** (*double dipping*) sobre el ruido de muestreo de las semillas e inicios de la ablación.
2. **Qué se decidió después de ver los datos de la ablación (hecho verificado e inferencia metodológica):**
   - **Elección del brazo y del radio `0,25`:** En la ablación se evaluaron tres brazos con ventana (`win_adapt`, `win_fixed25`, `win_fixed10`). Tras observar que `P1–P3` fallaron y que `win_fixed25` obtuvo la media más alta (`30,04 %`, `+3,75 pp` sobre `CHVEI_ard`, $p_{\text{bloq}} = 0,085$ en `summary.json` / `0,087` en `posthoc_fixed25_vs_chvei.json`), se descartaron los otros dos brazos y se seleccionó el mejor de los tres sobre el **mismo banco fijo de cuatro pórticos A–D**.
   - **Duplicación del tamaño muestral a 60 semillas:** Con la desviación típica observada entre bloques de semilla en la ablación ($\text{SD} \approx 11,3\text{--}13,9\text{ pp}$, $\text{SE}_{n=30} \approx 2,07\text{--}2,54\text{ pp}$), un efecto verdadero de `+3,75` a `+5,5 pp` tenía potencia insuficiente con $n=30$ (`53,9 %` con ajuste de Holm para `+5,46 pp`), mientras que subir a $n=60$ reduce el error estándar a `~1,5–1,6 pp` (`1,60 pp` observado), otorgando potencia `> 85 %` para efectos de `~5 pp`. Dimensionar $n=60$ usando la varianza de la etapa previa en semillas independientes es estadísticamente legítimo y recomendable; en cambio, haber elegido $r_0 = 0,25$ sobre los mismos cuatro pórticos A–D implica que la optimización implícita de $r_0 \in \{0,10; \text{adapt}; 0,25\}$ es condicional a la geometría de A–D y no se ha validado en pórticos nuevos fuera del banco.

---

## 4. Reproducibilidad y recálculo

### 4.1. Pruebas unitarias y reejecución exacta de las 1 440 trayectorias

- **Pruebas unitarias:** Las 23 pruebas de `test_window_ablation_2d` (7), `test_planar_oracle_suite` (2), `test_mix_c_anchor` (10) y `test_loka_suite` (4) pasaron en `0,985 s` (`OK`).
- **Reejecución completa:** Al reejecutar `window_ablation_2d.json` (`720` corridas en `rerun_ablation/`) y `confirm_fixed25_2d.json` (`720` corridas en `rerun_confirm/`), `02_verify_reproducibility.py` verificó **`0` discrepancias de `design_id`** paso a paso en las `1 440` corridas, **`0` discrepancias de regla**, diferencia máxima absoluta `0,0` en todas las curvas, filas y `summary.json`, e identidad carácter por carácter de ambos `summary.txt`. Incluso ejecutando la ablación bajo el commit posterior `9242005`, los `720` resultados son bit a bit idénticos a los obtenidos bajo `0f8cfe0`.

### 4.2. Geometría recalculada de los frentes verdaderos y regiones de rodilla

El script autónomo `03_independent_recalc.py` (sin importar ningún módulo de `src/` ni de `tests/`) reconstruyó los catálogos de 625 diseños, los frentes de Pareto verdaderos, `lower`, `span` y `hv_reference` con diferencia exacta `0,00e+00` frente a `reference_{A..D}.json`, y verificó las `1 440` curvas paso a paso con error máximo `0,0`:

| Pórtico | Frente $\|F\|$ | Interiores | `hv_ref` | Rodilla cuerda $z^{\text{cuerda}}$ (índice) | Pts cuerda $\rho=0,1 / 0,2$ | Rodilla utopía $z^{\text{utopía}}$ (índice) | Pts utopía $\rho=0,1 / 0,2$ |
|---|---:|---:|---:|---|---:|---|---:|
| **A** | 31 | 29 | `0,896053` | `(0,315; 0,459)` (`#14`) | `4 / 9` | `(0,315; 0,459)` (`#14`) | `4 / 9` |
| **B** | 29 | 27 | `0,808435` | `(0,149; 0,661)` (`#6`) | `4 / 8` | `(0,386; 0,433)` (`#14`) | `4 / 8` |
| **C** | 32 | 30 | `0,782009` | `(0,145; 0,703)` (`#7`) | `5 / 10` | `(0,382; 0,473)` (`#17`) | `5 / 10` |
| **D** | 31 | 29 | `0,842197` | `(0,116; 0,671)` (`#4`) | `4 / 7` | `(0,347; 0,468)` (`#12`) | `6 / 10` |

> **Observación geométrica clave:** Solo en el pórtico A coinciden la rodilla por cuerda y la rodilla por distancia euclídea a la utopía (`#14`). En **B, C y D**, la rodilla por cuerda se ubica en un codo agudo de baja masa ($z_1 \in [0,116; 0,149]$), mientras que la rodilla por utopía se ubica en el centro equilibrado del frente ($z_1 \in [0,347; 0,386]$), a distancia $> 0,30$, por lo que sus vecindades $\rho = 0,1$ son **completamente disjuntas**.

### 4.3. Tabla exhaustiva «reportado frente a recalculado» (`181/181` cifras verificadas)

Se comprobaron las **181 cifras numéricas** contenidas en ambos informes con tolerancia explícita de media unidad del último decimal impreso (`±0,005` para 2 decimales, `±0,05` para 1 decimal, `±0,0005` / `±0,00005` para valores $p$ a 3 / 4 decimales y `0` para conteos enteros). Las `181/181` cifras coinciden dentro de la tolerancia de redondeo (el desglose individual completo consta en `verificacion.json -> independent_recalculation -> reported_vs_recalculated`).

#### A. Informe `Ablacion_Ventana_2D_20261125.md` — Tabla de medias (`120` pares)

| Brazo | Rodilla cuerda $\rho=0,1$ (rep. / recalc.) | Rodilla cuerda $\rho=0,2$ (rep. / recalc.) | Rodilla utopía $\rho=0,1$ (rep. / recalc.) | Cobertura HV (rep. / recalc.) | Interiores (rep. / recalc.) | *(Utopía $\rho=0,2$ en `summary.json`)* |
|---|---|---|---|---|---|---|
| `random @50` | `8,25` / `8,2500` | `7,45` / `7,4514` | `8,26` / `8,2639` | `86,21` / `86,2060` | `2,26` / `2,2583` | `8,2431` |
| `NSGA-II @50` | `8,92` / `8,9167` | `9,01` / `9,0089` | `11,36` / `11,3611` | `86,64` / `86,6378` | `2,95` / `2,9500` | `10,7708` |
| `CHVEI_ard @50` | `26,29` / `26,2917` | `27,07` / `27,0747` | `21,32` / `21,3194` | `94,57` / `94,5675` | `8,12` / `8,1250`* | `24,0926` |
| `win_adapt @50` | `28,54` / `28,5417` | `29,32` / `29,3198` | `28,12` / `28,1250`* | `90,41` / `90,4143` | `7,21` / `7,2083` | `30,0370` |
| `win_fixed25 @50` | `30,04` / `30,0417` | `31,16` / `31,1614` | `24,47` / `24,4722` | `92,71` / `92,7090` | `8,25` / `8,2500` | `28,1227` |
| `win_fixed10 @50` | `27,92` / `27,9167` | `29,84` / `29,8380` | `28,29` / `28,2917` | `89,94` / `89,9353` | `7,35` / `7,3500` | `31,1713` |
| `NSGA-II @125` | `38,25` / `38,2500` | `34,72` / `34,7249` | `38,92` / `38,9167` | `94,34` / `94,3432` | `10,02` / `10,0167` | `35,6921` |

*\*Nota: `8,1250 → 8,12` y `28,1250 → 28,12` corresponden al redondeo bancario al par estándar de Python (`f"{x:.2f}"`).*

#### B. Informe `Ablacion_Ventana_2D_20261125.md` — Contrastes prerregistrados, secundarios, igualación y diagnóstico

| Magnitud en `Ablacion_Ventana_2D_20261125.md` | Reportado | Recalculado exacto (`analysis_seed=20261126`) | Verificación independiente (`20k` / DP exacto) | Estado |
|---|---|---|---|---|
| **P1** `win_adapt − win_fixed25` (`cuerda 0,1`) | `−1,50 [−6,42; +3,33]` | `−1,5000 [−6,4167; +3,3333]` | `[−6,3750; +3,3750]` | Exacto |
| **P1** `p_bloq / p_Holm / p_Wilc / G-E-P` | `0,570 / 1,000 / 0,893 / 34-50-36` | `0,5697 / 1,0000 / 0,8930 / 34-50-36` | $p_{\text{Wilc-DP}} = 0,8926$, $p_{\text{signos}} = 0,9050$ | Exacto |
| **P2** `win_adapt − win_fixed10` (`cuerda 0,1`) | `+0,62 [−4,17; +5,46]` | `+0,6250 [−4,1667; +5,4583]` | `[−4,1667; +5,5000]` | Exacto |
| **P2** `p_bloq / p_Holm / p_Wilc / G-E-P` | `0,817 / 1,000 / 0,951 / 35-52-33` | `0,8170 / 1,0000 / 0,9505 / 35-52-33` | $p_{\text{Wilc-DP}} = 0,9492$, $p_{\text{signos}} = 0,9036$ | Exacto |
| **P3** `win_adapt − CHVEI_ard` (`cuerda 0,1`) | `+2,25 [−2,42; +7,00]` | `+2,2500 [−2,4167; +7,0000]` | `[−2,5000; +7,0833]` | Exacto |
| **P3** `p_bloq / p_Holm / p_Wilc / G-E-P` | `0,376 / 1,000 / 0,269 / 32-59-29` | `0,3759 / 1,0000 / 0,2686 / 32-59-29` | $p_{\text{Wilc-DP}} = 0,2694$, $p_{\text{signos}} = 0,7982$ | Exacto |
| `win_adapt − CHVEI_ard` HV y G/E/P | `−4,15 [−4,71; −3,61]`, `9/0/111` | `−4,1532 [−4,7125; −3,6109]`, `9/0/111` | `[−4,7056; −3,6158]` | Exacto |
| `win_adapt − CHVEI_ard` `utopía 0,1` | `+6,81 [+2,18; +11,42]` | `+6,8056 [+2,1806; +11,4167]` | $p_{\text{Wilc-DP}} = 0,0029$ | Exacto |
| `win_adapt − CHVEI_ard` `utopía 0,2` | `+5,94 [+2,80; +9,34]` | `+5,9444 [+2,8008; +9,3404]` | $p_{\text{Wilc-DP}} = 0,0007$ | Exacto |
| `win_adapt − win_fixed25` HV | `−2,29 [−2,79; −1,84]` | `−2,2946 [−2,7942; −1,8353]` | $p_{\text{bloq}} = 5,0 \times 10^{-5}$ | Exacto |
| `win_adapt − NSGA-II@50` (`cuerda 0,1` / HV) | `+19,6 pp` / `+3,8 pp` | `+19,6250 pp` / `+3,7766 pp` | Gana en las 6 métricas | Exacto |
| `win_adapt − NSGA-II@125` (todas las métricas) | «pierde en todo» | `−9,71`, `−5,41`, `−10,79`, `−5,66`, `−3,93`, `−2,81` | Negativo en las 6 métricas | Exacto |
| Igualación `NSGA-II` a `win_adapt@50` en HV | Mediana `78,5`; cruce `73` | `78,5` (`104/120` alcanzan); cruce `73` | Mediana cond. `78,5` (`120/120`) | Exacto |
| Igualación `NSGA-II` a `win_adapt@50` en `cuerda 0,1` | Mediana `59`; cruce `103` | `59,0` (`91/120` alcanzan); cruce `103` | `52/120` empatan en `B=20`; cond. `113,5` | Exacto |
| Por pórtico `P3` (A; B descriptivo) | A `+8,3 [+2,5; +14,2]`; B neg. | A `+8,33 [+2,50; +14,17]`; B `−5,83 [−15,00; +2,50]` | C `+0,67`; D `+5,83` | Exacto |
| Diagnóstico 10 semillas antiguas (`40` pares) | `CHVEI 28,38 %`, `adapt 29,88 %`; HV `94,46 %`, `89,09 %` | `28,3750 %`, `29,8750 %`; HV `94,4629 %`, `89,0871 %` | Reproducido en `04_audit_*.py` | Exacto |

#### C. Informe `Confirmacion_Ventana_Fija_2D_20261125.md` — Tabla de medias (`240` pares)

| Brazo | Cuerda $\rho=0,1$ (rep. / recalc.) | Cuerda $\rho=0,2$ (rep. / recalc.) | Utopía $\rho=0,1$ (rep. / recalc.) | Utopía $\rho=0,2$ (rep. / recalc.) | Cobertura HV (rep. / recalc.) | Interiores (rep. / recalc.) |
|---|---|---|---|---|---|---|
| `NSGA-II @50` | `11,42` / `11,4167` | `11,23` / `11,2292` | `10,51` / `10,5069` | `11,07` / `11,0729` | `87,10` / `87,1027` | `3,19` / `3,1917` |
| `CHVEI_ard @50` | `27,42` / `27,4167` | `26,12` / `26,1167` | `17,53` / `17,5278` | `20,65` / `20,6539` | `94,64` / `94,6393` | `7,87` / `7,8667` |
| `win_fixed25 @50` | `32,88` / `32,8750` | `33,31` / `33,3117` | `24,08` / `24,0764` | `28,42` / `28,4248` | `92,86` / `92,8591` | `8,26` / `8,2583` |
| `NSGA-II @125` | `34,62` / `34,6250`* | `33,12` / `33,1197` | `34,14` / `34,1389` | `33,14` / `33,1435` | `94,20` / `94,2023` | `9,79` / `9,7875` |

#### D. Informe `Confirmacion_Ventana_Fija_2D_20261125.md` — Contrastes prerregistrados, secundarios e igualación

| Magnitud en `Confirmacion_Ventana_Fija_2D_20261125.md` | Reportado | Recalculado exacto (`analysis_seed=20261128`) | Verificación independiente (`20k` / DP exacto) | Estado |
|---|---|---|---|---|
| Origen post hoc ablación (`win_fixed25 − CHVEI_ard`) | `+3,75 [−0,12; +7,79]` | `+3,7500 [−0,1250; +7,7917]` | $p_{\text{bloq}} = 0,0852$ (`32/66/22`) | Exacto |
| **C1** `win_fixed25 − CHVEI_ard` (`cuerda 0,1`) | `+5,46 [+2,29; +8,56]` | `+5,4583 [+2,2911; +8,5625]` | `[+2,3542; +8,5625]` | Exacto |
| **C1** `p_bloq / p_Holm / p_Wilc / p_signos / G-E-P` | `0,0016 / 0,0016 / 0,0007 / 0,0003 / 83-115-42` | `0,00165 / 0,00165 / 0,00074 / 0,00031 / 83-115-42` | $p_{\text{Wilc-DP}} = 0,00065$, $p_{\text{Wilc-semilla}} = 0,00127$ | Exacto |
| **C2** `win_fixed25 − NSGA-II@50` (`cuerda 0,1`) | `+21,46 [+18,33; +24,56]` | `+21,4583 [+18,3333; +24,5625]` | `[+18,3542; +24,5417]` | Exacto |
| **C2** `p_bloq / p_Holm / p_Wilc / p_signos / G-E-P` | `<0,0001 / 0,0001 / <0,0001 / <0,0001 / 155-69-16` | `0,000050 / 0,000100 / 2,0e-23 / 9,8e-28 / 155-69-16` | `1/20001 = 5,0e-5`, `Holm = 2/20001 = 1,0e-4` | Exacto |
| `win_fixed25 − CHVEI_ard` `cuerda 0,2` | `+7,19 [+5,10; +9,27]` | `+7,1949 [+5,0970; +9,2655]` | $p_{\text{Wilc-DP}} = 2,3 \times 10^{-9}$ | Exacto |
| `win_fixed25 − CHVEI_ard` `utopía 0,1` | `+6,55 [+4,08; +9,06]` | `+6,5486 [+4,0833; +9,0556]` | $p_{\text{Wilc-DP}} = 7,4 \times 10^{-6}$ | Exacto |
| `win_fixed25 − CHVEI_ard` `utopía 0,2` | `+7,77 [+5,93; +9,74]` | `+7,7708 [+5,9316; +9,7400]` | $p_{\text{Wilc-DP}} = 1,9 \times 10^{-11}$ | Exacto |
| `win_fixed25 − CHVEI_ard` `interiores` | `+0,39 [+0,06; +0,71]` | `+0,3917 [+0,0625; +0,7125]` | `99/54/87`, $p_{\text{bloq}} = 0,0195$ | Exacto |
| `win_fixed25 − CHVEI_ard` `HV` | `−1,78 [−2,11; −1,45]` | `−1,7802 [−2,1107; −1,4453]` | `56/0/184`, $p_{\text{bloq}} = 5,0 \times 10^{-5}$ | Exacto |
| `win_fixed25@50 − NSGA-II@125` `cuerda 0,1` | `−1,75 [−6,27; +2,73]` | `−1,7500 [−6,2708; +2,7292]` | $p_{\text{bloq}} = 0,4499$ | Exacto |
| `win_fixed25@50 − NSGA-II@125` `cuerda 0,2` | `+0,19 [−2,96; +3,38]` | `+0,1920 [−2,9555; +3,3825]` | $p_{\text{bloq}} = 0,9061$ | Exacto |
| `win_fixed25@50 − NSGA-II@125` `utopía 0,1` | `−10,06 [−13,55; −6,60]` | `−10,0625 [−13,5490; −6,6042]` | $p_{\text{bloq}} = 5,0 \times 10^{-5}$ | Exacto |
| `win_fixed25@50 − NSGA-II@125` `HV` | `−1,34 [−1,75; −0,92]` | `−1,3432 [−1,7525; −0,9238]` | $p_{\text{bloq}} = 5,0 \times 10^{-5}$ | Exacto |
| `CHVEI_ard@50 − NSGA-II@125` `HV` | `+0,44 [−0,07; +0,94]` | `+0,4370 [−0,0686; +0,9410]` | Pierde en las 4 métricas de rodilla | Exacto |
| Igualación `NSGA-II` en `cuerda 0,1` | Mediana `78,5` (`170/240`); cruce `120` | `78,5` (`170/240`); cruce `120` | `62/240` empatan en `B=20`; cond. `106,5` | Exacto |
| Igualación `NSGA-II` en `HV` | Mediana `103,5`; cruce `105` | `103,5` (`162/240`); cruce `105` | `0/240` empatan en `B=20`; cond. `103,5` | Exacto |
| Por pórtico **C1** (`A / B / C / D`) | `+6,25 / +7,50 / +2,67 / +5,42` | `+6,250 / +7,500 / +2,667 / +5,417` | IC95 coinciden al centésimo en los 4 | Exacto |
| Ganancia media en puntos de rodilla/corrida | «unos 0,25 puntos» (`115/240` empates) | **`+0,2250` puntos/corrida** (`+54` en `240`) | Histograma: `−3:2, −2:7, −1:33, 0:115, +1:63, +2:17, +3:2, +4:1` | Consistente |

### 4.4. Revisión de la implementación estadística (`tests/run_window_ablation_2d.py:192-264`)

1. **`block_bootstrap` (`líneas 192-199`):** Remuestrea bloques completos de semilla con reemplazo (`20 000` réplicas) y pondera por tamaño de bloque (`sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)`), lo cual coincide exactamente con la media de medias por semilla porque todo bloque tiene 4 pórticos.
2. **`block_sign_flip_p` (`líneas 202-207`):** Aplica permutación bilateral de signos por bloque con el estimador insesgado de Phipson y Smyth `(conteo + 1) / (reps + 1)`. Esto explica por qué en `C2` (`0` permutaciones extremas de `20 000`) `p_block_perm = 1/20001 = 0,000050` se formatea como `<0,0001`, mientras que tras multiplicar por $m=2$ en Holm resulta `2/20001 = 0,000100`.
3. **`holm` (`líneas 248-254`):** Implementa correctamente el ajuste escalonado de Holm–Bonferroni con imposición de monotonía acumulada (`max(running, min(1.0, (m - rank) * p))`).
4. **`wilcoxon_p` (`líneas 210-235`):**
   - *Corrección por continuidad (`línea 234`):* Aunque la expresión `w - mean - 0.5 * np.sign(w - mean)` invertiría signo si $0 < |W^+ - \mu| < 0,5$, se demostró algebraicamente en `03_independent_recalc.py` que tanto $2W^+$ (suma de rangos medios semienteros) como $2\mu = n(n+1)/2$ son siempre enteros, por lo que $|W^+ - \mu| \in \{0; 0,5; 1,0; \dots\}$ y jamás cae en $(0; 0,5)$. Frente al valor $p$ exacto de permutación calculado por programación dinámica entera sobre $2r_i$, la aproximación normal en `C1` da `0,00074` frente a `0,00065` exacto.
   - *Defecto real en empates flotantes (`líneas 224 y 230`):* documentado abajo como Hallazgo H3.

![Síntesis diagnóstica de la auditoría independiente](figuras/diagnostico_auditoria_2d.png)

---

## 5. Hallazgos

No se encontró ningún defecto de severidad **crítica** que invalide o invierta las decisiones prerregistradas de la ablación ni de la confirmación. Se documentan dos hallazgos **importantes** y cuatro **menores**:

### H1 — Defecto de «trinquete» monótono en las ventanas de radio fijo (`win_fixed25` y `win_fixed10`)
- **Severidad:** Importante (defecto algorítmico verificado; no cambia las conclusiones prerregistradas tras recalcular).
- **Evidencia:** `03_Ensayos_y_Modelado/src/experiments/geometry_ablation.py:709-724`, `03_Ensayos_y_Modelado/config/window_ablation_2d.json:16-19`, `03_Ensayos_y_Modelado/config/confirm_fixed25_2d.json:16-17` y `03_Ensayos_y_Modelado/tests/test_window_ablation_2d.py:78-79`.
- **Mecanismo:** Las ventanas fijas se configuraron reutilizando `update_anchor_centered_branch` con `expand = 1.0` y `contract = 1.0`. Sin embargo, la línea `709` toma `r_prev = float(prev_state["r_applied"])` (el radio aplicado en el paso previo, no `r_init`) y calcula `r_prop = 1.0 * r_prev`. Cuando en un paso $t$ el piso de 3 diseños elegibles en el frente (`r_floor`) supera $r_0$, las líneas `723-724` elevan `r_applied = r_floor`. En todos los pasos posteriores $s > t$ de esa rama (`knee` o `gap`), aunque `r_floor` vuelva a caer por debajo de $r_0$, el radio propuesto permanece atrapado en $r_{\text{applied},t} > r_0$. Es decir, el código ejecuta $r_t = \max_{s \le t}(r_0, r_{\text{floor},s})$ en lugar de $r_t = \max(r_0, r_{\text{floor},t})$. La prueba `test_fixed_window_keeps_radius_and_shared_initial` (`línea 79`) no lo detectó porque solo verifica `abs(x - 0.25) < 1e-12 or x > 0.25` sin exigir que `x > 0.25` ocurra únicamente cuando el piso está activo en ese mismo paso.
- **Incidencia e impacto verificados (`04_audit_protocol_fairness_validity.py`):**
  - En **`win_fixed25` de Confirmación (`7 200` pasos, 240 corridas):** el piso de 3 elegibles superó `0,25` en **`2` pasos** (`2` corridas: `A/910394063` y `B/2400345993`), pero el trinquete mantuvo $r_{\text{applied}} > 0,25$ sin piso activo durante **`23` pasos** subsiguientes (hasta `r = 0,363`). Al reejecutar sin trinquete (`prev_anchors=None`), solo cambian `2/240` trayectorias y **`C1` permanece exactamente en `+5,4583 pp`** (`32,875 %` vs `27,417 %`, IC95 `[+2,35; +8,60]`, $p_{\text{bloq}} = 0,0009$), mientras el costo en HV pasa de `−1,7802` a `−1,7778 pp`.
  - En **`win_fixed25` de Ablación (`3 600` pasos, 120 corridas):** el piso superó `0,25` en **`3` pasos** y el trinquete afectó **`37` pasos** (`3` corridas); sin trinquete cambian `2/120` trayectorias y **`P1` permanece idéntico en `−1,5000 pp`** (HV mejora de `92,71 %` a `92,74 %`).
  - En **`win_fixed10` de Ablación (`3 600` pasos, 120 corridas):** al ser $r_0 = 0,10$ más estrecho que el espaciamiento típico de 3 puntos del frente estimado, el piso actuó en **`47` pasos** (`35` corridas) y el trinquete arrastró un radio inflado sin piso activo en **`543` pasos (`15,1 %` del total) a lo largo de `49/120` corridas (`40,8 %`)**, llegando hasta `r = 0,373`. Sin trinquete cambian `44/120` trayectorias: la media de `win_fixed10` en `knee_chord_0.1` pasa de `27,92 %` a **`27,79 %`** (por lo que `P2 = win_adapt − win_fixed10` pasa de `+0,625 pp` a **`+0,750 pp`**, IC95 `[−4,42; +6,08]`, $p_{\text{bloq}} = 0,793$, $p_{\text{Holm}} = 1,000$) y su HV baja de `89,94 %` a `89,73 %`. Ninguna conclusión cambia.
- **Corrección sugerida:** Cuando `expand == 1.0 and contract == 1.0` (o mediante un parámetro explícito `fixed_radius=True` / pasando `prev_anchors=None`), fijar `r_prop = r_init` en `geometry_ablation.py:709` y fortalecer `test_window_ablation_2d.py:79` para exigir `abs(r_applied - r0) < 1e-12 or "+floor_min_eligible" in w["rule"]`.

### H2 — Contradicción argumental entre la «Consecuencia para la tesis» del informe de ablación y el informe de confirmación
- **Severidad:** Importante (coherencia científica entre entregables de la etapa 04).
- **Evidencia:** `04_Analisis_y_Discusion/Ablacion_Ventana_2D_20261125.md:84-89` frente a `04_Analisis_y_Discusion/Confirmacion_Ventana_Fija_2D_20261125.md:40-43,66-77`.
- **Impacto:** El cierre del informe de ablación afirma que la hipótesis de mejora geométrica *«con o sin ventana adaptativa [...] no se sostiene en este banco»* y que *«sus ventajas en la región de compromiso desaparecen cuando el sustituto del competidor está bien especificado»*. Esa conclusión trataba un resultado no significativo con $n=30$ semillas (`win_fixed25 − CHVEI_ard = +3,75 pp`, $\text{SE} = 2,07\text{ pp}$, potencia de solo `53,9 %` tras Holm para un efecto real de `+5,46 pp`) como demostración de efecto nulo. La confirmación posterior con $n=60$ semillas nuevas demostró que el efecto de `win_fixed25` no desaparece (`+5,46 pp`, $p_{\text{Holm}} = 0,0016$), siendo ambas estimaciones plenamente consistentes entre sí ($\Delta = +1,71 \pm 2,61\text{ pp}$, $z = 0,65$, $p = 0,51$).
- **Corrección sugerida:** Añadir una nota de alcance al final de `Ablacion_Ventana_2D_20261125.md` aclarando que la ablación refutó la **ley adaptativa de radio**, mientras que el efecto positivo pero moderado de la ventana fija `0,25` quedó pendiente de potencia y fue confirmado en `Confirmacion_Ventana_Fija_2D_20261125.md`.

### H3 — Ruptura de empates exactos por error de `1 ULP` en `wilcoxon_p`
- **Severidad:** Menor (no afecta a `knee_chord_0.1` ni a ninguna prueba principal por bloques).
- **Evidencia:** `03_Ensayos_y_Modelado/tests/run_window_ablation_2d.py:224,230`.
- **Mecanismo e impacto:** `wilcoxon_p` agrupa rangos empatados con igualdad exacta en punto flotante (`sa[j + 1] == sa[i]`) y calcula la corrección de varianza con `np.unique(a, return_counts=True)`. En regiones con cardinalidad `7` o `9` (`knee_chord_0.2` en A y D; `knee_utopia_0.1` en D con `6`; `knee_utopia_0.2` en A con `9`), incrementos racionales idénticos de un punto como `100*3/9 - 100*2/9 = 11,111111111111114` y `100*1/9 - 0 = 11,11111111111111` difieren en `3,55 × 10⁻¹⁵` (`1 ULP`). Esto rompe grupos de empate en **`13` contrastes secundarios de la ablación** (desviación máxima de $p$ de `0,0420` en `win_adapt − win_fixed10` sobre `knee_utopia_0.1`: `0,9179` → `0,8759`, DP exacto `0,8755`) y **`7` de la confirmación** (máxima `0,0538` en `win_fixed25@50 − NSGA2@125` sobre `knee_chord_0.2`: `0,9029` → `0,9567`). En `knee_chord_0.1`, las regiones tienen `4, 4, 5, 4` puntos, cuyos porcentajes (`25,0` y `20,0`) son exactos en coma flotante binaria (`dif = 0,0`).
- **Corrección sugerida:** Redondear `a = np.round(np.abs(d), 11)` antes de ordenar y de invocar `np.unique`, tras filtrar `np.abs(d) > 1e-12`.

### H4 — Masa puntual en $B = 20$ en la mediana de supervivencia de `evals_to_match`
- **Severidad:** Menor (sesgo interpretativo si se cita la mediana sin el cruce de curvas medias).
- **Evidencia:** `03_Ensayos_y_Modelado/tests/run_window_ablation_2d.py:267-281`.
- **Impacto:** `evals_to_match` busca el primer $t \ge 20$ donde `NSGA-II` iguala el valor final del brazo focal en $B=50$. En métricas discretas de rodilla, cuando el brazo focal obtiene ganancia nula entre $B=20$ y $B=50$ (`62/240` pares = `25,8 %` en `knee_chord_0.1` y **`87/240` pares = `36,2 %` en `knee_utopia_0.1`** en Confirmación; `52/120` = `43,3 %` en Ablación), el empate se registra instantáneamente en $t = 20$. Esa masa puntual en `20` desplaza la mediana incondicional a `78,5` en `knee_chord_0.1` (frente al cruce de curvas medias en `120` y a la mediana condicional de `106,5` sobre los `178` pares con mejora post-inicial) e incluso a **`48,5 < 50`** en `knee_utopia_0.1` (pese a que `win_fixed25@50` supera a `NSGA2@50` en `+13,57 pp` y el cruce de medias ocurre en `92`).
- **Corrección sugerida:** Conservar en la tesis el par `(mediana de supervivencia, cruce de curvas medias)` ya reportado y explicitar cuántos pares quedan empatados en $B = n_0 = 20$.

### H5 — Cobertura incompleta de archivos en `provenance()` y normalización `CRLF`
- **Severidad:** Menor (trazabilidad preventiva; sin impacto en estas campañas).
- **Evidencia:** `03_Ensayos_y_Modelado/tests/run_window_ablation_2d.py:366-380`.
- **Impacto:** `provenance()` verifica `git status` y calcula SHA-256 únicamente sobre una lista fija de 7 rutas, omitiendo dependencias transitivas críticas (`src/optimization/geometry.py`, `src/optimization/metrics.py`, `src/optimization/pareto.py` y `config/geometria_20261103/gradient_v2.json`). En `05_build_verificacion_and_plots.py` se verificó que los cuatro archivos omitidos estaban commiteados y coincidían bit a bit con los blobs de `0f8cfe0` y `9242005`. Asimismo, calcular el SHA-256 sobre bytes crudos del árbol de trabajo en Windows hace que archivos con `CRLF` (`geometry_ablation.py`) difieran del hash del blob `LF` en Git.
- **Corrección sugerida:** Incluir todos los módulos importados bajo `src/` y `source_config` en `provenance()`, registrando tanto el SHA-256 en disco como el `git rev-parse HEAD:<ruta>` o normalizando finales de línea.

### H6 — Sesgo inicial de un paso en `CHVEI` por `chvei_reference = [1.1, 0.0]`
- **Severidad:** Menor (acotado a 1 de las 30 consultas activas).
- **Evidencia:** `03_Ensayos_y_Modelado/config/confirm_fixed25_2d.json:21` y `tests/run_window_ablation_2d.py:81-82`.
- **Impacto:** Usar $y_{\text{ref}} = 0,0$ en escala cruda $-\mu$ (donde toda respuesta real satisface $-\mu \lesssim -1,9$) sobredimensiona la ganancia esperada de hipervolumen en la franja extrema izquierda $[0, x_{(1)}]$ mientras el diseño más ligero del catálogo (`design_id = 0`, `cheap = 0,0`) no haya sido consultado. En Confirmación, de las `236/240` corridas donde `design_id = 0` no cayó en los 20 diseños iniciales, `CHVEI_ard` lo consulta inmediatamente en el **paso 21 en `219` ocasiones (`92,8 %`)**, frente a `64` en el paso 21 (`223` antes de $B=50$) en `win_fixed25`. Como demostró la verificación analítica (`04_audit_protocol_fairness_validity.py`), una vez evaluado `cheap = 0,0`, la franja $[0, x_{(1)}]$ desaparece y `CHVEI` pasa a ser **exactamente invariante** (`dif = 0,0`) respecto a $y_{\text{ref}}$. En ninguno de los brazos ocurrió jamás el respaldo `no_improvement_max_mean` (`0/7 200` pasos).
- **Corrección sugerida:** Documentar en la tesis que $(1,1; 0,0)$ induce la evaluación temprana del extremo de masa mínima (1 evaluación de 30), punto que por definición pertenece al frente de Pareto verdadero.

---

## 6. Amenazas a la validez

1. **Validez interna (alta):**
   - *Ausencia de fugas del oráculo:* En `04_audit_protocol_fairness_validity.py` se ejecutaron `132` corridas completas (`72` de ablación en los 6 brazos y `60` de confirmación en los 3 brazos) enmascarando con `NaN` todos los $\mu$ no consultados y anulando con `None`/`NaN` `front_keys`, `extremes`, `lower`, `span` y `hv_ref`. Las `132` trayectorias reprodujeron exactamente los `design_id` guardados (`0` discrepancias).
   - *Presupuestos, no repetición y desacoplamiento:* En las `1 440` trayectorias hubo `0` consultas duplicadas, presupuestos exactos (`50` y `125`) e inicios idénticos entre brazos de cada par `(pórtico, semilla)`. Entre pórticos distintos de una misma semilla, el solapamiento medio de los 20 diseños iniciales fue `0,59` (ablación) y `0,68` (confirmación), indistinguible del valor esperado bajo muestreo independiente $20^2/625 = 0,64$ (`0` pares idénticos), y la correlación media entre pórticos de las diferencias `C1` cayó a $r = 0,030$ (rango `[−0,052; +0,127]`). Esto corrige por completo el acoplamiento detectado en la campaña previa.
2. **Validez de constructo (sólida, con intercambio explícito):**
   - *Circularidad superada:* Aunque `knee_chord_0.1` emplea la misma definición geométrica que la rama `knee` (sorteada con peso `5/8`), en los pórticos B, C y D la región `knee_utopia_0.1` es espacialmente disjunta de `knee_chord_0.1`, y aun así `win_fixed25` supera a `CHVEI_ard` en **`+6,55 pp [+4,08; +9,06]`** ($p_{\text{Wilc-DP}} = 7,4 \times 10^{-6}$). Tres métricas no circulares adicionales evaluadas en esta auditoría confirman el mismo tamaño de efecto (`+6,05` a `+6,55 pp`; Sección 7).
   - *Magnitud práctica frente al costo en HV:* En términos físicos del catálogo, `+5,46 pp` en regiones de 4–5 diseños equivalen a **`+0,225` diseños verdaderos de rodilla adicionales por corrida** (`+54` diseños netos en `240` corridas; aproximadamente 1 diseño adicional cada `4,4` corridas, con `115/240` empates, `83` victorias y `42` derrotas). A cambio, se pierden `−1,78 pp` de cobertura de HV global. La descomposición espacial por bandas de masa normalizada demuestra que `win_fixed25` **gana `+0,27 pp` de HV en la banda media-ligera de compromiso `[0,25; 0,50]`**, queda casi neutra en `[0,00; 0,25]` (`−0,01 pp`) y `[0,50; 0,75]` (`−0,10 pp`), y concentra el **`108,9 %` de su pérdida neta (`−1,94 pp`) en la banda pesada/dúctil `[0,75; 1,10]`**. Por tanto, el método actúa genuinamente como un operador de preferencia hacia la región de compromiso, no como un mejorador global de Pareto.
3. **Validez estadística (adecuada en confirmación; potencia limitada en ablación para efectos pequeños):**
   - *Discreción y empates:* Pese a los saltos de `20–25 %` y a los `115/240` empates en `C1`, la inferencia primaria se apoya en promedios por bloque de 4 pórticos ($n=60$ semillas independientes) mediante permutación exacta Monte Carlo de signos ($p = 0,00165$), respaldada por el valor $p$ exacto de programación dinámica de Wilcoxon sobre los 240 pares ($p = 0,00065$), sobre las 60 medias por semilla ($p = 0,00127$) y por la prueba exacta de signos ($p = 0,00031$).
   - *Potencia de la ablación ($n=30$):* Con la dispersión empírica entre bloques de semilla en la ablación ($\text{SE}_{n=30} = 2,46\text{--}2,54\text{ pp}$ en `P1–P3`), el efecto mínimo detectable al `80 %` de potencia era **`7,14–7,37 pp`** ($\alpha = 0,05$) u **`8,36–8,63 pp`** con ajuste de Holm ($m=3$). Esto implica que la ablación tenía potencia alta para descartar ganancias grandes de la ley adaptativa (y potencia $>99,9\,\%$ para detectar su pérdida de `−2,29 pp` en HV frente a `win_fixed25`, donde $\text{SE} \approx 0,24\text{ pp}$), pero solo **`37 %–54 %` de potencia** tras Holm para detectar mejoras moderadas de `3,5–5,5 pp` frente a `CHVEI_ard`.
   - *Selección post hoc de $r_0 = 0,25$:* Las 60 semillas nuevas eliminan el sesgo optimista por ruido de semilla, pero la elección de `0,25` entre `{0,10; adapt; 0,25}` sigue condicionada a los mismos cuatro pórticos A–D.
4. **Validez externa (acotada al dominio 2D discreto sin censura):**
   - *Alcance inferencial entre pórticos:* En Confirmación, `C1` es positivo en los cuatro pórticos (`A: +6,25`, `B: +7,50`, `C: +2,67`, `D: +5,42 pp`), con heterogeneidad nula ($Q = 1,59$, $\text{gl} = 3$, $I^2 = 0,0\,\%$). Incluso si se tratan los 4 pórticos como una muestra aleatoria simple ($t$ de Student con $\text{gl} = 3$, $\text{SE}_{\text{pórticos}} = 1,024\text{ pp}$), la media sigue siendo estadísticamente positiva: $t_3 = 5,33$, $p = 0,0129$, **IC95 ($\text{gl}=3$) `[+2,20; +8,72] pp`**. Aun así, $K=4$ geometrías planas de 2 pisos y 4 variables discretas (`625` diseños, `0 %` de censura) no permiten extrapolar cuantitativamente el resultado ni el valor óptimo $r_0 = 0,25$ al problema 3D de 14 variables con censura no lineal de pushover (`Piloto_Censura_Pushover_3D_20261107.md`).

---

## 7. Sensibilidades adicionales (separadas de las campañas auditadas)

Todos los ensayos siguientes se ejecutaron exclusivamente dentro de `docs-local/auditoria-confirmacion-2d/` y no forman parte de los resultados prerregistrados originales:

1. **Corrección del trinquete en ventanas fijas (`prev_anchors=None`, campaña completa):** Descrita en H1 (`C1 = +5,46 pp` invariante; `P1 = −1,50 pp` invariante; `P2 = +0,75 pp`).
2. **Calidad del GP con ARD y optimización continua más fina (`04_audit_protocol_fairness_validity.py`):**
   - *Escalas ARD aprendidas:* En las 240 corridas de confirmación (`CHVEI_ard`, paso 50), las medianas de escala $(c_1, c_2, b_1, b_2)$ identifican consistentemente mayor sensibilidad estructural en columnas del primer piso y vigas inferiores ($\ell_{c_1} \approx 0,24\text{--}0,34$, $\ell_{b_1} \approx 0,34\text{--}0,49$) que en elementos superiores ($\ell_{c_2} \approx 0,99$, $\ell_{b_2} \approx 0,99\text{--}1,41$), tocando los bordes de la rejilla `[0,04; 12,0]` en menos del `0,55 %` de las coordenadas. En 40 pares de prueba, el RMSE fuera de muestra cae de `0,313` (GP isotrópico) a `0,285` (`GPARD` en $B=50$).
   - *Comparación contra GP fino (`33` puntos `[0,015; 40]`, `6` barridos, refinamiento continuo por sección áurea y media GLS exacta) en 48 pares (12 semillas × 4 pórticos):* El NLL medio mejora (`−21,98 → −22,38` en $B=20$; `−67,07 → −68,87` en $B=50$) y la ventaja `win_fixed25 − CHVEI_ard` en esa submuestra sube de `+0,31 pp` (GP por defecto en esas 12 semillas) a **`+6,35 pp`** en cuerda $\rho=0,1$ (`31,46 %` vs `25,10 %`) y de `+5,80` a **`+9,55 pp`** en utopía $\rho=0,1$, con menor pérdida de HV (`−1,66` vs `−1,86 pp`). Mejorar aún más la optimización de verosimilitud no debilita a `win_fixed25`.
3. **Reproducción del diagnóstico con semillas antiguas y coherencia global (`40` pares de `gradient_v2.json`):**
   - Se reprodujeron exactamente las cuatro cifras reportadas en `Ablacion_Ventana_2D_20261125.md:70`: `CHVEI_ard = 28,38 %` (`28,375 %`), `win_adapt = 29,88 %` (`29,875 %`), HV `94,46 %` y `89,09 %` (además, `win_fixed25` alcanza `31,88 %`). En esos mismos 40 pares en $B=20$, `GPARD` (`17` valores, arranque isotrópico óptimo) logra mejor verosimilitud que el GP grueso de `9` puntos y arranque fijo `1,0` usado en la revisión previa (`NLL −24,93` vs `−24,54`), confirmando que el `+16,4 pp` exploratorio anterior provenía de un ajuste subóptimo de `CHVEI`.
   - **Coherencia global entre las tres campañas:** La progresión de `CHVEI` (`12,5 %` isotrópico → `26,29 %` ARD ablación → `27,42 %` ARD confirmación) y de los brazos con ventana (`20,67 %` adaptativa isotrópica → `28,54 %` adaptativa ARD; `30,04 %` fija `0,25` en ablación → `32,88 %` fija `0,25` en confirmación) es internamente coherente y libre de contradicciones: pasar de un kernel isotrópico sin MLE de varianza a Matérn 5/2 con ARD duplica el rendimiento base de `CHVEI` (`+14` a `+15 pp`) y reduce la ganancia adicional de restringir la búsqueda a una ventana de `+8,2 pp` a `+3,8`–`+5,5 pp`, mientras que eliminar la contracción adaptativa evita colapsar prematuramente la ventana sobre frentes sustitutos ruidosos.
4. **Sensibilidad de hiperparámetros de `NSGA-II` (`120` pares de Confirmación, `pop_size ∈ {8, 10, 14, 20}`, `mutation_prob ∈ {0,15; 0,25; 0,35}`):**

| Configuración `NSGA-II` | Cuerda $\rho=0,1$ @50 (%) | HV @50 (%) | Cuerda $\rho=0,1$ @125 (%) | HV @125 (%) |
|---|---:|---:|---:|---:|
| `pop=8, mut=0,15` | `14,04` | `87,20` | `38,42` | `94,30` |
| `pop=8, mut=0,25` | `11,92` | `87,40` | **`38,50`** | **`94,67`** |
| `pop=10, mut=0,25` *(usada)* | `11,04` | `86,94` | `34,46` | `94,07` |
| `pop=14, mut=0,15` | `13,21` | `86,88` | `37,00` | `93,77` |
| `pop=20, mut=0,25` *(campaña 1)* | `9,67` | `86,40` | `29,71` | `93,64` |

   La elección `pop_size = 10, mut = 0,25` es razonable y sustancialmente más competitiva que `pop_size = 20`; incluso frente al mejor ajuste explorado en $B=50$ (`pop=8, mut=0,15`: `14,04 %`), `win_fixed25@50` conserva más de `+18 pp` de ventaja. A $B=125$, en cambio, `pop=8` supera ligeramente a `win_fixed25@50` en rodilla (`38,5 %` vs `32,9 %`).
5. **Definiciones no circulares adicionales de compromiso en Confirmación (`240` pares):**

| Métrica de compromiso (no circular) | Tamaños A–D | `CHVEI_ard @50` (%) | `win_fixed25 @50` (%) | Diferencia [IC95 bloques] (pp) | $p$ permutación bloques |
|---|---|---|---|---|---:|
| Tchebycheff $L_\infty$ ($\rho=0,1$) | `4, 4, 5, 6` | `16,98` | `23,03` | **`+6,06 [+3,49; +8,72]`** | `0,00010` |
| Tchebycheff $L_\infty$ ($\rho=0,2$) | `10, 8, 11, 10` | `21,77` | `28,16` | **`+6,40 [+4,84; +8,01]`** | `0,00005` |
| Producto de Nash ($\rho=0,1$) | `4, 4, 5, 6` | `17,53` | `24,08` | **`+6,55 [+4,06; +9,13]`** | `0,00005` |
| Producto de Nash ($\rho=0,2$) | `9, 8, 10, 10` | `20,65` | `28,42` | **`+7,77 [+5,90; +9,77]`** | `0,00005` |
| Ángulo reflejo de Branke ($\rho=0,1$) | `4, 4, 5, 6` | `24,15` | `30,20` | **`+6,05 [+3,00; +8,97]`** | `0,00045` |
| Ángulo reflejo de Branke ($\rho=0,2$) | `9, 8, 10, 10` | `24,25` | `31,47` | **`+7,22 [+5,10; +9,25]`** | `0,00005` |

6. **Barrido de sensibilidad del radio fijo sin trinquete ($r_0 \in [0,10; 0,50]$, `60` pares, `07_radius_sensitivity.py`):** Al variar $r_0$ en `{0,10; 0,15; 0,20; 0,25; 0,30; 0,35; 0,50}`, el intercambio sobre `CHVEI_ard` en compromiso equilibrado (`utopía 0,1`) frente a cobertura de HV sigue una frontera monótona suave: `+11,81 / −4,11 pp` ($r_0=0,10$), `+9,33 / −3,25 pp` ($0,15$), `+6,47 / −2,26 pp` ($0,20$), `+6,58 / −1,66 pp` ($0,25$), `+3,56 / −1,23 pp` ($0,30$), `+1,44 / −0,78 pp` ($0,35$) y `−1,31 / +0,07 pp` ($0,50$). Esto demuestra que `r_0 = 0,25` no es un pico espurio aislado, sino un punto intermedio de compromiso sobre una curva continua precisión-cobertura.

---

## 8. Dictamen por conclusión

### A. Informe de ablación (`04_Analisis_y_Discusion/Ablacion_Ventana_2D_20261125.md`)

1. **Interpretación 1 («La ley de radio no aporta...»):** **Se sostiene** — `win_adapt` no mejora la cobertura de rodilla frente a `win_fixed25` (`−1,50 pp`, $p_{\text{Holm}} = 1,000$) ni `win_fixed10` (`+0,62 pp`; `+0,75 pp` sin trinquete) y pierde `−2,29 pp` de HV frente a `win_fixed25` ($p = 5 \times 10^{-5}$).
2. **Interpretación 2 («La ventaja de la ventana sobre CHVEI venía, en gran parte, de un sustituto mal especificado...»):** **Se sostiene con matices** — pasar del GP isotrópico al GP con ARD eleva a `CHVEI` de `12,5 %` a `26,3–27,4 %` y explica la mayor parte de la brecha previa, aunque subsiste una mejora residual real (`~4–5,5 pp`) que `n = 30` no tenía potencia para detectar.
3. **Interpretación 3 («Lo que queda a favor de la ventana es secundario...»):** **Se sostiene** — dentro del protocolo prerregistrado de la ablación ($n=30$), la ganancia de `+6,81 pp` en `knee_utopia_0.1` era secundaria y correctamente insuficiente por sí sola para declarar confirmada la mejora sin una campaña independiente.
4. **Interpretación 4 («El sustituto con adquisición basada en HV gana a NSGA-II con el mismo presupuesto en todas las métricas...»):** **Se sostiene con matices** — a $B=50$ supera ampliamente a `NSGA-II` en las seis métricas y los cruces de curvas medias ocurren en `73–113` evaluaciones (`1,46–2,26×`), aunque la mediana de supervivencia en `cuerda 0,1` (`59`, `1,18×`) queda por debajo de `1,5×` debido a `52/120` empates iniciales en $B=20$.
5. **Consecuencia para la tesis (`líneas 84-89`: «La hipótesis de que una adquisición guiada por la geometría [...] mejora a una adquisición basada en HV con un sustituto bien especificado no se sostiene en este banco...»):** **No se sostiene** — generalizar el rechazo de `win_adapt` ($n=30$, $\text{MDE}_{80\,\%} \approx 8,4\text{ pp}$) a toda ventana geométrica queda contradicho por la confirmación prerregistrada posterior de `win_fixed25` (`+5,46 pp`, $p_{\text{Holm}} = 0,0016$).

### B. Informe de confirmación (`04_Analisis_y_Discusion/Confirmacion_Ventana_Fija_2D_20261125.md`)

1. **Interpretación 1 («Se confirma con datos nuevos que CHVEI restringido a una ventana fija alrededor del ancla aumenta la cobertura de la región de rodilla...»):** **Se sostiene con matices** — `C1` supera el criterio prerregistrado en 60 semillas nuevas (`+5,46 pp [+2,29; +8,56]`, $p_{\text{Holm}} = 0,0016$, idéntico tras corregir el trinquete y respaldado por `+6,05` a `+6,55 pp` en cuatro métricas no circulares), con la salvedad de que el radio `0,25` fue elegido post hoc sobre los mismos cuatro pórticos A–D.
2. **Interpretación 2 («El efecto es modesto y tiene un costo...»):** **Se sostiene** — la ganancia equivale exactamente a `+0,225` puntos verdaderos de rodilla por corrida (`115/240` empates) a cambio de `−1,78 pp` de HV global concentrados en la franja pesada `[0,75; 1,10]` (`−1,94 pp`), configurando un intercambio controlado y no una dominancia uniforme.
3. **Interpretación 3 («Frente a NSGA-II, el requisito del evaluador...»):** **Se sostiene con matices** — a $B=50$ `win_fixed25` gana ampliamente en todas las métricas (`+21,46 pp` en rodilla, incluso frente a `NSGA-II` reajustado) y en HV requiere una mediana de `103,5` evaluaciones (`cruce 105`), mientras que a $B=125$ empata en cuerda (`−1,75 pp`, no significativo), pero pierde en utopía (`−10,06 pp`) y frente a `NSGA-II` con `pop_size = 8` (`38,5 %`).
4. **Interpretación 4 («Qué conservar del método: restricción de la adquisición a una vecindad fija del ancla geométrica...»):** **Se sostiene con matices** — la evidencia conjunta de ambas campañas respalda conservar la ventana fija sobre el ancla y descartar la regla adaptativa de radio, debiendo corregirse el trinquete de `r_previous` en el código para que la implementación coincida exactamente con su definición matemática $r_t = \max(r_0, r_{\text{floor},t})$.

---

## 9. Recomendaciones para la redacción de la tesis

1. **Presentar las dos campañas como una secuencia metodológica ejemplar de depuración y contraste:** Exponer con transparencia la progresión *(i) hallazgos de auditoría sobre el GP isotrópico → (ii) ablación prerregistrada ($n=30$) que falsifica la ley adaptativa de radio e identifica post hoc a `win_fixed25` → (iii) confirmación prerregistrada ($n=60$ semillas nuevas) que valida la ventana fija*, actualizando el párrafo final de `Ablacion_Ventana_2D_20261125.md` para evitar contradicciones internas en el manuscrito.
2. **Formular la contribución como un operador de preferencia hacia la región de compromiso con intercambio explícito:** Evitar presentar `win_fixed25` como superior globalmente a `CHVEI_ard`; mostrar la descomposición por bandas de masa (`+0,27 pp` en `[0,25; 0,50]` frente a `−1,94 pp` en `[0,75; 1,10]`) y la traducción física (`+0,225` puntos de rodilla/corrida a $B=50$) junto con las cuatro métricas de compromiso no circulares (utopía $L_2$, Tchebycheff $L_\infty$, Nash y ángulo reflejo).
3. **Declarar explícitamente el alcance inferencial del radio `0,25` y del banco 2D:** Señalar que las 60 semillas nuevas eliminan el sesgo por ruido muestral, pero que $r_0 = 0,25$ se eligió entre tres candidatos observando los mismos cuatro pórticos 2D sin censura, por lo que su transferencia al caso 3D (14 variables, censura de pushover) constituye trabajo futuro y no un resultado demostrado.
4. **Corregir antes de futuros ensayos (3D) los tres detalles técnicos de código identificados:** (a) reiniciar `r_prop = r_init` en ventanas fijas (`geometry_ablation.py:709`) y ajustar su test unitario (`test_window_ablation_2d.py:79`); (b) agrupar empates con tolerancia `1e-11` en `wilcoxon_p` (`run_window_ablation_2d.py:224,230`); y (c) ampliar `provenance()` a todos los módulos de `src/` y configuraciones de origen.
