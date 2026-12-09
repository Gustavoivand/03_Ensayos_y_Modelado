# Revisión técnica independiente de la campaña `planar_oracle_suite_20261125`

**Fecha de revisión:** 2026-11-25  
**Objeto auditado:** Campaña confirmatoria 2D con oráculo exhaustivo (`03_Ensayos_y_Modelado/data/results/planar_oracle_suite_20261125/`) e informe asociado (`04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md`).  
**Artefactos de respaldo:** Scripts `docs-local/revision-oraculo-2d/scripts/01..05_*.py`, reejecución íntegra `docs-local/revision-oraculo-2d/rerun_suite/`, figura `docs-local/revision-oraculo-2d/figuras/diagnostico_revision.png` y archivo auditable `docs-local/revision-oraculo-2d/verificacion.json`.

---

## 1. Resumen ejecutivo

- **Reproducibilidad e integridad (se sostienen):** Las `16/16` pruebas pasan, las `480` corridas se reproducen con diferencia `0,0` y el envenenamiento con `NaN` confirma cero fugas del oráculo.
- **Conclusión principal (se sostiene con matices):** A $B=50$, `anchor_CHVEI_f10` supera en rodilla ($\rho=0,1$) a `CHVEI` (`+8,17 pp`, IC95 por bloques de semilla `[+3,71; +13,25]`, $p_{\text{Wilcoxon}}=7,3\times 10^{-4}$) y a `NSGA-II` (`+10,58 pp`), incluso bajo cuatro definiciones no circulares de rodilla (`+6,61` a `+11,10 pp`) y frente a `NSGA-II` con `pop_size=10` (`+8,00 pp`).
- **Costo global y heterogeneidad (se sostienen):** El sacrificio de `−2,62 pp` en HV proviene en `91,5 %` (`−2,40 pp`) del extremo pesado/dúctil `[0,75; 1,10]`, y tras Holm–Bonferroni la ganancia es significativa en A y C, pero nula en B y D.
- **Corrección cuantitativa en igualación de `NSGA-II` (cambia la cifra):** `np.median(reached)` excluye las corridas censuradas (`>125`); la mediana condicional exacta sube de `67–78` a **`83–91` evaluaciones** (`86,5` vs `77,5` en HV sobre los 120 pares) y el cruce de curvas medias ocurre en **`79–87`**, mientras la mediana incondicional en $\rho=0,1$ desde $B=20$ es `20` (`65/120` corridas sin mejora).
- **Salvedades metodológicas:** Los 120 pares no son independientes (inicios y flujos RNG compartidos entre A–D por semilla), el GP isotrópico sin MLE de varianza difiere del GP con ARD de Loka et al. (2024), y la ausencia de ajuste previo de $\phi=0,10$ no es certificable solo con archivos sin historial Git.

---

## 2. Alcance y método de la revisión

La auditoría distingue explícitamente tres niveles epistémicos en cada apartado: **verificado** (comprobado mediante ejecución directa o recálculo independiente con salida registrada), **inferencia** (deducción analítica o estadística sustentada en los datos verificados) y **propuesta** (recomendación metodológica o de código sin alterar la campaña auditada). No se modificó ningún archivo preexistente fuera de `docs-local/revision-oraculo-2d/` ni se efectuaron operaciones de escritura en Git.

Se ejecutaron cinco etapas reproducibles desde `03_Ensayos_y_Modelado` con Python 3.12 (`.venv\Scripts\python.exe -X utf8`):

1. **Pruebas unitarias existentes:**
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 -m unittest -v tests.test_planar_oracle_suite tests.test_mix_c_anchor tests.test_loka_suite
   ```
2. **Reejecución completa aislada de las 480 trayectorias y verificación de huellas SHA-256 (41 archivos de entrada):**
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 -m tests.run_planar_oracle_suite --output "../docs-local/revision-oraculo-2d/rerun_suite"
   .\.venv\Scripts\python.exe -X utf8 "..\docs-local\revision-oraculo-2d\scripts\01_verify_reproducibility.py"
   ```
3. **Recálculo independiente desde cero** (sin importar ningún módulo de `src/` ni `tests/`, reconstruyendo catálogo, frentes verdaderos, hipervolumen 2D por franjas, rodillas, curvas paso a paso, bootstrap e igualación de `NSGA-II` a partir de `oracle/{A..D}.json` y los `design_id` guardados):
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 "..\docs-local\revision-oraculo-2d\scripts\02_independent_recalc.py"
   ```
4. **Auditoría activa de fugas (envenenamiento con `NaN`), acoplamiento entre pórticos y equidad de competidores (`NSGA-II` y GP de `CHVEI`):**
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 "..\docs-local\revision-oraculo-2d\scripts\03_audit_protocol_and_competitors.py"
   ```
5. **Validez de constructo y estadística, mecanismo interno de `anchor_CHVEI_f10`, cruce con evidencia previa, sensibilidad de $\phi$ y consolidación de `verificacion.json`:**
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 "..\docs-local\revision-oraculo-2d\scripts\04_validity_mechanism_coherence.py"
   .\.venv\Scripts\python.exe -X utf8 "..\docs-local\revision-oraculo-2d\scripts\05_build_verificacion_and_plots.py"
   ```

---

## 3. Reproducibilidad y recálculo

### 3.1. Pruebas unitarias, reejecución de trayectorias y reconstrucción del oráculo

- **Verificado:** Las `16/16` pruebas de `test_planar_oracle_suite` (2), `test_mix_c_anchor` (10) y `test_loka_suite` (4) finalizaron en `OK` (`0,890 s`).
- **Verificado:** En las `480` corridas (`4` pórticos $\times$ `30` semillas $\times$ `4` métodos), la reejecución en `rerun_suite/` produjo exactamente las mismas listas de `design_id` por paso (`0` discrepancias), las mismas reglas e información diagnóstica (`max_abs_diff = 0,0`), las mismas curvas (`max_abs_diff = 0,0`) y archivos `summary.json` y `summary.txt` idénticos carácter por carácter a los de `data/results/planar_oracle_suite_20261125/`.
- **Verificado:** El recálculo independiente a partir de `oracle/{A,B,C,D}.json` confirmó `625/625` respuestas válidas y `625` vectores objetivo únicos por pórtico, coincidencia exacta (`diff = 0,0`) de `lower`, `span`, `front` y `hv_reference` respecto a `reference_{A..D}.json`, y coincidencia de `oracle_sha256` con el hash SHA-256 del JSON canónico (`sort_keys=True`). El conteo exacto de puntos por pórtico se resume a continuación:

| Pórtico | Diseños válidos | Frente verdadero $\|F\|$ | Interiores ($\|F\|-2$) | Rodilla cuerda (índice; $Z_f$) | Región $\rho=0,1$ | Región $\rho=0,2$ | Rango barato del frente / catálogo | `hv_reference` recalculado (dif.) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| A | 625 | 31 | 29 | `14`; $(0,315;\ 0,459)$ | 4 | 9 | 0,8774 | `0,8960534556` (`0,0`) |
| B | 625 | 29 | 27 | `6`; $(0,149;\ 0,661)$ | 4 | 8 | 1,0000 | `0,8084346984` (`0,0`) |
| C | 625 | 32 | 30 | `7`; $(0,145;\ 0,703)$ | 5 | 10 | 1,0000 | `0,7820091879` (`0,0`) |
| D | 625 | 31 | 29 | `4`; $(0,116;\ 0,671)$ | 4 | 7 | 0,9710 | `0,8421966912` (`0,0`) |

### 3.2. Estado compartido en $B = 20$ y comparación reportado frente a recalculado

- **Verificado:** En $B = 20$ los cuatro métodos registran valores idénticos en los `120` pares (`0` inconsistencias). Las medias iniciales comunes a $B = 20$ (no tabuladas en el informe original) son: rodilla $\rho=0,1$: `3,88 %` (A: `0,83 %`, B: `4,17 %`, C: `4,67 %`, D: `5,83 %`), rodilla $\rho=0,2$: `3,42 %` (A: `1,48 %`, B: `4,58 %`, C: `3,33 %`, D: `4,29 %`), cobertura HV: `78,73 %` (A: `79,55 %`, B: `79,30 %`, C: `77,08 %`, D: `79,00 %`), e interiores: `1,13` (A: `0,90`, B: `1,30`, C: `1,17`, D: `1,13`). Las dos semillas de verificación citadas en el informe original para el pórtico A en $B = 20$ coinciden exactamente: `80,3064 %` (`80,31 %` en semilla `2588673155`) y `84,6157 %` (`84,62 %` en semilla `374482018`), y la diferencia máxima en $B = 20$ frente a las `120` trayectorias de la ablación previa (`steps.csv`) es `0,0`.
- **Verificado:** Con tolerancia explícita de $10^{-12}$, la diferencia máxima entre el script independiente y `summary.json` es `0,0` en todas las medias, diferencias pareadas, conteos G/E/P e IC95 (al emplear la misma semilla `default_rng(20261125)`, y variación Monte Carlo $\le 0,13$ pp frente a `50 000` réplicas independientes). De las **96 cifras** publicadas en `04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md`, **94 coinciden al redondeo directo** y **2 presentan una discrepancia de `0,1` unidades por doble redondeo** al transcribir desde `summary.txt` (2 decimales) al informe (1 decimal).

#### Tabla 3.1. Cifras del informe original frente al recálculo independiente (120 pares y desglose por pórtico)

| Sección del informe | Indicador / contraste | Reportado | Recalculado exacto | Redondeo directo | Dif. (exacto − rep.) | Observación |
|---|---|---:|---:|---:|---:|---|
| **Tabla 1: Medias** | `random @50` — $\rho=0,1$ / $\rho=0,2$ / HV / Int. | `10,4` / `8,7` / `87,65` / `2,6` | `10,3750` / `8,6538` / `87,6482` / `2,6167` | `10,4` / `8,7` / `87,65` / `2,6` | `−0,025` a `−0,002` | Exacto |
| **Tabla 1: Medias** | `NSGA-II @50` — $\rho=0,1$ / $\rho=0,2$ / HV / Int. | `10,1` / `10,2` / `85,88` / `3,0` | `10,0833` / `10,1882` / `85,8787` / `3,0167` | `10,1` / `10,2` / `85,88` / `3,0` | `−0,017` a `+0,017` | Exacto |
| **Tabla 1: Medias** | `CHVEI @50` — $\rho=0,1$ / $\rho=0,2$ / HV / Int. | `12,5` / `16,9` / `92,82` / `6,2` | `12,5000` / `16,9008` / `92,8191` / `6,2000` | `12,5` / `16,9` / `92,82` / `6,2` | `0,000` a `+0,001` | Exacto |
| **Tabla 1: Medias** | `anchor_CHVEI_f10 @50` — $\rho=0,1$ / $\rho=0,2$ / HV / Int. | `20,7` / `21,9` / `90,19` / `6,1` | `20,6667` / `21,8925` / `90,1944` / `6,1333` | `20,7` / `21,9` / `90,19` / `6,1` | `−0,033` a `+0,033` | Exacto |
| **Tabla 1: Medias** | `NSGA-II @125` — $\rho=0,1$ / $\rho=0,2$ / HV / Int. | `37,5` / `35,9` / `93,16` / `9,9` | `37,4583` / `35,8929` / `93,1638` / `9,8750` | `37,5` / `35,9` / `93,16` / `9,9` | `−0,042` a `+0,004` | Exacto |
| **Tabla 2: vs CHVEI@50** | Rodilla $\rho=0,1$ (media, IC95, G/E/P) | `+8,2 [+3,8; +12,7]` `45/59/16` | `+8,1667 [+3,8333; +12,6667]` `45/59/16` | `+8,2 [+3,8; +12,7]` | `−0,033` / `+0,033` / `−0,033` | Exacto |
| **Tabla 2: vs CHVEI@50** | Rodilla $\rho=0,2$ (media, IC95, G/E/P) | `+5,0 [+1,7; +8,2]` `50/47/23` | `+4,9917 [+1,7424; +8,2182]` `50/47/23` | `+5,0 [+1,7; +8,2]` | `−0,008` / `+0,042` / `+0,018` | Exacto |
| **Tabla 2: vs CHVEI@50** | Cobertura HV (media, IC95, G/E/P) | `−2,6 [−3,2; −2,1]` `26/0/94` | `−2,6248 [−3,2009; −2,0562]` `26/0/94` | `−2,6 [−3,2; −2,1]` | `−0,025` / `−0,001` / `+0,044` | Exacto |
| **Tabla 2: vs CHVEI@50** | Interiores (media, IC95, G/E/P) | `−0,1 [−0,5; +0,4]` `48/19/53` | `−0,0667 [−0,5000; +0,3750]` `48/19/53` | `−0,1 [−0,5; +0,4]` | `+0,033` / `0,000` / `−0,025` | Exacto |
| **Tabla 2: vs NSGA2@50** | Rodilla $\rho=0,1$ (media, IC95, G/E/P) | `+10,6 [+6,2; +15,0]` `46/59/15` | `+10,5833 [+6,1667; +15,0417]` `46/59/15` | `+10,6 [+6,2; +15,0]` | `−0,017` / `−0,033` / `+0,042` | Exacto |
| **Tabla 2: vs NSGA2@50** | Rodilla $\rho=0,2$ (media, IC95, G/E/P) | `+11,7 [+8,4; +15,1]` `66/37/17` | `+11,7044 [+8,4038; +15,1128]` `66/37/17` | `+11,7 [+8,4; +15,1]` | `+0,004` / `+0,004` / `+0,013` | Exacto |
| **Tabla 2: vs NSGA2@50** | Cobertura HV (media, IC95, G/E/P) | `+4,3 [+3,6; +5,1]` `104/0/16` | `+4,3156 [+3,5927; +5,0544]` `104/0/16` | `+4,3 [+3,6; +5,1]` | `+0,016` / `−0,007` / `−0,046` | Exacto |
| **Tabla 2: vs NSGA2@50** | Interiores (media, IC95, G/E/P) | `+3,1 [+2,6; +3,7]` `99/9/12` | `+3,1167 [+2,5833; +3,6500]` `99/9/12` | `+3,1 [+2,6; +3,6]` | `+0,017` / `−0,017` / **`−0,050`** | Mitad exacta `3,65` redondeada hacia arriba a `3,7` |
| **Tabla 2: vs NSGA2@125** | Rodilla $\rho=0,1$ (media, IC95, G/E/P) | `−16,8 [−22,3; −11,3]` `16/33/71` | `−16,7917 [−22,2927; −11,2917]` `16/33/71` | `−16,8 [−22,3; −11,3]` | `+0,008` / `+0,007` / `+0,008` | Exacto |
| **Tabla 2: vs NSGA2@125** | Rodilla $\rho=0,2$ (media, IC95, G/E/P) | `−14,0 [−18,2; −9,6]` `22/14/84` | `−14,0003 [−18,2431; −9,6393]` `22/14/84` | `−14,0 [−18,2; −9,6]` | `−0,000` / `−0,043` / `−0,039` | Exacto |
| **Tabla 2: vs NSGA2@125** | Cobertura HV (media, IC95, G/E/P) | `−3,0 [−3,7; −2,3]` `26/0/94` | `−2,9694 [−3,6480; −2,3041]` `26/0/94` | `−3,0 [−3,6; −2,3]` | `+0,031` / **`+0,052`** / `−0,004` | **Doble redondeo:** `−3,6480` $\to$ `−3,65` (`summary.txt`) $\to$ `−3,7` |
| **Tabla 2: vs NSGA2@125** | Interiores (media, IC95, G/E/P) | `−3,7 [−4,4; −3,1]` `11/12/97` | `−3,7417 [−4,3667; −3,1250]` `11/12/97` | `−3,7 [−4,4; −3,1]` | `−0,042` / `+0,033` / `−0,025` | Exacto |
| **Tabla 3: Pórtico A** | CHVEI / Híb. / Dif [IC95] / $\Delta$HV | `5,0` / `17,5` / `+12,5 [+5,8; +19,2]` / `−2,3` | `5,00` / `17,50` / `+12,50 [+5,83; +19,17]` / `−2,30` | Idéntico | $\le 0,033$ | `14/14/2` en $\rho=0,1$ |
| **Tabla 3: Pórtico B** | CHVEI / Híb. / Dif [IC95] / $\Delta$HV | `22,5` / `25,8` / `+3,3 [−8,3; +13,4]` / `−1,8` | `22,50` / `25,83` / `+3,33 [−8,33; +13,354]` / `−1,79` | Idéntico | $\le 0,046$ | `8/16/6` en $\rho=0,1$ |
| **Tabla 3: Pórtico C** | CHVEI / Híb. / Dif [IC95] / $\Delta$HV | `13,3` / `26,0` / `+12,7 [+4,7; +20,7]` / `−3,1` | `13,33` / `26,00` / `+12,67 [+4,65; +20,67]` / `−3,13` | Idéntico | $\le 0,050$ | `18/8/4` en $\rho=0,1$ |
| **Tabla 3: Pórtico D** | CHVEI / Híb. / Dif [IC95] / $\Delta$HV | `9,2` / `13,3` / `+4,2 [−3,3; +13,3]` / `−3,3` | `9,17` / `13,33` / `+4,17 [−3,33; +13,33]` / `−3,27` | Idéntico | $\le 0,033$ | `5/21/4` en $\rho=0,1$ |
| **Texto: Ablación previa** | Cobertura HV `mix_A` / `mix_C` (RF, $B=50$) | `89,32` / `87,71` | `89,3175` / `87,7135` | `89,32` / `87,71` | `−0,003` / `+0,004` | Exacto sobre `runs.csv` (120 pares) |
| **Texto: Puntos adicionales** | Ganancia absoluta media en rodilla $\rho=0,1$ vs CHVEI | `~0,4` puntos | `0,3583` puntos (`+43` puntos netos en 120 corridas) | `0,4` | `−0,042` | Exacto a 1 decimal |

#### Tabla 3.2. Recálculo y corrección de «Evaluaciones que necesita NSGA-II para igualar a la propuesta en $B = 50$»

| Métrica | Pares con mejora post-inicio (`informativos / 120`) | Alcanzados en $\le 125$ (`censurados >125`) | Pre-corrección en `.log` (desde paso 1, 120 pares) | Reportada en informe (`median(reached)`, **sesgada**) | **Mediana condicional exacta de supervivencia** (incluye `>125`) | Mediana incondicional desde $B=20$ (los 120 pares) | **Cruce de curva media incondicional** (entero / interpolado) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rodilla $\rho=0,1$ | `55 / 120` (65 sin mejora) | `39` (`16` en `>125`) | `1,0` (`104/120`) | `67,0` | **`91,0`** (`+24,0` eval.) | **`20,0`** | **`79`** (`78,3`) |
| Rodilla $\rho=0,2$ | `82 / 120` (38 sin mejora) | `60` (`22` en `>125`) | `41,0` (`98/120`) | `70,5` | **`83,0`** (`+12,5` eval.) | **`62,0`** | **`87`** (`86,3`) |
| Cobertura HV | `120 / 120` (0 sin mejora) | `94` (`26` en `>125`) | `77,5` (`94/120`) | `77,5` | **`86,5`** (`+9,0` eval.) | **`86,5`** | **`84`** (`83,6`) |
| Interiores | `117 / 120` (3 sin mejora) | `106` (`11` en `>125`) | `75,0` (`109/120`) | `75,5` | **`83,0`** (`+7,5` eval.) | **`81,5`** | **`87`** (`86,6`) |

![Diagnósticos cuantitativos de la revisión independiente](figuras/diagnostico_revision.png)

---

## 4. Hallazgos

### Hallazgo 1 — Sesgo por censura a la derecha y por condicionamiento post-tratamiento en el cálculo de evaluaciones de igualación de NSGA-II
- **Severidad:** Importante.
- **Evidencia (verificada):**
  1. Los registros forenses muestran que las 480 trayectorias y `data/results/planar_oracle_suite_20261125.log` finalizaron a las `17:41:08` del `2026-11-25`, donde la línea `494` del `.log` imprimió `knee_0.1: 104/120, 1.0; knee_0.2: 98/120, 41.0; hv: 94/120, 77.5; interior: 109/120, 75.0`. Veintidós segundos después (`17:41:30`), se modificó `03_Ensayos_y_Modelado/tests/run_planar_oracle_suite.py` (líneas `229–245`) y se regeneró `summary.json` (`17:41:33`) sin alterar las trayectorias.
  2. La versión corregida (`run_planar_oracle_suite.py`, líneas `238` y `243–245`) aplica dos operaciones: primero descarta todo par donde `target <= val(focus, 20) + 1e-12` (línea `238`), y después calcula `reached = [n for n in need if n is not None]` seguido de `np.median(reached)` (líneas `243–245`).
- **Impacto en las conclusiones (verificado + inferencia):**
  - *Sesgo por censura a la derecha (líneas 243–245):* Al eliminar los pares `None` (aquellos en que `NSGA-II` necesitó **más de 125 evaluaciones** para igualar), `np.median(reached)` calcula la mediana sólo entre los casos «fáciles» que sí igualaron antes de 125. En cobertura de HV —donde los `120/120` pares mejoran sobre el inicio y no existe ambigüedad de filtrado—, la mediana verdadera de los 120 tiempos de cruce (dado que `94 > 60`, los lugares 60 y 61 están observados sin censura) es exactamente **`86,5` evaluaciones** y no `77,5` (por pórtico: A `91,0` vs `82,0`, B `93,0` vs `79,0`, C `93,5` vs `80,0`, D `74,5` vs `74,5`). En rodilla $\rho=0,1$ sobre los 55 pares filtrados (`39` alcanzados y `16` con `>125`), el valor central es el 28.º de 55 (**`91,0`**) y no el 20.º de 39 (`67,0`). Además, si menos del 50 % alcanzara el umbral dentro de 125, la fórmula actual devolvería un número $\le 125$ cuando la mediana verdadera sería $>125$.
  - *Condicionamiento post-tratamiento (línea 238):* En rodilla $\rho=0,1$, `anchor_CHVEI_f10` no obtiene ninguna mejora en las 30 consultas posteriores al inicio en **`65 de 120` pares (`54,2 %`)** (en el pórtico D, en `25 de 30` pares). En esos 65 pares `NSGA-II` ya iguala el valor final de la propuesta en $B=20$ (cero evaluaciones post-inicio requeridas), de modo que la mediana incondicional desde $B=20$ sobre los 120 pares es **`20`**. Condicionar en `target > val(20)` restringe la métrica al subconjunto favorable donde la propuesta tuvo éxito.
  - *Métrica insesgada de nivel agregado:* El cruce de la curva media incondicional de `NSGA-II` con la media de `anchor_CHVEI_f10@50` sobre los 120 pares no sufre ni selección post-tratamiento ni censura en $\le 125$, y se ubica entre **`79` y `87` evaluaciones** (`1,58×` a `1,74×` el presupuesto $B=50$).
- **Corrección sugerida (propuesta):** En `run_planar_oracle_suite.py` (líneas `243–245`), sustituir `np.median(reached)` por la mediana exacta de supervivencia tratando `None` como $+\infty$ (reportando `>125` si `len(reached) <= len(need)/2`), e informar conjuntamente el cruce de curvas medias sobre los 120 pares sin filtrar.

### Hallazgo 2 — Desviaciones del GP en `CHVEI` respecto a Loka et al. (2024): kernel isotrópico sobre dominio fuertemente anisotrópico y varianza marginal no estimada por MLE
- **Severidad:** Importante.
- **Evidencia (verificada):**
  1. En Loka et al. (2024, Apéndice 2, págs. 2153–2154, ecs. 35–38; verificado en `docs-local/extraccion-pdf/B24.paginas.json`), cada salida costosa se modela mediante un GP Matérn 5/2 con **ARD** (una escala de longitud $l_i$ por variable de diseño, $i=1,\dots,d$) y varianza de señal $\alpha$ optimizadas conjuntamente por máxima verosimilitud continua.
  2. En `03_Ensayos_y_Modelado/tests/orejon_chvei.py` (líneas `64–85`), `gp_predict` estandariza `y = (target - center) / scale` con la desviación estándar muestral `scale = std(target)`, fija implícitamente $\alpha = 1$ (en vez del estimador MLE perfilado $\hat{\alpha}(l) = \frac{1}{N} y^\top K_l^{-1} y$) y elige una única escala de longitud **isotrópica** en una rejilla de 9 valores (`[0,05..4,0]`).
  3. El análisis de varianza marginal sobre el oráculo completo (`verificacion.json`, `oracle_gene_variance_shares`) demuestra una anisotropía física de un orden de magnitud: las secciones de columna explican entre `54,2 %` y `57,7 %` de la varianza de $\mu$ (piso 2: `35,7–43,6 %`; piso 1: `13,7–18,5 %`), mientras que las vigas explican apenas entre `5,0 %` y `9,3 %` (`2,3–5,5 %` por piso), pese a contribuir fuertemente a la masa.
- **Impacto en las conclusiones (verificado + inferencia):**
  - En una sensibilidad sobre los 120 pares sustituyendo únicamente $\alpha=1$ por varianza MLE perfilada $\hat{\alpha}(l)$, la cobertura de rodilla $\rho=0,1$ de `CHVEI` sube de `12,50 %` a `14,58 %` y la diferencia pareada se estrecha en un tercio, de `+8,17 pp` a **`+5,46 pp [+1,58; +9,50]`** (`32/70/18`, aún significativa).
  - Al incorporar ARD (`l_1..l_4` + $\hat{\alpha}$) en las primeras 10 semillas (`40` pares), **`CHVEI` casi duplica su cobertura de rodilla** (`13,88 %` $\to$ **`24,50 %`**) y eleva su HV (`92,89 %` $\to$ `94,33 %`); sin embargo, `anchor_CHVEI_f10` con el mismo GP ARD también escala de `22,88 %` a **`40,88 %`** (diferencia pareada `+16,38 pp [+7,50; +26,25]`, costo de HV `−4,84 pp`). Por tanto, el GP isotrópico degradó sustancialmente el desempeño absoluto de ambos métodos con sustituto, pero no fabricó artificialmente la ventaja direccional del operador de ventana.
- **Corrección sugerida (propuesta):** Documentar en la tesis que el baseline evaluado corresponde a una adaptación isotrópica en rejilla de `CEHVI` sobre catálogo discreto (no idéntica al GP con ARD en Trieste de Loka et al.) e incorporar al menos MLE perfilada de $\alpha$ y ARD en campañas de mayor dimensión (14 genes en 3D).

### Hallazgo 3 — No independencia estadística de los 120 pares por reutilización exacta de inicios y semillas entre los cuatro pórticos
- **Severidad:** Importante.
- **Evidencia (verificada):**
  1. En `03_Ensayos_y_Modelado/config/geometria_20261103/gradient_v2.json` (clave `initial`), las listas de 20 índices iniciales son idénticas en A, B, C y D para las 30 semillas (`same_initial_across_frames_all_30_seeds = True`).
  2. En `03_Ensayos_y_Modelado/tests/run_planar_oracle_suite.py` (líneas `78`, `88`, `89` y `124`), las semillas de los generadores `rng(seed, step, role)` no incluyen el identificador del pórtico. Como resultado verificado: `random` consulta exactamente los mismos 50 `design_id` en A, B, C y D en `30/30` semillas; `anchor_CHVEI_f10` sortea exactamente la misma secuencia de ramas `knee`/`gap` en los 4 pórticos en `30/30` semillas; y `NSGA-II` presenta un índice de Jaccard medio de `0,223` en los 30 hijos post-inicio entre pórticos distintos de una misma semilla.
  3. La correlación media entre pórticos a lo largo de las 30 semillas para `anchor_CHVEI_f10 − CHVEI` es $r = 0,366$ en HV ($r = 0,481$ en el nivel de HV de la híbrida) y $r = 0,081$ en rodilla $\rho=0,1$.
- **Impacto en las conclusiones (verificado + inferencia):** El remuestreo simple de 120 pares en `boot_ci` (`run_planar_oracle_suite.py`, líneas `188–191`) supone independencia entre pares que en realidad forman **30 bloques de semilla** evaluados sobre **4 pórticos fijos**. Al recalcular mediante *cluster bootstrap* por bloques de semilla ($n=30$), los intervalos se ensanchan ligeramente pero conservan el signo en todas las conclusiones principales: rodilla $\rho=0,1$ pasa de `[+3,83; +12,67]` a **`[+3,71; +13,25]`** ($p_{\text{perm bloques}}=9,1\times 10^{-4}$), rodilla $\rho=0,2$ de `[+1,74; +8,22]` a **`[+1,54; +8,62]`**, y HV de `[−3,20; −2,06]` a **`[−3,51; −1,85]`**. No obstante, si se pretendiera inferir hacia una población general de pórticos tratando A–D como muestra aleatoria de $K=4$ estructuras ($t$ con $\text{gl}=3$), el IC95 en rodilla $\rho=0,1$ se amplía a **`[+0,03; +16,30]`**, rozando cero.
- **Corrección sugerida (propuesta):** Reportar el IC95 por bloques de semilla ($n=30$) como inferencia primaria sobre el banco fijo A–D, acotar el alcance inferencial a estos cuatro marcos sin extrapolar poblacionalmente, y en futuras campañas incorporar un código numérico de edificio en `SeedSequence([seed, frame_id, step, role])` y en el muestreo inicial.

### Hallazgo 4 — Construcción del frente de la media del GP sólo sobre candidatos no consultados (`avail`) y efecto de «excavación» del ancla
- **Severidad:** Importante.
- **Evidencia (verificada):**
  1. En `03_Ensayos_y_Modelado/tests/run_planar_oracle_suite.py` (líneas `77` y `86–95`), `Y = np.column_stack([cheap, mean])` y `front = front_indices(Y)` se calculan exclusivamente sobre `avail` (los diseños aún no consultados), omitiendo los diseños ya observados (`rows`).
  2. Luego, la ventana `[center - r_applied, center + r_applied]` calculada sobre ese frente residual (donde `n_eligible` tiene mediana `6` y mínimo `3`) se proyecta en la línea `94` sobre **todos** los candidatos disponibles en `avail`, produciendo un conjunto elegible `n_window` de **mediana `170` diseños y media `207,5`** (`IQR [125; 265]`, ~35 % del catálogo no consultado).
  3. En `659` de los `3 600` pasos post-inicio, `anchor_CHVEI_f10` consulta un diseño cuya masa coincide exactamente con el centro del ancla activa; al quedar excluido de `avail` en el paso siguiente, el frente residual pierde ese vértice («excavación del frente») y en **`310` de esos casos (`47,0 %`)** el ancla salta fuera de la ventana (`d > r_applied`), provocando el `40,4 %` de las `767` expansiones de radio observadas.
- **Impacto en las conclusiones (verificado + inferencia):** Este acoplamiento entre exclusión de `seen` y geometría del frente no invalida los resultados, pero modifica sustancialmente la dinámica declarada del radio. En una prueba diagnóstica construyendo el frente estimado sobre el catálogo completo (combinando respuestas exactas observadas en `seen` con predicciones GP en `avail` y restringiendo solo la elección final a `avail`), las expansiones caen de `767` a `332`, la cobertura de rodilla sube levemente (`20,67 %` $\to$ `21,67 %`), pero **el HV cae de `90,19 %` a `88,22 %` (`−4,60 pp` frente a `CHVEI`)**. Se infiere que la excavación del frente sobre `avail` actuó inadvertidamente como mecanismo de diversificación al desalojar el ancla de zonas ya muestreadas.
- **Corrección sugerida (propuesta):** Explicitar en la formulación algorítmica de la tesis que el frente estimado se construye sobre el subcatálogo remanente no evaluado $\mathcal{X}\setminus\mathcal{D}_t$ (y que la ventana en masa admite candidatos dominados en media pero con alta incertidumbre de GP), en lugar de describirlo genéricamente como el frente estimado global del sustituto.

### Hallazgo 5 — Asimetría de `chvei_reference = [1.1, 0.0]` antes de observar la masa mínima y mezcla de escalas en los parámetros de ventana
- **Severidad:** Menor.
- **Evidencia (verificada):**
  1. En `run_planar_oracle_suite.py` (líneas `67–71`), `chvei` recibe masa normalizada en `[0, 1]` con referencia `1,1`, pero $-\mu$ en unidades físicas crudas (`[-4,55; -1,74]`) con referencia `0,0`. Se demostró algebraica y numéricamente (`invariance_after_min_mass_observed_max_diff = 0,0`) que `ref_response` interviene únicamente en la primera franja $(-\infty, m_{\min,\text{obs}}]$; sin embargo, mientras no se ha observado el diseño más ligero (`cheap = 0`), `0,0` infla **`5,83×`** la mejora esperada de diseños ultraligeros respecto a un límite cercano al peor observado (`−1,8`), haciendo que `CHVEI` consulte el diseño de masa mínima en **`120/120` corridas en mediana en el paso `21`** (primer paso activo), frente a `104/120` en mediana en el paso `25` para `anchor_CHVEI_f10`.
  2. En `src/experiments/geometry_ablation.py` (líneas `691–693` y `717`) invocado con `cheap_min=0.0, cheap_max=1.0`, `r_init = 0,25` y `r_max = 0,50` se escalan con el rango del catálogo (`1,0`), mientras que `region_floor = 0,10 * np.ptp(front_cheap)` se escala con el rango barato del frente estimado residual (en el pórtico A, incluso el frente verdadero abarca `0,8774` del catálogo y el frente estimado suele abarcar `0,65–0,75`, dando pisos efectivos de `~0,068`).
- **Impacto en las conclusiones:** No existe fuga del oráculo (precisamente `0,0` evita usar `reference_*.json`) y el efecto neto sobre HV en la franja ligera `[0; 0,25]` es pequeño (`−0,19 pp`, Panel a de la figura diagnóstica).
- **Corrección sugerida (propuesta):** Documentar ambas decisiones de escala en la metodología; si en problemas sin cota física natural en $f_2$ se requiere referencia libre de oráculo, usar el peor valor observado más margen dinámico.

### Hallazgo 6 — Configuración de `NSGA-II` a $B=50$ con `pop_size = 20` (1,5 generaciones)
- **Severidad:** Menor.
- **Evidencia (verificada):** En `run_planar_oracle_suite.py` (líneas `115–138`), con `n_initial = 20` y `pop_size = 20`, a $B=50$ `NSGA-II` solo ejecuta una generación completa (`21..40`), aplica `environmental_selection` por primera vez en la evaluación `40` y evalúa media generación adicional (`41..50`). Esto explica que `NSGA2@50` obtenga menor HV (`85,88 %`) que `random@50` (`87,65 %`).
- **Impacto en las conclusiones (verificado):** En la sensibilidad de la sección 6.1, reducir `pop_size` a `10` con `mutation_prob = 0,25 = 1/d` (conservando exactamente los mismos 20 diseños iniciales y seleccionando los 10 mejores padres por dominancia/hacinamiento en $B=20$, completando **3 generaciones** hasta $B=50$) eleva a `NSGA-II@50` de `10,08 %` a **`12,67 %`** en rodilla $\rho=0,1$ y de `85,88 %` a **`87,26 %`** en HV. Aun frente al mejor `NSGA-II` afinado, `anchor_CHVEI_f10@50` mantiene una ventaja amplia y estadísticamente significativa (`+8,00 pp [+3,75; +12,42]` en rodilla $\rho=0,1$ y `+2,93 pp [+2,22; +3,65]` en HV). La conclusión cualitativa no cambia.
- **Corrección sugerida (propuesta):** Reportar en la tesis el matiz de que `pop_size = 20` limita a `NSGA-II` a 1,5 generaciones en $B=50$ (explicando su desempeño inferior al muestreo aleatorio en HV) y mencionar que con `pop_size = 10` la ventaja del sustituto persiste.

### Hallazgo 7 — Sesgo hacia baja masa de la rodilla por cuerda en frentes escalonados (B, C, D) y dos discrepancias menores de doble redondeo
- **Severidad:** Menor.
- **Evidencia (verificada):**
  1. En los frentes verdaderos de B, C y D, `find_knee_point_index` (`src/optimization/geometry.py`, líneas `95–123`) sitúa la rodilla en $Z_f = (0,149;\ 0,661)$, $(0,145;\ 0,703)$ y $(0,116;\ 0,671)$ debido a un escalón abrupto de ductilidad al incrementar columnas en el extremo ligero; estas regiones $\rho=0,1$ tienen **intersección vacía ($\text{Jaccard}=0,0$)** con la región de compromiso equilibrado $L_2$/Nash situada hacia el centro del frente ($z_1 \in [0,35;\ 0,39],\ z_2 \in [0,43;\ 0,47]$).
  2. En la Tabla 2 del informe (`04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md`, líneas `50–51`), dos límites de IC95 difieren en `0,1` del redondeo directo de `summary.json`: `−3,6480` se publicó como `−3,7` (vía `−3,65` en `summary.txt`) y `+3,6500` como `+3,7`.
- **Impacto en las conclusiones:** Bajo compromiso equilibrado $L_2$/Nash, la ventaja de `anchor_CHVEI_f10` sobre `CHVEI` no desaparece sino que aumenta a **`+11,10 pp [+7,67; +14,50]`** (sección 6.3). Los dos redondeos no afectan ninguna interpretación.
- **Corrección sugerida (propuesta):** Redondear tablas directamente desde `summary.json` y discutir en el análisis estructural que la máxima distancia a la cuerda en catálogos discretos puede señalar codos locales de baja masa distintos del punto de mínima distancia al ideal.

---

## 5. Amenazas a la validez

### 5.1. Validez interna (aislamiento del oráculo, presupuesto y cronología de $\phi = 0,10$)
- **Ausencia de fugas del oráculo (verificada):** Mediante una prueba canario que envenenó con `NaN` los `605` valores de `mu` no consultados al inicio y anuló `lower`, `span`, `hv_ref`, `front_keys`, `knee`, `regions` y `extremes`, revelando únicamente la entrada consultada en cada llamada a `query(i)`, los cuatro métodos reprodujeron el `100 %` de sus trayectorias (`575` `NaN` intactos al final en $B=50$ y `500` en $B=125$). No existe fuga de `reference_*.json` ni del frente verdadero hacia ningún selector, ni consultas duplicadas (`len(ids) == len(set(ids))` en las `480` corridas). Se anota únicamente que, a diferencia de `geometry_ablation.worker` (aislado por proceso), `run_planar_oracle_suite.py` pasa el diccionario `data` en memoria por convención.
- **Trazabilidad de $\phi = 0,10$ (verificada + límite documental):** La secuencia en `CONTEXTO.md`, los archivos `loka_suite_20261124_piso.json` (modificado `2026-11-23 20:35:44`) y `planar_oracle_suite_20261125.json` (`2026-11-25 17:39:17`, con `anchor_CHVEI_f10` como única variante híbrida) son coherentes con que $\phi=0,10$ se eligió sobre BNH/SRN y llegó fijo a este banco. Además, la sensibilidad post-hoc en la sección 6.4 muestra que $\phi=0,10$ ni siquiera es el máximo empírico en el banco 2D ($\phi=0,05$ alcanza `21,25 %` frente a `20,67 %`). **No obstante, dado que ningún archivo de las campañas del 23 al 25 de noviembre cuenta con commits en Git ni registro externo sellado, la cronología declarada y la ausencia de pruebas exploratorias previas no pueden certificarse únicamente a partir de los archivos locales.**

### 5.2. Validez de constructo (métrica de rodilla, circularidad y mecanismo del costo en HV)
- **Circularidad:** Aunque la métrica principal emplea la misma definición de cuerda que la rama `knee` del selector (`5/8` de los pasos), la ventaja se mantiene bajo cuatro definiciones independientes de compromiso ($\rho=0,1$: Utopía $L_2$ `+11,10 pp`, Nash `+11,10 pp`, Tchebycheff $L_\infty$ `+7,07 pp`, utilidad marginal lineal de Branke `+6,61 pp`; todas con $p_{\text{Wilcoxon}} < 0,01$). Con $\rho=0,2$ bajo Branke EMU, el intervalo roza cero (`+3,41 pp [−0,003; +6,89]`, $p=0,073$).
- **Mecanismo interno verificado (`3 600` pasos activos de `anchor_CHVEI_f10`):**
  - *Ramas:* `requested` = `2 264` `knee` (`62,89 %`, nominal `62,5 %`) y `1 336` `gap` (`37,11 %`, nominal `37,5 %`); `effective` = idéntico (`2 264` / `1 336`), con **`0` respaldos (`fallback = None` en `3 600 / 3 600`)** porque los frentes de la media del GP siempre tuvieron $\ge 3$ puntos y algún bolsillo no convexo $>10^{-12}$.
  - *Reglas base del radio:* `initial_radius` en `120` pasos (`3,33 %`, paso 21 de cada corrida; `0` reinicios), `anchor_stable_contract` ($\times 0,5$) en `2 030` (`56,39 %`), `anchor_left_window_expand` ($\times 2,0$) en `767` (`21,31 %`) y `anchor_moved_keep` en `683` (`18,97 %`).
  - *Pisos y topes efectivos:* El piso de región $\phi=0,10$ (`+floor_region`) actuó en **`1 062` pasos (`29,50 %`)**, el piso de 3 diseños del frente (`+floor_min_eligible`) en **`286` pasos (`7,94 %`)**, y la saturación `+saturated_r_max` ($r=0,50$) en `29` pasos (`0,81 %`); en `2 223` pasos (`61,75 %`) el radio propuesto se aplicó sin recorte. El radio aplicado tuvo mediana `0,115` (`IQR [0,081; 0,183]`, media `0,145`).
  - *Regla de mejora esperada nula:* **`0` de `3 600` pasos** cayeron en `no_improvement_max_mean` (tanto en `anchor_CHVEI_f10` como en `CHVEI`, el `100 %` de las adquisiciones tuvo `CHVEI > 0`).
  - *Explicación espacial exacta del costo de `−2,62 pp` en HV:* Al descomponer aditivamente el HV normalizado sobre el eje de masa en tres franjas (`[0; 0,25]`, `[0,25; 0,75]` y `[0,75; 1,10]`, Panel a de la figura), la diferencia `anchor_CHVEI_f10 − CHVEI` es **`−0,19 pp`** en la zona ligera, **`−0,03 pp`** en la zona central de compromiso y **`−2,40 pp` (`91,5 %` de la pérdida total)** en la zona pesada de máxima ductilidad (`F[-1]` exacto recuperado en `9/120` corridas vs `19/120` en `CHVEI`). Concentrar la ventana alrededor de `knee` y `gap` (centros típicos en `[0,12; 0,58]`) deja subexplorada la cola pesada `[0,75; 1,00]`, cuya franja domina el extremo superior derecho respecto a $(1,1;\ 1,1)$.

### 5.3. Validez de conclusión estadística (discreción, empates, agrupamiento y multiplicidad)
- **Discreción y empates:** Con regiones de `4` o `5` puntos, cada corrida solo admite saltos de `25 %` o `20 %`. En `anchor_CHVEI_f10 − CHVEI` ($\rho=0,1$) hay `59/120` empates (`49,2 %`, mediana de la diferencia `0,0 %`). Pese a ello, las pruebas pareadas exactas libres de supuestos distribucionales confirman contundentemente el resultado agregado: prueba exacta binomial de signos sobre los 61 pares no empatados (`45` vs `16`) con $p = \mathbf{2,64\times 10^{-4}}$; prueba de rangos con signo de Wilcoxon ($W^+=1410,\ W^-=481,\ z=3,38$) con $p = \mathbf{7,25\times 10^{-4}}$; y permutación de signos por bloques de semilla ($n=30$) con $p = \mathbf{9,10\times 10^{-4}}$. Conviene reportar Wilcoxon y signos junto al bootstrap debido a la asimetría discreta y a la masa de probabilidad en cero.
- **Heterogeneidad y multiplicidad por pórtico:** La heterogeneidad entre los cuatro pórticos en $\rho=0,1$ es baja-moderada ($Q=3,99,\ \text{gl}=3,\ I^2=24,8 \%,\ F_{3,116}=1,30$). Al corregir por multiplicidad (Holm–Bonferroni sobre los 4 pórticos), la ventaja sigue siendo estadísticamente significativa en **A** ($p_{\text{perm,Holm}}=0,0123$, $p_{\text{Wilc,Holm}}=0,0125$) y en **C** ($p_{\text{perm,Holm}}=0,0274$, $p_{\text{Wilc,Holm}}=0,0351$), mientras que en **B** ($p_{\text{Holm}}=1,00$) y **D** ($p_{\text{Holm}}=1,00$) es indistinguible de cero. En los tres contrastes globales prerregistrados (`vs CHVEI@50`, `vs NSGA2@50`, `vs NSGA2@125`), todos superan Holm–Bonferroni con $p < 0,003$.

### 5.4. Validez externa y coherencia con campañas previas
- **Cruce pareado con la ablación 2D previa (`geometria_gradient_v2_run`):** Sobre exactamente los mismos `120` pares `(pórtico, semilla)`, `anchor_CHVEI_f10@50` (`90,19 %` HV; `20,67 %` rodilla $\rho=0,1$) supera de forma pareada tanto a `mix_A` con RF (`89,32 %` HV, dif. **`+0,88 pp [+0,31; +1,43]`**, `72/0/48`; `16,21 %` en rodilla, dif. **`+4,46 pp`**) como a `mix_C` con RF (`87,71 %` HV, dif. **`+2,48 pp [+1,91; +3,05]`**, `91/0/29`; `17,96 %` en rodilla, dif. **`+2,71 pp`**), `knee100` (`85,69 %` HV; `12,92 %` rodilla) y `gap100` (`85,46 %` HV; `18,17 %` rodilla). Nótese un hecho relevante no destacado en el informe original: en rodilla $\rho=0,1$, incluso `mix_A` (`16,21 %`) y `mix_C` (`17,96 %`) con RF superaban a `CHVEI` isotrópico sin ventana (`12,50 %`), porque `CHVEI` global distribuye su presupuesto reducido hacia los extremos del frente para maximizar HV (`92,82 %`).
- **Explicación verificada de la diferencia en costo de HV respecto a BNH/SRN (`−2,62 pp` vs `−0,12` a `−0,15 pp`):** Dos factores cuantificables explican la brecha:
  1. *Geometría del punto de referencia:* Expresados en unidades normalizadas del frente verdadero $[0,1]^2$, los puntos de referencia de Loka et al. se ubican en **`(1,10; 2,09)` para BNH** y **`(3,68; 1,90)` para SRN**, frente a `(1,10; 1,10)` en el banco 2D. Por ello, el **`51,6 %` del HV verdadero en BNH** y el **`88,5 %` en SRN** corresponden a un rectángulo de fondo fuera de $[1,1;\ 1,1]$ dominado trivialmente por cualquier solución central, lo que comprime mecánicamente las diferencias porcentuales de HV entre `2,1×` y `8,7×`. Al recalcular BNH y SRN con referencia apretada `[1,1; 1,1]` y `30` pasos post-iniciales ($B=53$), el costo en HV de `anchor_CHVEI_f10` sube de `−0,15 pp` a **`−0,63 pp` en BNH** y de `−0,12 pp` a **`−0,32 pp` en SRN**.
  2. *Saturación, dimensionalidad y anisotropía:* En BNH/SRN ($d=2$, polinomios suaves), a 30 pasos post-inicio `CHVEI_C` ya alcanza `98,9 %` y `97,2 %` del HV apretado; en los pórticos 2D ($d=4$ discreto, anisotropía columna/viga 10× con GP isotrópico), `CHVEI@50` está en `92,82 %`, lejos de la saturación, por lo que desviar consultas de la cola `[0,75; 1,00]` hacia el centro tiene un costo marginal real (`−2,40 pp`).
- **Límites de generalización al caso 3D:** Este banco tiene `4` genes discretos, catálogo enumerable de `625` diseños (optimización interna exacta de la adquisición) y `0 %` de censura física. En los pórticos 3D (`14` genes, $5^{14} \approx 6,1\times 10^9$ diseños, censura pospico documentada de `65–95 %` en `CONTEXTO.md`), la maximización exhaustiva del catálogo no es viable y la conversión temporal citada en el informe (`20–30 min` a `~60 s/pushover`) es una ilustración condicional que presupone mantener la misma ventaja muestral bajo `14` variables y censura, lo cual aún no está demostrado.

---

## 6. Sensibilidades adicionales (separadas de la campaña principal)

Todas las pruebas siguientes se ejecutaron exclusivamente como controles de auditoría en memoria/archivos dentro de `docs-local/revision-oraculo-2d/`, sin modificar la campaña original.

### 6.1. Sensibilidad de hiperparámetros y tamaño de población de `NSGA-II` (120 pares)

| Configuración de `NSGA-II` | Generaciones post-inicio a $B=50$ | Rodilla $\rho=0,1$ @50 (%) | Híbrida@50 − NSGA-II@50 ($\rho=0,1$) [IC95] | HV @50 (%) | Híbrida@50 − NSGA-II@50 (HV) [IC95] | HV @125 (%) |
|---|---:|---:|---|---:|---|---:|
| **Campaña original (`pop=20, mut=0,20, init=20`)** | 1,5 | 10,08 | `+10,58 [+6,17; +15,04]` | 85,88 | `+4,32 [+3,59; +5,05]` | 93,16 |
| `pop=10, mut=0,20, init=20` (élite 10 en $B=20$) | 3,0 | 10,17 | `+10,50 [+6,08; +14,96]` | 87,07 | `+3,13 [+2,37; +3,86]` | 93,76 |
| `pop=10, mut=0,25, init=20` (élite 10 en $B=20$) | 3,0 | **12,67** | **`+8,00 [+3,75; +12,42]`** | 87,26 | **`+2,93 [+2,22; +3,65]`** | **93,97** |
| `pop=10, mut=0,35, init=20` (élite 10 en $B=20$) | 3,0 | 10,46 | `+10,21 [+5,83; +14,58]` | 86,88 | `+3,31 [+2,57; +4,05]` | 93,87 |
| `pop=6, mut=0,25, init=20` (élite 6 en $B=20$) | 5,0 | 10,88 | `+9,79 [+5,29; +14,25]` | **87,42** | `+2,77 [+2,05; +3,50]` | 93,49 |
| `pop=10, mut=0,25, init=10` (4 gen. desde `init[:10]`) | 4,0 | 10,96 | `+9,71 [+5,08; +14,33]` | 86,01 | `+4,18 [+3,37; +4,98]` | 93,88 |

### 6.2. Sensibilidad a la especificación del GP en `CHVEI` y `anchor_CHVEI_f10`

| Variante de sustituto GP | Pares | `CHVEI` $\rho=0,1$ (%) | Híbrida $\rho=0,1$ (%) | Dif. $\rho=0,1$ [IC95] (G/E/P) | `CHVEI` HV (%) | Híbrida HV (%) | Dif. HV (pp) |
|---|---:|---:|---:|---|---:|---:|---:|
| **Original isotrópico ($\alpha=1$ muestral)** | 120 | 12,50 | 20,67 | `+8,17 [+3,83; +12,67]` (45/59/16) | 92,82 | 90,19 | `−2,62` |
| Isotrópico con varianza MLE perfilada $\hat{\alpha}(l)$ | 120 | 14,58 | 20,04 | `+5,46 [+1,58; +9,50]` (32/70/18) | 92,90 | 90,24 | `−2,66` |
| Original isotrópico (submuestra primeras 10 semillas) | 40 | 13,88 | 22,88 | `+9,00 [+2,13; +16,13]` (14/22/4) | 92,89 | 89,15 | `−3,74` |
| **Matérn 5/2 con ARD ($l_1..l_4$ + $\hat{\alpha}$, Loka ec. 35)** | 40 | **24,50** | **40,88** | **`+16,38 [+7,50; +26,25]`** (18/17/5) | **94,33** | **89,49** | **`−4,84`** |

### 6.3. Sensibilidad a definiciones alternativas de la rodilla verdadera (120 pares, trayectorias fijas)

| Definición de punto de compromiso en $Z_f \in [0,1]^2$ | `CHVEI` $\rho=0,1$ (%) | Híbrida $\rho=0,1$ (%) | Híbrida − `CHVEI` ($\rho=0,1$) [IC95] | G/E/P | $p_{\text{Wilcoxon}}$ | Híbrida − `CHVEI` ($\rho=0,2$) [IC95] |
|---|---:|---:|---|---|---:|---|
| **Cuerda extrema (original de campaña)** | 12,50 | 20,67 | `+8,17 [+3,88; +12,71]` | 45/59/16 | `7,25e-4` | `+4,99 [+1,61; +8,21]` |
| Distancia euclídea mínima al ideal $(0,0)$ (`utopia_l2`) | 13,19 | 24,29 | **`+11,10 [+7,67; +14,50]`** | 51/62/7 | `9,45e-8` | `+6,91 [+4,44; +9,50]` |
| Compromiso min-máx de Tchebycheff (`tchebycheff_linf`) | 14,06 | 21,13 | `+7,07 [+3,90; +10,25]` | 40/71/9 | `1,21e-4` | `+7,10 [+4,73; +9,41]` |
| Producto de Nash desde el nadir $(1,1)$ (`nash_product`) | 13,19 | 24,29 | **`+11,10 [+7,67; +14,51]`** | 51/62/7 | `9,45e-8` | `+6,91 [+4,40; +9,47]` |
| Utilidad marginal lineal esperada interior (Branke, 2004) | 18,39 | 25,00 | `+6,61 [+2,03; +11,32]` | 39/64/17 | `9,72e-3` | `+3,41 [−0,003; +6,89]` |

### 6.4. Sensibilidad al piso de radio $\phi$ y a la excavación del frente estimado (120 pares)

| Variante evaluada ($B=50$) | Rodilla $\rho=0,1$ (%) | Dif. vs `CHVEI` [IC95] | Rodilla $\rho=0,2$ (%) | Dif. vs `CHVEI` [IC95] | HV (%) | Dif. HV vs `CHVEI` |
|---|---:|---|---:|---|---:|---:|
| `anchor_CHVEI` sin piso de región ($\phi=0,00$) | 21,08 | `+8,58 [+4,04; +13,17]` | 22,06 | `+5,16 [+1,85; +8,45]` | 90,06 | `−2,76` |
| `anchor_CHVEI_f05` ($\phi=0,05$) | 21,25 | `+8,75 [+4,38; +13,29]` | 22,46 | `+5,56 [+2,37; +8,77]` | 89,91 | `−2,91` |
| **`anchor_CHVEI_f10` ($\phi=0,10$, campaña principal)** | **20,67** | **`+8,17 [+3,83; +12,67]`** | **21,89** | **`+4,99 [+1,74; +8,22]`** | **90,19** | **`−2,62`** |
| `anchor_CHVEI_f20` ($\phi=0,20$) | 18,42 | `+5,92 [+1,67; +10,25]` | 21,21 | `+4,31 [+1,16; +7,46]` | 90,41 | `−2,41` |
| Frente completo sin excavar `seen` ($\phi=0,10$) | 21,67 | `+9,17` | 23,27 | `+6,37` | **88,22** | **`−4,60`** |

---

## 7. Dictamen por conclusión

Evaluación individual de las cinco interpretaciones formuladas en la sección «Interpretación» de `04_Analisis_y_Discusion/Oraculo_2D_Hibrida_CHVEI_NSGA2_20261125.md` (líneas `75–82`):

| # | Conclusión original resumida | Dictamen | Justificación en una línea |
|---|---|---|---|
| **1** | Se confirma la hipótesis principal fijada antes de correr (`+8,2 pp` frente a `CHVEI` y `+10,6 pp` frente a `NSGA-II` en $\rho=0,1$, y también en $\rho=0,2$). | **Se sostiene con matices** | Las ganancias se verifican exactamente y resisten remuestreo por bloques de semilla, pruebas no paramétricas y cuatro definiciones externas de rodilla, pero la fijación previa de $\phi=0,10$ no es certificable solo con archivos sin historial Git y la magnitud exacta depende de la especificación del GP (`+5,5 pp` con MLE de varianza; `+16,4 pp` con ARD). |
| **2** | El efecto absoluto es modesto (`~0,4` puntos adicionales por corrida), la mitad de los pares empata y la ventaja es clara en A y C pero no significativa en B y D. | **Se sostiene** | La ganancia neta media es exactamente `0,36` puntos de rodilla por corrida con `49,2 %` de empates (`59/120`), manteniéndose significativa tras corrección de Holm–Bonferroni en A ($p=0,012$) y C ($p=0,027$) y nula en B y D ($p=1,00$). |
| **3** | El costo en HV (`−2,6 pp` vs `0,05–0,2 pp` en BNH/SRN) proviene de restar exploración al resto de un frente discreto de ~30 puntos; aun así supera el HV de las mezclas con RF previas e iguala los puntos interiores de `CHVEI`. | **Se sostiene** | El `91,5 %` de la pérdida (`−2,40` de `−2,62 pp`) ocurre en la franja pesada/dúctil `[0,75; 1,10]` (mientras BNH/SRN estaban amortiguados en `52–88 %` por referencias lejanas y saturación), la híbrida supera en pareo exacto a `mix_A` (`+0,88 pp`) y `mix_C` (`+2,48 pp`), e iguala en interiores a `CHVEI` (`6,13` vs `6,20`, $p=0,73$). |
| **4** | Frente a `NSGA-II` a igual presupuesto gana en todo; `NSGA-II` necesita en mediana `67–78` evaluaciones (`1,3–1,6×`) para igualarla, a `125` la supera en todo, y `20–30` evaluaciones equivalen a `20–30 min` en 3D. | **Se sostiene con matices** | La superioridad en $B=50$ (aun frente a `NSGA-II` con `pop_size=10`) y la inversión en $B=125$ se confirman, pero la mediana `67–78` está subestimada por excluir los pares censurados `>125` (**corregida: `83–91` condicional o `79–87` por cruce de curva media**, y `20` incondicional en $\rho=0,1$ por `65/120` pares sin mejora), y el ahorro en 3D es sólo una proyección condicional no demostrada bajo 14 variables y censura. |
| **5** | Formulación defendible para la tesis: el operador de región desplaza la adquisición hacia la zona de compromiso con un costo global medible y dependiente del pórtico, sin ser una mejora uniforme sobre `CHVEI`. | **Se sostiene** | La evidencia empírica respalda de forma transparente un compromiso diseño-específico entre densidad local en la región de rodilla y cobertura del extremo de máxima ductilidad, plenamente defendible en una tesis de pregrado si se incorporan las correcciones estadísticas señaladas. |

---

## 8. Recomendaciones

### 8.1. Para la redacción de la tesis y del capítulo de análisis
1. **Corregir la métrica de igualación de `NSGA-II`:** Reemplazar la mediana truncada sobre pares alcanzados (`67–78`) por dos indicadores complementarios y libres de sesgo: (i) el **cruce de las curvas medias incondicionales** sobre los 120 pares (`79` evaluaciones en rodilla $\rho=0,1$, `87` en $\rho=0,2$, `84` en HV y `87` en interiores), y (ii) la **mediana condicional exacta de supervivencia** incluyendo los pares censurados `>125` (`91,0`, `83,0`, `86,5` y `83,0`), declarando explícitamente que en `65/120` corridas la propuesta no incrementó la cobertura inicial de rodilla $\rho=0,1$.
2. **Adecuar la inferencia estadística a la estructura experimental:** Reportar como intervalo principal el *bootstrap* por bloques de semilla ($n=30$) acompañado de las pruebas pareadas de signos y de rangos con signo de Wilcoxon (más informativas ante ~50 % de empates), aplicar Holm–Bonferroni al desagregar por pórtico y declarar que la inferencia es condicional a los cuatro pórticos estudiados (A–D).
3. **Precisar la descripción algorítmica y el alcance de los competidores:** Explicitar que (i) el frente estimado se construye sobre el catálogo aún no evaluado (`avail`) y la ventana filtra en masa sobre todo `avail` (`mediana = 170` diseños), (ii) el sustituto implementa un GP Matérn 5/2 isotrópico en rejilla (distinto del GP con ARD de Loka et al., 2024), (iii) la diferencia en costo de HV respecto a BNH/SRN se explica por la lejanía del punto de referencia de Loka y la menor saturación a $B=50$, y (iv) corregir los dos bordes de IC95 con doble redondeo en la Tabla 2 (`−3,6` en lugar de `−3,7` para HV vs `NSGA2@125`; `+3,6` o mantener criterio explícito de redondeo comercial en `+3,65` para interiores vs `NSGA2@50`).
4. **Declarar con rigor la trazabilidad documental:** Indicar que $\phi=0,10$ provino del estudio previo en BNH/SRN, añadiendo una tabla de sensibilidad ($\phi \in \{0; 0,05; 0,10; 0,20\}$) que demuestra estabilidad de las conclusiones sin reclamar prerregistro formal verificable por terceros.

### 8.2. Para la siguiente campaña (extensión 3D o cierre experimental)
1. **Incorporar ARD y varianza MLE perfilada en el GP:** Con `14` variables de columnas y vigas en 3D, la anisotropía entre elementos estructurales es crítica; en el banco 2D, pasar de un kernel isotrópico a ARD casi duplicó la cobertura de rodilla tanto de `CHVEI` (`13,9 %` $\to$ `24,5 %`) como de `anchor_CHVEI_f10` (`22,9 %` $\to$ `40,9 %`).
2. **Desacoplar semillas entre estructuras y fijar trazabilidad criptográfica previa:** Incluir un identificador entero del pórtico/edificio en `SeedSequence` (tanto para el diseño inicial como para `rng`), y registrar un commit en Git del archivo de configuración y del script de análisis **antes** de lanzar las simulaciones.
3. **Incluir un competidor `NSGA-II` con tamaño de población acorde al presupuesto corto:** En presupuestos del orden de $B=50\text{--}100$, evaluar `pop_size = 10` (permitiendo $\ge 3$ generaciones elitistas tras la inicialización) evita subestimar la capacidad evolutiva a bajo presupuesto.
4. **Definir de antemano el criterio de compromiso sin oráculo exhaustivo en 3D:** Dado que en 3D no existirá frente exhaustivo de $5^{14}$ diseños y que la regla de cuerda puede desplazarse hacia escalones ligeros de baja ductilidad, conviene evaluar complementariamente distancia normalizada al punto utópico empírico de la unión observada.
