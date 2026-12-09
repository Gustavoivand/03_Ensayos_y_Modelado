# Ablación decisiva de la ventana en el banco 2D con oráculo

Fecha 2026-11-25. Campaña prerregistrada que cierra la línea de la ventana centrada en el ancla.

## Prerregistro

- **Procedencia.** La configuración (`03_Ensayos_y_Modelado/config/window_ablation_2d.json`), el ejecutor (`tests/run_window_ablation_2d.py`), el GP (`src/ml/gp_ard.py`) y el resto del código se registraron en el commit `0f8cfe0` de la rama `ablacion-ventana-2d` del repositorio `03_Ensayos_y_Modelado` **antes** de la ejecución.
- **Bloqueo.** El ejecutor se niega a lanzar la campaña principal si hay entradas sin commit. `provenance.json`, en la carpeta de resultados, guarda el commit y los hashes SHA-256.
- **Pregunta.** ¿La ley de radio adaptativa aporta frente a una ventana de radio fijo alrededor del mismo ancla? ¿Y la ventana aporta frente a CHVEI global cuando el sustituto está bien especificado?
- **Brazos.** Todos los que usan sustituto comparten el mismo GP Matérn 5/2 con ARD y varianza por máxima verosimilitud, y eligen el máximo de CHVEI (Loka et al., 2024); entre los brazos de ventana solo cambia la regla del radio.

| Brazo | Descripción |
|---|---|
| `CHVEI_ard` | CHVEI global |
| `win_adapt` | Ventana en el ancla con radio adaptativo (×2 / ×½) y piso φ = 0,10 |
| `win_fixed25` | Mismo ancla, radio fijo 0,25 (el radio inicial de `win_adapt`) |
| `win_fixed10` | Mismo ancla, radio fijo 0,10 |
| `NSGA2` | NSGA-II directo, población 10, mutación 0,25, hasta 125 evaluaciones |
| `random` | Muestreo uniforme del catálogo |

- **Diseño.** 4 pórticos × 30 semillas nuevas = 120 pares. Los inicios (20 diseños) y los flujos aleatorios se generan por (semilla, pórtico), así que no se comparten entre pórticos. B = 50. No se ejecutó ningún pushover nuevo.
- **Métrica principal.** Cobertura de la región de rodilla por cuerda con ρ = 0,1 a B = 50.
- **Contrastes:**
  - P1: `win_adapt − win_fixed25`;
  - P2: `win_adapt − win_fixed10`;
  - P3: `win_adapt − CHVEI_ard`.
- **Inferencia.** IC95 remuestreando semillas completas; p por permutación de signos por bloque, ajustado por Holm; Wilcoxon y prueba de signos como apoyo.
- **Regla de decisión.** La ley de radio se respalda solo si P1 y P2 son positivos y significativos.
- **Ejecución.** 720 trayectorias en 125 s. Pruebas 23/23. Resultados en `data/results/window_ablation_2d_20261125/` (`summary.txt`, `summary.json`, `provenance.json` y una trayectoria por corrida).

## Resultados

Medias a B = 50 (NSGA-II también a 125), en porcentaje; los interiores, en número:

| Brazo | Rodilla cuerda ρ=0,1 | Rodilla cuerda ρ=0,2 | Rodilla utopía ρ=0,1 | Cobertura HV | Interiores |
|---|---:|---:|---:|---:|---:|
| random | 8,25 | 7,45 | 8,26 | 86,21 | 2,26 |
| NSGA-II @50 | 8,92 | 9,01 | 11,36 | 86,64 | 2,95 |
| CHVEI_ard | 26,29 | 27,07 | 21,32 | **94,57** | 8,12 |
| win_adapt | 28,54 | 29,32 | 28,12 | 90,41 | 7,21 |
| win_fixed25 | **30,04** | **31,16** | 24,47 | 92,71 | **8,25** |
| win_fixed10 | 27,92 | 29,84 | **28,29** | 89,94 | 7,35 |
| NSGA-II @125 | 38,25 | 34,72 | 38,92 | 94,34 | 10,02 |

Contrastes prerregistrados (rodilla por cuerda ρ = 0,1):

| Contraste | Media [IC95 por bloques] | p por bloques | p Holm | p Wilcoxon | G/E/P |
|---|---|---:|---:|---:|---|
| P1 adapt − fixed25 | −1,50 [−6,42; +3,33] | 0,570 | 1,000 | 0,893 | 34/50/36 |
| P2 adapt − fixed10 | +0,62 [−4,17; +5,46] | 0,817 | 1,000 | 0,951 | 35/52/33 |
| P3 adapt − CHVEI_ard | +2,25 [−2,42; +7,00] | 0,376 | 1,000 | 0,269 | 32/59/29 |

**Decisión según la regla prerregistrada: la ley de radio no está respaldada.** Tampoco hay diferencia significativa entre la ventana y CHVEI global en la métrica principal.

Secundarias destacadas (media [IC95 por bloques]):
- **`win_adapt − CHVEI_ard`:**
  - cobertura HV: −4,15 [−4,71; −3,61], 9/0/111;
  - rodilla por utopía ρ = 0,1: +6,81 [+2,18; +11,42];
  - rodilla por utopía ρ = 0,2: +5,94 [+2,80; +9,34].
- **`win_adapt − win_fixed25`:** HV −2,29 [−2,79; −1,84]. La ventana fija ancha conserva más HV sin perder rodilla.
- **Frente a NSGA-II @50:** la ventana gana en todo (rodilla +19,6 pp; HV +3,8 pp).
- **Frente a NSGA-II @125:** pierde en todo.
- **Evaluaciones que NSGA-II necesita para igualar a `win_adapt` en B = 50:**
  - HV: mediana de supervivencia de 78,5; las curvas medias se cruzan en 73;
  - rodilla por cuerda ρ = 0,1: mediana 59, pero las curvas medias recién se cruzan en 103.
- **Por pórtico (descriptivo):** P3 solo es positivo en A (+8,3 [+2,5; +14,2]); en B es negativo, sin significación.

### Diagnóstico de la discrepancia con la revisión independiente (no prerregistrado)

La revisión estimó, con un GP con ARD propio en 40 pares de las semillas antiguas, una ventaja de la híbrida de +16,4 pp (40,9 % contra 24,5 %). Para comprobarlo se corrieron `CHVEI_ard` y `win_adapt` con nuestro GP sobre exactamente las 10 primeras semillas y los inicios antiguos (40 pares). Resultado: CHVEI_ard 28,38 % y win_adapt 29,88 % en rodilla, con HV 94,46 % y 89,09 %.

La ventaja grande no se reproduce con ninguno de los dos conjuntos de semillas. La diferencia proviene del ajuste del GP: la revisión usó una rejilla de 9 valores, 2 barridos y arranque fijo, mientras que aquí se usan 17 valores, 3 barridos y arranque isotrópico óptimo. Esto indica que el resultado de la híbrida es sensible a la calidad del ajuste del sustituto. Script y salida en el directorio temporal de la sesión; se reproduce con `tests/run_window_ablation_2d.py` sustituyendo `initial_designs` por los inicios de `gradient_v2.json`.

## Interpretación

1. **La ley de radio no aporta.** Una ventana fija de cualquiera de los dos tamaños rinde igual en la rodilla, y la fija ancha conserva más HV. La adaptación por desplazamiento del ancla no se sostiene como contribución.
2. **La ventaja de la ventana sobre CHVEI venía, en gran parte, de un sustituto mal especificado.**
   - Con el GP isotrópico de la campaña anterior, CHVEI cubría el 12,5 % de la rodilla y la híbrida el 20,7 %.
   - Con ARD, CHVEI sube a 26–28 % y la híbrida a 28–30 %, y la diferencia deja de ser significativa.
   - Un CHVEI con buen sustituto ya concentra evaluaciones cerca de la rodilla.
3. **Lo que queda a favor de la ventana es secundario.** Sobre la rodilla definida por mínima distancia a la utopía (no circular) gana +6,8 pp con IC positivo, a un costo de −4,2 pp de HV. No es la métrica prerregistrada y no basta para reclamar una mejora.
4. **El sustituto con adquisición basada en HV gana a NSGA-II con el mismo presupuesto en todas las métricas.** NSGA-II necesita entre 1,5 y 2 veces más evaluaciones para igualarlo. Este resultado es robusto en todas las campañas y no depende de la geometría.

## Consecuencia para la tesis

La hipótesis de que una adquisición guiada por la geometría del frente (rodilla/GAP, con o sin ventana adaptativa) mejora a una adquisición basada en hipervolumen con un sustituto bien especificado **no se sostiene en este banco**. La evidencia acumulada, desde la ablación 2D con RF hasta esta campaña prerregistrada, es coherente con un resultado negativo bien documentado:
- la geometría reubica evaluaciones;
- no mejora el HV;
- sus ventajas en la región de compromiso desaparecen cuando el sustituto del competidor está bien especificado.

## Nota de alcance (2026-11-25, posterior a la confirmación y a la auditoría)

La sección anterior generaliza en exceso. Esta ablación refutó la **ley de radio adaptativa** (P1 y P2) y no detectó diferencia entre `win_adapt` y `CHVEI_ard` (P3). Con 30 semillas, el efecto mínimo detectable al 80 % de potencia era de unos 7–8,6 pp, así que no podía descartar mejoras moderadas de otras ventanas. La ventana de radio fijo 0,25, identificada aquí después de ver los datos (+3,75 pp, no significativo), se puso a prueba en una campaña prerregistrada con 60 semillas nuevas y quedó confirmada: +5,46 pp [+2,29; +8,56] en la rodilla frente a `CHVEI_ard`, con −1,78 pp de HV (`Confirmacion_Ventana_Fija_2D_20261125.md`). La conclusión vigente es que la geometría no mejora el HV y que la ventana adaptativa no aporta, mientras que una ventana fija alrededor del ancla aumenta moderadamente la cobertura de la región de compromiso a cambio de HV. La auditoría `docs-local/auditoria-confirmacion-2d/REPORTE_AUDITORIA.md` (hallazgo H2) señaló esta contradicción.
