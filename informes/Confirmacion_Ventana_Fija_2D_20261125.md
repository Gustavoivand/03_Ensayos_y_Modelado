# Confirmación prerregistrada de la ventana fija frente a CHVEI y NSGA-II (banco 2D con oráculo)

Fecha 2026-11-25. Continuación de `Ablacion_Ventana_2D_20261125.md`.

## Origen de la hipótesis y prerregistro

**Origen.** En la ablación prerregistrada, la ventana de radio fijo 0,25 (`win_fixed25`) tuvo la mayor cobertura de rodilla a B = 50. Su ventaja frente a `CHVEI_ard` (+3,75 pp, IC95 por bloques de −0,12 a +7,79) no estaba prerregistrada y se identificó después de ver los datos. Por eso se trató como hipótesis y se puso a prueba con datos nuevos.

**Prerregistro:**
- **Configuración y código:** `03_Ensayos_y_Modelado/config/confirm_fixed25_2d.json` y `tests/run_window_ablation_2d.py`.
- **Commit:** `9242005` de la rama `ablacion-ventana-2d`, creado el 2026-11-25 a las 19:20:31 (−05:00). Los resultados empiezan a escribirse a las 19:20:33 (`provenance.json`) y el resumen a las 19:22:39.
- **Bloqueo:** el ejecutor exige que no haya entradas sin commit; `provenance.json` registra que no las había.
- **Diseño:**
  - 60 semillas nuevas, sin solapamiento con ninguna lista anterior; 4 pórticos, es decir, 240 pares.
  - Inicios de 20 diseños y flujos aleatorios por (semilla, pórtico).
  - Brazos `CHVEI_ard`, `win_fixed25` y `NSGA2` (población 10, mutación 0,25, hasta 125 evaluaciones). NSGA-II se incluye por requisito del evaluador.
  - Mismo GP Matérn 5/2 con ARD y varianza por máxima verosimilitud, mismo CHVEI y misma ventana que en la ablación.
  - No se ejecutó ningún pushover nuevo.
- **Métrica principal:** cobertura de la región de rodilla por cuerda con ρ = 0,1 a B = 50.
- **Contrastes:** C1 `win_fixed25 − CHVEI_ard`; C2 `win_fixed25 − NSGA2@50`.
- **Inferencia:** IC95 remuestreando semillas completas; permutación de signos por bloque con corrección de Holm; Wilcoxon y prueba de signos como apoyo.
- **Regla de decisión:** la ventana fija se confirma si C1 y C2 son positivos, con IC por encima de cero y p de Holm < 0,05.
- **Ejecución:** 720 trayectorias en 118 s. Resultados en `data/results/confirm_fixed25_2d_20261125/` (`summary.txt`, `summary.json`, `provenance.json`, `<pórtico>/<semilla>/<brazo>.json`).

## Resultados

Medias en porcentaje; los interiores, en número:

| Brazo | Rodilla cuerda ρ=0,1 | Rodilla cuerda ρ=0,2 | Rodilla utopía ρ=0,1 | Rodilla utopía ρ=0,2 | Cobertura HV | Interiores |
|---|---:|---:|---:|---:|---:|---:|
| NSGA-II @50 | 11,42 | 11,23 | 10,51 | 11,07 | 87,10 | 3,19 |
| CHVEI_ard @50 | 27,42 | 26,12 | 17,53 | 20,65 | **94,64** | 7,87 |
| **win_fixed25 @50** | **32,88** | **33,31** | 24,08 | 28,42 | 92,86 | 8,26 |
| NSGA-II @125 | 34,62 | 33,12 | **34,14** | **33,14** | 94,20 | **9,79** |

Contrastes prerregistrados (rodilla por cuerda ρ = 0,1):

| Contraste | Media [IC95 por bloques] | p por bloques | p Holm | p Wilcoxon | p signos | G/E/P |
|---|---|---:|---:|---:|---:|---|
| C1 fixed25 − CHVEI_ard | **+5,46 [+2,29; +8,56]** | 0,0016 | 0,0016 | 0,0007 | 0,0003 | 83/115/42 |
| C2 fixed25 − NSGA-II@50 | **+21,46 [+18,33; +24,56]** | <0,0001 | 0,0001 | <0,0001 | <0,0001 | 155/69/16 |

**Decisión según la regla prerregistrada: la ventana fija queda confirmada.**

Secundarias (media [IC95 por bloques]):

- **`win_fixed25 − CHVEI_ard`:**
  - rodilla por cuerda ρ = 0,2: +7,19 [+5,10; +9,27];
  - rodilla por utopía ρ = 0,1: +6,55 [+4,08; +9,06];
  - rodilla por utopía ρ = 0,2: +7,77 [+5,93; +9,74];
  - interiores: +0,39 [+0,06; +0,71];
  - **cobertura HV: −1,78 [−2,11; −1,45]**.
- **`win_fixed25@50 − NSGA-II@125`:**
  - rodilla por cuerda ρ = 0,1: −1,75 [−6,27; +2,73], sin diferencia;
  - rodilla por cuerda ρ = 0,2: +0,19 [−2,96; +3,38], sin diferencia;
  - rodilla por utopía ρ = 0,1: −10,06 [−13,55; −6,60];
  - HV: −1,34 [−1,75; −0,92].
- **`CHVEI_ard − NSGA-II`:** gana en todo a 50; a 125, empata en HV (+0,44 [−0,07; +0,94]) y pierde en rodilla.
- **Evaluaciones que necesita NSGA-II para igualar a `win_fixed25` en B = 50:**
  - rodilla por cuerda ρ = 0,1: mediana de supervivencia 78,5, con 170 de 240 pares que lo logran; las curvas medias se cruzan en 120;
  - HV: mediana 103,5; cruce en 105.
- **Por pórtico (C1, descriptivo):** A +6,25 [+0,83; +12,08]; B +7,50 [−0,83; +15,42]; C +2,67 [−1,67; +7,00]; D +5,42 [+0,42; +10,83]. El signo es positivo en los cuatro.

## Interpretación

1. **Se confirma con datos nuevos que CHVEI restringido a una ventana fija alrededor del ancla aumenta la cobertura de la región de rodilla** frente a CHVEI global con el mismo sustituto bien especificado.
   - El efecto es +5,5 pp con la rodilla por cuerda y +6,6 pp con la rodilla por utopía, que no usa la regla de los selectores.
   - Hay ligeramente más puntos interiores del frente verdadero.
2. **El efecto es modesto y tiene un costo.**
   - Las regiones tienen 4–5 puntos, así que equivale a unos 0,25 puntos de rodilla adicionales por corrida, con 115 empates de 240.
   - Cuesta 1,8 pp de HV global.
   - La contribución es un intercambio controlado entre densidad en la zona de compromiso y cobertura global, no una mejora uniforme.
3. **Frente a NSGA-II, el requisito del evaluador:**
   - con el mismo presupuesto, la ventana fija gana en todas las métricas;
   - en la métrica principal de rodilla, con 50 evaluaciones iguala a NSGA-II con 125 (2,5 veces más);
   - en HV, NSGA-II necesita una mediana de unas 104 evaluaciones para alcanzarla.
4. **Qué conservar del método.** La ley de radio adaptativa no aporta (ablación). Lo que se sostiene es la restricción de la adquisición a una vecindad fija del ancla geométrica (rodilla 5/8, GAP 3/8) sobre el frente de la media del GP.

## Limitaciones

- La hipótesis surgió de un análisis post hoc. La confirmación con semillas nuevas, prerregistro y commit previo corrige el sesgo de selección, pero el radio 0,25 se eligió viendo los datos de la ablación (entre 0,10, adaptativo y 0,25).
- Banco de 4 pórticos, 4 variables y 625 diseños sin censura. La generalización a 3D (14 variables, censura) no está demostrada.
- El GP con ARD se ajusta por rejilla y descenso coordenado, no con L-BFGS como en Loka et al. La ablación mostró que la calidad del ajuste del sustituto cambia los resultados.
- La rodilla por cuerda coincide con la regla que guía a la rama de rodilla. La métrica por utopía, que es independiente, da el mismo signo y una magnitud mayor.
