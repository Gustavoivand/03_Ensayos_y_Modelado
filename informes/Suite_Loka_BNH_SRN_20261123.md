# Suite sintética BNH/SRN (Loka et al., 2024): ventana centrada en el ancla

Fecha 2026-11-23. Primera campaña de la variante `mix_C_anchor` y primer contraste fuera del problema estructural.

## Motivo

El investigador confirmó (2026-11-23) que la ventana de búsqueda debe centrarse en el ancla geométrica (rodilla o GAP) y no en el punto medio del rango barato M*. Las variantes `mix_C_local` v1 y r2 centran la ventana en M* y usan el ancla sólo para modular el radio; por tanto no implementan la idea. Se añadió `mix_C_anchor` como variante nueva, sin modificar las anteriores.

## Política `mix_C_anchor`

- Frente estimado sobre un lote de candidatos: objetivo barato exacto y objetivo costoso predicho por RF; sólo candidatos con restricción barata satisfecha y restricción costosa predicha factible.
- Rama sorteada: rodilla 5/8, GAP 3/8 (mismas proporciones que `mix_C_local`); si el ancla no existe se usa la otra rama y, sin ninguna, el frente completo.
- Ventana W_t = [a_t − r_t, a_t + r_t] en el objetivo barato, centrada en el ancla a_t y recortada al rango barato factible.
- Radio por rama según el desplazamiento del ancla d_t = |a_t − a_{t−1}|: si d_t > r_{t−1} (el ancla salió de la ventana), r se duplica; si d_t ≤ r_{t−1}/4 (ancla casi fija), r se reduce a la mitad; en otro caso se conserva. Radio inicial = 1/4 del rango, máximo = 1/2 del rango, piso = radio mínimo que contiene 3 diseños del frente estimado.
- Sorteo uniforme entre los diseños del frente estimado dentro de la ventana.

Los parámetros (2, 1/2, 1/4, 1/4, 1/2, 3) se fijaron antes de la campaña sin ajuste sobre estos problemas. Implementación en `03_Ensayos_y_Modelado/src/experiments/geometry_ablation.py` (`select_mix_c_anchor`), pruebas en `tests/test_mix_c_anchor.py` (9/9).

## Protocolo

Siguiendo la sección 5.1 de Loka et al.: BNH y SRN con d = 2, diseño inicial de 11d + 1 = 23 puntos Halton (rotación de Cranley–Patterson distinta por semilla), presupuesto total de 100 evaluaciones costosas, 10 repeticiones con semillas nuevas y puntos de referencia [150, 100] y [800, 200]. Se **supone** f1 y g1 baratos, f2 y g2 costosos: el artículo no indica la asignación.

Métodos con el mismo diseño inicial y el mismo lote de 2048 candidatos uniformes por paso: `random`, `mix_A`, `mix_C`, `mix_C_local` (r2, centrada en M*), `mix_C_anchor` y `CHVEI_C` (mejora esperada de HV barata-costosa multiplicada por la probabilidad de factibilidad de la restricción costosa, GP Matérn 5/2). Las políticas geométricas usan RF (60 árboles, profundidad 10) para f2 y g2.

El HV verdadero se aproximó con una malla de 2000 × 2000: BNH 13 245,1 (Loka implica ≈ 13 220, diferencia 0,2 %); SRN 308 396 (Loka implica ≈ 323 800). La discrepancia de SRN no se resolvió; por eso las brechas se expresan respecto de la malla propia y los HV absolutos de SRN no se comparan con la tabla 6 del artículo.

Configuración `03_Ensayos_y_Modelado/config/loka_suite_20261123.json`; ejecutor `tests/run_loka_suite.py`; resultados en `data/results/loka_suite_20261123/` (`summary.json`, `summary.txt`, `runs.csv`, `hv_evolution.png` e historial completo por corrida). Duración 982 s en 10 procesos.

## Resultados (B = 100, 10 semillas)

Diferencias pareadas `mix_C_anchor − método` con IC95 por remuestreo de semillas y victorias/empates/derrotas.

| BNH | HV medio | Brecha % | mix_C_anchor − método | G/E/P |
|---|---:|---:|---|---|
| random | 13 002,6 | 1,83 | −31,6 [−85,2; +16,3] | 5/0/5 |
| mix_A | 13 076,7 | 1,27 | −105,7 [−160,1; −59,6] | 0/0/10 |
| mix_C | 12 993,6 | 1,90 | −22,6 [−51,1; +6,9] | 3/0/7 |
| mix_C_local | 12 955,2 | 2,19 | +15,8 [−61,4; +80,6] | 7/0/3 |
| mix_C_anchor | 12 971,0 | 2,07 | — | — |
| CHVEI_C | 13 214,5 | 0,23 | −243,5 [−292,8; −205,4] | 0/0/10 |

| SRN | HV medio | Brecha % | mix_C_anchor − método | G/E/P |
|---|---:|---:|---|---|
| random | 292 437 | 5,18 | +6 589 [+1 428; +12 130] | 8/0/2 |
| mix_A | 302 373 | 1,95 | −3 347 [−6 180; −896] | 2/0/8 |
| mix_C | 298 519 | 3,20 | +507 [−4 090; +4 373] | 5/0/5 |
| mix_C_local | 294 283 | 4,58 | +4 743 [−936; +10 870] | 8/0/2 |
| mix_C_anchor | 299 026 | 3,04 | — | — |
| CHVEI_C | 307 807 | 0,19 | −8 782 [−12 020; −5 682] | 0/0/10 |

El radio se comportó como se esperaba: en las 770 adquisiciones por problema hubo contracciones, conservaciones y expansiones en proporciones similares, el piso de tres diseños actuó en 9 (BNH) y 17 (SRN) pasos, y la mediana de diseños elegibles fue 22 y 13.

## Interpretación

1. **CHVEI_C gana 10/10 en ambos problemas** y queda a 0,2 % del HV verdadero. Esta comparación mezcla sustituto y selector: CHVEI usa un GP, muy adecuado para funciones cuadráticas suaves en d = 2, mientras las políticas geométricas usan un RF constante por tramos. No aísla el valor de la regla de adquisición.
2. **`mix_A` supera a todas las variantes geométricas** con el mismo RF (10/10 frente a `mix_C_anchor` en BNH, 8/10 en SRN). Reproduce lo observado en la ablación 2D exhaustiva: con el mismo sustituto, concentrar en rodilla/GAP no aumenta el HV final.
3. **Centrar en el ancla no empeora y tiende a mejorar frente a centrar en M\***: 7/10 en BNH y 8/10 en SRN frente a `mix_C_local` r2, con intervalos que incluyen cero. Frente a `mix_C` global no hay diferencia clara.
4. En SRN las políticas con sustituto superan al aleatorio porque éste desperdicia presupuesto en diseños infactibles (30 factibles posteriores frente a 72–77).

Resultado desfavorable, en estos dos problemas, para la hipótesis de superioridad en HV de la adquisición geométrica. No invalida la hipótesis sobre compromisos interiores, que aquí no se midió.

## Segunda etapa: mismo GP para todas las políticas

Para separar sustituto y selector se repitieron las cuatro políticas geométricas usando la media del mismo GP Matérn 5/2 de CHVEI_C para f2 y g2 (sufijo `_gp`; factibilidad predicha si la media de g2 ≤ 0). Mismas semillas, diseño inicial y lotes; las 120 corridas anteriores se reutilizaron sin cambios. Configuración `config/loka_suite_20261123_gp.json`; agregados `summary_gp.json`, `summary_gp.txt`, `runs_gp.csv` y `hv_evolution_gp.png` en la misma carpeta. Duración 227 s.

Diferencias pareadas `mix_C_anchor_gp − método`:

| Método | BNH brecha % | BNH dif. [IC95] (G/E/P) | SRN brecha % | SRN dif. [IC95] (G/E/P) |
|---|---:|---|---:|---|
| CHVEI_C | 0,23 | −187,5 [−229,2; −146,7] (0/0/10) | 0,19 | −5 149 [−7 463; −3 463] (0/0/10) |
| mix_A_gp | 0,68 | −128,4 [−168,5; −88,3] (0/0/10) | 1,07 | −2 429 [−4 780; −771] (2/0/8) |
| mix_C_gp | 1,24 | −53,7 [−89,4; −20,6] (2/0/8) | 1,92 | +189 [−1 436; +1 680] (6/0/4) |
| mix_C_local_gp | 1,77 | +16,3 [−19,8; +49,8] (7/0/3) | 6,40 | +13 990 [+7 516; +20 990] (10/0/0) |
| **mix_C_anchor_gp** | **1,65** | — | **1,86** | — |
| mix_C_anchor (RF) | 2,07 | +56,0 [+15,9; +94,4] (6/0/4) | 3,04 | +3 633 [+211; +6 966] (6/0/4) |

Lectura:

1. **El sustituto explica una parte menor de la ventaja de CHVEI_C.** En BNH, pasar de RF a GP reduce la brecha de `mix_C_anchor` de 2,07 % a 1,65 %, y cambiar el selector por CHVEI la lleva a 0,23 %. En SRN, de 3,04 % a 1,86 % por el sustituto y a 0,19 % por el selector. Con el sustituto fijo, CHVEI_C sigue ganando 10/10.
2. **Con el GP, la ventana centrada en el ancla es claramente mejor que la centrada en M\*** en SRN (10/10, IC positivo) y no peor en BNH. La corrección pedida por el investigador mejora la variante local.
3. **El sorteo uniforme sobre el frente (`mix_A_gp`) sigue superando a la concentración geométrica.** Las políticas geométricas usan sólo la media del sustituto y sortean dentro de la región; CHVEI pondera la incertidumbre y la ganancia de HV de cada candidato. La diferencia principal está en cómo se elige el punto, no en la región.

Una línea natural es una política híbrida: la geometría define la ventana alrededor del ancla y CHVEI elige el candidato dentro de ella. Así se puede probar si concentrar la búsqueda en la zona de compromiso aporta algo cuando el punto se elige con incertidumbre. Es una propuesta y no se ha implementado.

## Tercera etapa: híbrida `anchor_CHVEI` y métrica de rodilla

Decisiones del investigador (2026-11-23):
- El aporte se plantea como un **operador de región** sobre la adquisición.
- La métrica principal es la de **puntos recuperados en la rodilla**.
- Dentro de la ventana se elige el **máximo de CHVEI**.

**Política `anchor_CHVEI`.** Primero se calcula el frente con la media del GP sobre los candidatos con factibilidad predicha. Sobre ese frente se aplican el ancla, el sorteo de rama y la ventana de `mix_C_anchor`, con el mismo estado y la misma ley de radio. Entre todos los candidatos del lote cuyo objetivo barato cae en la ventana se elige el máximo de CHVEI × PoF. Si ningún candidato tiene mejora esperada positiva, se elige el máximo de PoF.

**Métrica principal**, fijada antes de correr (`knee_metric` en `config/loka_suite_20261123_knee.json`):
- Un punto cuenta si es factible, se observó después del diseño inicial y cumple dos condiciones:
  - su distancia IGD+ al frente verdadero normalizado es ≤ ε = 0,01;
  - el punto del frente más cercano está a ≤ ρ = 0,1 de la rodilla verdadera.
- La rodilla verdadera se define con la misma regla del selector (máxima distancia a la cuerda): BNH f = (36,14; 16,52) y SRN f = (23,51; −23,75).
- La región ρ = 0,1 abarca ~17 % del frente en ambos problemas.
- La malla ε ∈ {0,005; 0,01; 0,02} × ρ ∈ {0,05; 0,1; 0,2} se reporta como sensibilidad.

**Archivos.** Los resultados están en `summary_knee_knee.{txt,json}`. Los agregados de HV de esta etapa están en `summary_knee.{txt,json}`, `runs_knee.csv` y `hv_evolution_knee.png`. La etapa tardó 64 s: las 200 corridas anteriores se reutilizaron y solo se ejecutaron las 20 de la híbrida.

| Método | BNH: puntos en rodilla | BNH: brecha HV % | SRN: puntos en rodilla | SRN: brecha HV % |
|---|---:|---:|---:|---:|
| random | 4,3 | 1,83 | 1,2 | 5,18 |
| mix_A_gp | 14,9 | 0,68 | 12,5 | 1,07 |
| CHVEI_C | 12,9 | **0,23** | 10,4 | **0,19** |
| mix_C_gp | 45,7 | 1,24 | **31,8** | 1,92 |
| mix_C_anchor_gp | **51,2** | 1,65 | 22,4 | 1,86 |
| **anchor_CHVEI** | 45,6 | 0,44 | 18,8 | 0,24 |

Comparación pareada de la híbrida contra CHVEI_C:
- **Puntos en rodilla.** BNH: +32,7 [+31,2; +34,1], gana 10/10. SRN: +8,4 [+5,2; +11,8], gana 10/10.
- **HV final.** BNH: −27,6 [−31,2; −24,3], es decir −0,21 % del HV verdadero, pierde 10/10. SRN: −149 [−256; −47], es decir −0,05 %, pierde 9/10.

La sensibilidad conserva el orden entre la híbrida y CHVEI_C en las nueve combinaciones de ε y ρ en BNH. En SRN lo conserva en ocho; con ε = 0,01 y ρ = 0,05 la ventaja se reduce casi a cero.

### Lectura

1. **La híbrida cumple lo que se busca de un operador de región.** Multiplica entre 1,8 y 3,5 veces los puntos recuperados en la rodilla frente a CHVEI_C. A cambio sacrifica entre 0,05 % y 0,2 % del HV global. Frente a los selectores geométricos puros con GP, conserva un HV mucho mejor, con una brecha de 0,24–0,44 % contra 1,2–1,9 %.
2. **Concentrar sin incertidumbre da más puntos en la rodilla, pero cuesta más HV.** `mix_C_anchor_gp` en BNH y `mix_C_gp` en SRN recuperan más puntos que la híbrida, con una brecha de HV cuatro a ocho veces mayor. La híbrida es el mejor compromiso entre ambas métricas de las políticas probadas, pero no maximiza la métrica principal.
3. **Cautela sobre la métrica.** El conteo no penaliza puntos casi repetidos: una política que vuelve una y otra vez al mismo sitio suma puntos sin cubrir mejor la región. Además, la región se define con la misma regla de rodilla que usan los selectores, así que es esperable que las políticas que apuntan a la rodilla ganen. La pregunta informativa es cuánto HV se sacrifica, y la respuesta aquí es poco.

## Cuarta etapa: cobertura distinta de la región de rodilla

El conteo de puntos no castiga las repeticiones. Por eso se añadió una métrica secundaria (`knee_coverage` en `src/experiments/loka_benchmarks.py`) con los mismos ε y ρ:
- Se toman los puntos del frente verdadero (malla densa) que están a ≤ ρ de la rodilla.
- La cobertura es el porcentaje de esos puntos que tiene al menos una observación factible posterior al diseño inicial a distancia euclídea ≤ ε, en el espacio normalizado.
- Repetir consultas en el mismo sitio no la aumenta; hay una prueba que lo comprueba.

No se ejecutaron simulaciones nuevas: se recalculó el análisis sobre las 220 corridas. Los resultados están en `summary_knee_knee.{txt,json}`, en la sección `cobertura_pct`.

| Método | BNH: cobertura % (ε=0,01, ρ=0,1) | SRN: cobertura % (ε=0,01, ρ=0,1) |
|---|---:|---:|
| CHVEI_C | 96,0 | 90,7 |
| **anchor_CHVEI** | 96,0 | **97,4** |
| mix_C_anchor_gp | 79,8 | 87,7 |
| mix_C_gp | 69,5 | 86,0 |
| mix_A_gp | 77,6 | 79,2 |

Diferencias pareadas de la híbrida contra CHVEI_C:
- **BNH:** 0,0 puntos porcentuales [−2,6; +2,7], gana 4/10. Es un empate.
- **SRN:** +6,7 puntos porcentuales [+4,6; +9,1], gana 10/10.

Contra `mix_C_anchor_gp`, la híbrida gana +16,2 puntos porcentuales en BNH (10/10) y +9,7 en SRN (9/10).

Sensibilidad de la cobertura (media en %, CHVEI_C → anchor_CHVEI):

| ε, ρ | BNH | SRN |
|---|---|---|
| 0,005; 0,05 | 65,2 → 100,0 | 56,1 → 82,6 |
| 0,005; 0,1 | 64,0 → 86,0 | 52,4 → 78,1 |
| 0,005; 0,2 | 62,5 → 59,1 | 50,7 → 68,5 |
| 0,01; 0,2 | 95,6 → 79,3 | 89,9 → 95,6 |
| 0,02; cualquier ρ | ≥ 95 en ambas | ≥ 99 en ambas |

### Lectura

1. **Gran parte de la ventaja en el conteo era redundancia.** En la métrica principal, la híbrida acumulaba 3,5 veces más puntos que CHVEI_C en BNH. Sin embargo, cubre la misma fracción de la región (96 %), porque CHVEI ya la cubría casi entera con ε = 0,01. Los selectores geométricos puros repiten todavía más: `mix_C_anchor_gp` tiene la mayor cantidad de puntos y una cobertura del 80 %.
2. **Con ε = 0,01 la métrica se satura.** CHVEI_C ya alcanza entre 91 % y 96 %, así que la medida apenas discrimina. Con ε = 0,005, una resolución más fina, la híbrida cubre claramente más que CHVEI_C dentro de la región estrecha: 86 % contra 64 % en BNH y 78 % contra 52 % en SRN con ρ = 0,1. La métrica principal se fijó antes de correr y no se cambia; este resultado queda como sensibilidad.
3. **La concentración tiene un alcance limitado.** En BNH con la región amplia (ρ = 0,2), la híbrida cubre menos que CHVEI_C (79 % contra 96 % con ε = 0,01). La ventana se contrae por debajo del tamaño de esa región. El operador mejora el detalle cerca de la rodilla a costa de la periferia de la zona de compromiso; si el decisor necesita una región amplia, conviene limitar la contracción del radio (piso mayor o `contract` menos agresivo).
4. **En SRN la ventaja es consistente en todas las combinaciones** salvo las saturadas con ε = 0,02.

## Quinta etapa: piso de radio ligado a la región de interés (semillas nuevas, 2026-11-24)

**Cambio.** Al piso de tres diseños elegibles se añade un piso adicional del radio: r ≥ φ × (rango barato del frente estimado). El parámetro es `min_radius_front_fraction`; con 0 se conserva la variante anterior. φ representa el tamaño de la región de interés que declara el decisor, en las mismas unidades normalizadas que ρ. Se probaron `anchor_CHVEI_f10` (φ = 0,10) y `anchor_CHVEI_f20` (φ = 0,20).

**Protocolo.**
- Se usaron 10 semillas **nuevas**, que no intervinieron en el desarrollo; el resto del protocolo es idéntico.
- La hipótesis se fijó en la configuración antes de correr: f20 recupera la cobertura de la región amplia (ρ = 0,2) frente a CHVEI_C sin perder en ρ = 0,1.
- Configuración `config/loka_suite_20261124_piso.json`; resultados en `data/results/loka_suite_20261124_piso/`. Los contrastes pareados de cobertura están en `paired_coverage_floor.txt`. Duración 274 s; pruebas 14/14.

Cobertura distinta (ε = 0,01) y brecha de HV, medias de 10 semillas:

| Método | BNH ρ=0,1 | BNH ρ=0,2 | BNH brecha HV | SRN ρ=0,1 | SRN ρ=0,2 | SRN brecha HV |
|---|---:|---:|---:|---:|---:|---:|
| CHVEI_C | 94,8 | 95,1 | **0,23 %** | 89,7 | 89,6 | **0,17 %** |
| mix_A_gp | 73,3 | 74,6 | 0,66 % | 74,0 | 76,1 | 1,25 % |
| anchor_CHVEI (sin piso) | 93,0 | 74,3 | 0,48 % | **97,4** | 94,9 | 0,31 % |
| anchor_CHVEI_f10 | **100,0** | 96,5 | 0,38 % | 95,8 | **95,3** | 0,29 % |
| anchor_CHVEI_f20 | 98,1 | **98,4** | 0,28 % | 91,8 | 92,9 | 0,31 % |

Diferencias pareadas de cobertura en puntos porcentuales, con IC95 y G/E/P:

| Contraste | BNH ρ=0,1 | BNH ρ=0,2 | SRN ρ=0,1 | SRN ρ=0,2 |
|---|---|---|---|---|
| f20 − CHVEI_C | +3,3 [+1,4; +5,5] 9/0/1 | **+3,3 [+2,2; +4,5] 10/0/0** | +2,2 [−1,8; +5,9] 7/0/3 | +3,3 [−0,1; +6,8] 6/0/4 |
| f10 − CHVEI_C | +5,2 [+2,7; +8,0] 10/0/0 | +1,4 [−0,4; +3,1] 7/0/3 | +6,1 [+1,7; +10,1] 8/0/2 | +5,7 [+1,7; +9,5] 8/0/2 |
| f10 − sin piso | +7,0 [+2,7; +11,6] 7/3/0 | +22,2 [+19,2; +25,3] 10/0/0 | −1,6 [−4,5; +0,8] 5/0/5 | +0,4 [−1,5; +2,4] 7/0/3 |
| f20 − sin piso | +5,1 [+0,8; +9,8] 5/2/3 | +24,1 [+20,3; +27,9] 10/0/0 | −5,5 [−8,3; −2,9] 1/0/9 | −2,0 [−5,0; +1,0] 2/0/8 |

### Lectura

1. **Las semillas nuevas replican el problema y lo corrigen.** Sin piso, la híbrida vuelve a quedarse corta en la región amplia de BNH (74 % contra 95 % de CHVEI_C). Con cualquiera de los dos pisos la cobertura sube más de 22 puntos porcentuales y supera a CHVEI_C. También se replica la ventaja de la híbrida sin piso en SRN con ρ = 0,1 (97,4 % contra 89,7 %).
2. **La hipótesis fijada para f20 se cumple en BNH, pero no se confirma en SRN.** En BNH gana 10/10 en ρ = 0,2 y no pierde en ρ = 0,1. En SRN el intervalo de ρ = 0,2 toca el cero y, frente a la híbrida sin piso, f20 cubre menos la región estrecha. Un piso demasiado ancho diluye la concentración.
3. **f10 es el ajuste más equilibrado**: supera a CHVEI_C en tres de los cuatro casos con intervalo positivo, y en el cuarto (BNH, ρ = 0,2) empata. Su costo en HV es de 0,15 y 0,12 puntos porcentuales frente a CHVEI_C. Sin embargo, f10 se elige comparando dos variantes sobre estas mismas semillas. Si se adopta como valor por defecto, la tesis debe declararlo como elección de diseño y confirmarlo en otro conjunto (otro problema o el 3D).
4. **El piso reduce la redundancia.** El conteo bruto de puntos baja (BNH, ρ = 0,1: 47,4 sin piso, 27,8 con f10 y 15,4 con f20) mientras la cobertura sube. Esto confirma que el conteo premiaba repeticiones.

## Pendientes inmediatos

- Adoptar o no φ = 0,10 como valor por defecto y confirmarlo fuera de estas semillas.
- Llevar la híbrida al 3D de Orejón, con PoF para la censura en CHVEI y en la híbrida.
- Probar la asignación inversa de barato/costoso (`swap_objectives`).
- Resolver la diferencia del HV verdadero de SRN con la definición usada por Loka et al.
