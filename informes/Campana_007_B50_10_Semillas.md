# Campaña de diez semillas: deriva 0,007 y B=50

## Resultado y alcance

La campaña aporta evidencia preliminar favorable a una mejora de HV frente al aleatorio bajo esta configuración.

El geométrico gana 10/10 veces al aleatorio y 10/10 a NSGA-II. La diferencia relativa entre medias de HV es 16.78 % y 13.33 %, respectivamente. Esta es la comparación principal en una referencia común; no el promedio de los HV con escala propia de cada corrida.

La conclusión se limita al modelo piloto 3D de tres pisos, su catálogo de secciones y este criterio de ductilidad. No demuestra superioridad universal, validación reglamentaria ni equivalencia a ensayos físicos. La configuración se eligió después de explorar un piloto; la campaña debe interpretarse como evidencia preliminar con semillas nuevas.

## Diseño fijado antes de observar las réplicas

- Diez semillas nuevas generadas con `numpy.SeedSequence(20261102).generate_state(10)`, sin seleccionar cobertura X ni resultados Y. Se excluye de la inferencia la semilla de calibración 20261101.
- Por semilla: mismos diez vectores iniciales para los tres métodos, 50 consultas por método incluidas las no válidas, deriva entre pisos 0,007 en X/Y y demanda basal 0,15P(x). Se mantuvieron 160 incrementos, RF 70/30, política geométrica condicional y exploración periódica desactivada. NSGA-II directo dispone de cuatro generaciones adicionales con población diez.
- Evaluador y parámetros sin cambios durante la campaña. Se conservan resultados incrementales, curvas, matrices de deriva, procedencia y marcas finales por semilla.
- Masa: límites exactos del catálogo 158,7274–197,701 t. Ductilidad: caja de reporte 1–2, fijada de manera conservadora antes de las nuevas respuestas; no es un límite físico demostrado. Objetivos de minimización (M,−μ), referencia normalizada (1,1;1,1).
- El criterio principal es la diferencia pareada de HV final contra el aleatorio. AUC, factibilidad, tiempo y comparación con NSGA-II son complementarios. No se reemplazaron semillas ni se ajustaron parámetros después de observar resultados.

## Comparación agregada

Se presenta HV/1,21 para expresar la cobertura de la caja fijada entre cero y uno cuando los puntos permanecen dentro de sus límites. No es el porcentaje de Pareto verdadero recuperado. La desviación estándar usa n−1.

| Método | HV/1,21 medio | DE | Mediana | HV medio por consulta /1,21 | Válidas medias /50 | Tiempo instrumentado medio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometría + RF | 0.363398 | 0.006539 | 0.364506 | 0.325251 | 26.7 | 34.47 s |
| Aleatorio | 0.311194 | 0.017053 | 0.309256 | 0.282466 | 38.2 | 12.18 s |
| NSGA-II directo | 0.320656 | 0.017155 | 0.325742 | 0.282640 | 45.1 | 12.60 s |

Los tiempos son sumas instrumentadas, atribuyendo a cada método su inicialización compartida; no incluyen toda la exportación ni el análisis posterior. Calidad por consulta y velocidad temporal son criterios diferentes.

## Diferencias pareadas e incertidumbre

Las diferencias positivas favorecen al geométrico. Los intervalos bootstrap percentiles del 95 % usan 20 000 remuestreos de los diez pares completos. Son aproximaciones exploratorias con una muestra pequeña; no intervalos simultáneos ni garantías de cobertura exacta.

| Control | Δ medio (HV/1,21) | IC bootstrap 95 % de la media | Δ mediano | IC de la mediana | Victorias–empates–derrotas | p bilateral por cambio de signo | p prueba de signos |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: |
| Aleatorio | 0.052204 | [0.041096, 0.063721] | 0.048980 | [0.040104, 0.070669] | 10–0–0 | 0.001953 | 0.001953 |
| NSGA-II directo | 0.042742 | [0.032176, 0.054177] | 0.040730 | [0.029160, 0.057087] | 10–0–0 | 0.001953 | 0.001953 |

La prueba exacta por cambio de signo enumera las 2^10 asignaciones dentro de los pares; requiere la simetría/intercambiabilidad correspondiente bajo la hipótesis nula. La prueba de signos contrasta probabilidad de victoria 0,5 y descarta empates. Las pruebas son exploratorias; el contraste contra el aleatorio fue el principal y el de NSGA-II es secundario. No equivalen a una probabilidad de que la hipótesis sea verdadera. [Referencia del procedimiento de permutación pareada](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

## Resultado por semilla

| Índice | Semilla | Geométrico HV/1,21 | Aleatorio | NSGA-II | Δ frente al aleatorio | Δ frente a NSGA-II |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3796957675 | 0.363971 | 0.307063 | 0.328565 | 0.056908 | 0.035406 |
| 2 | 4004685319 | 0.369041 | 0.297859 | 0.326067 | 0.071182 | 0.042974 |
| 3 | 940791985 | 0.368257 | 0.283989 | 0.290352 | 0.084268 | 0.077906 |
| 4 | 3241202259 | 0.366346 | 0.346440 | 0.319108 | 0.019906 | 0.047238 |
| 5 | 2406599690 | 0.358705 | 0.317261 | 0.328004 | 0.041444 | 0.030701 |
| 6 | 1148248229 | 0.348331 | 0.304309 | 0.325418 | 0.044021 | 0.022913 |
| 7 | 4032636751 | 0.359577 | 0.323899 | 0.310988 | 0.035678 | 0.048589 |
| 8 | 3539702168 | 0.364879 | 0.311449 | 0.348606 | 0.053429 | 0.016272 |
| 9 | 3045073403 | 0.364134 | 0.319602 | 0.297198 | 0.044531 | 0.066935 |
| 10 | 1682651326 | 0.370740 | 0.300071 | 0.332255 | 0.070669 | 0.038485 |

## Sensibilidad de la referencia

Se conservaron los límites de normalización y se probaron cinco referencias diagonales. Estas comprobaciones son secundarias; no se usaron para elegir el indicador principal.

| Referencia normalizada | Δ HV medio frente al aleatorio | Victorias | Δ HV medio frente a NSGA-II | Victorias |
| --- | ---: | ---: | ---: | ---: |
| (1.05; 1.05) | 0.056417 | 10/10 | 0.045918 | 10/10 |
| (1.1; 1.1) | 0.063167 | 10/10 | 0.051718 | 10/10 |
| (1.2; 1.2) | 0.076665 | 10/10 | 0.063317 | 10/10 |
| (1.5; 1.5) | 0.117160 | 10/10 | 0.098114 | 10/10 |
| (2.0; 2.0) | 0.184651 | 10/10 | 0.156109 | 10/10 |

## Validez y límites de interpretación

Se comprobaron 1500 registros, 1300 invocaciones de candidato contando las inicializaciones una sola vez por semilla y 2600 intentos direccionales. No hay duplicados dentro de cada método y réplica; un vector puede coincidir entre métodos o reaparecer en otra semilla. Se verificaron muestras iniciales comunes, huellas y las restricciones de todos los registros válidos. El HV se recalculó además mediante una unión de rectángulos independiente del filtro Pareto usado por el evaluador.
Valores válidos fuera de la caja fijada: **0**. No se recortaron valores para mantener puntuaciones en [0,1]. Si se extendiera la campaña, cualquier salida de esa caja debe registrarse; no se debe ajustar la referencia retrospectivamente en silencio.

Estados acumulados por método:

- Geometría + RF: ok_at_story_drift_limit: 267; insufficient_base_shear: 232; incomplete_X_premature_numerical_failure: 1.
- Aleatorio: ok_at_story_drift_limit: 382; insufficient_base_shear: 118.
- NSGA-II directo: ok_at_story_drift_limit: 451; insufficient_base_shear: 49.

Ramas activas registradas: {"nonconvex_knee_convex_gap_chord": 391, "convex_knee_point": 7, "convex_single_point": 2}.

Un mejor HV no significa necesariamente menor tiempo, mayor tasa de factibilidad ni mayor ductilidad máxima. El límite local se evalúa en nodos maestros; no sustituye el análisis del máximo de deriva en todos los puntos de planta bajo torsión ni verificaciones locales de diseño. Quedan pendientes validación constitutiva, otros edificios/alturas y ablaciones para atribuir el resultado al gap, a la rodilla o a otros componentes.

## Figura

![Comparación pareada de diez semillas](material/campana-007-B50/comparacion_10_semillas.png)

Las bandas de la trayectoria son IC bootstrap puntuales de la media, no una banda simultánea de toda la curva.

## Evidencia y reproducción

- [Configuración y semillas](../config/campana_007_B50_10semillas.json).
- [Protocolo registrado antes de la campaña](material/campana-007-B50/protocolo_previo.json).
- [Estadísticos y comprobaciones completos](material/campana-007-B50/comparacion_pareada.json).
- [Tabla CSV por semilla](material/campana-007-B50/comparacion_por_semilla.csv).
- [Agregado de referencia común](../data/results/campana_007_B50_10semillas_multiseed/multiseed_aggregate.json).
- [Análisis reproducible](material/campana-007-B50/analizar_campana.py).

Desde la raíz TESIS:

```powershell
& .\03_Ensayos_y_Modelado\.venv\Scripts\python.exe -B .\03_Ensayos_y_Modelado\tests\run_multiseed_vm.py --config config/campana_007_B50_10semillas.json --num-seeds 10 --resume
& .\03_Ensayos_y_Modelado\.venv\Scripts\python.exe -B .\docs-local\campana-007-B50\analizar_campana.py
```

Los resúmenes individuales mantienen también su HV con escala interna para diagnóstico. Los números usados en este informe se reconstruyen desde objetivos crudos con la caja fija del protocolo. Los cambios de código y configuración permanecen sin commit.
