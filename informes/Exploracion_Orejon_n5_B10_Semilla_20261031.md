# Exploración de la hipótesis en A–D: n0=5, B=10

Fecha: 2026-11-01. Ensayo exploratorio de una semilla por edificio; modelos propios basados en la geometría de Orejón.

## Resultado

El propuesto obtuvo mayor HV que el aleatorio en **4/4** edificios y que NSGA-II directo en **4/4**. El sobrecoste conjunto de entrenamiento, búsqueda e inversión geométrica fue **0,62 %** del tiempo instrumentado del propuesto; considerando sólo las cinco evaluaciones nuevas, fue **1,30 %**.

La medición permite evaluar la amortización del coste adicional en este presupuesto. La ventaja de calidad y tiempo se describe por edificio a continuación; una semilla y cinco adquisiciones no establecen superioridad estadística ni validan capacidad última o cumplimiento normativo.

## Condiciones fijadas antes de correr

- Cinco diseños aleatorios iniciales idénticos para los tres métodos de cada edificio; cinco evaluaciones adicionales por método. Fallos incluidos en B=10.
- Semilla 20261031 fijada sin selección por respuestas. A–D son casos distintos, no cuatro réplicas independientes de un mismo problema.
- Catorce genes discretos b/h de siete grupos; dominio de 17 179 869 184 configuraciones por edificio. Sin reducción a los diseños publicados ni calentamiento con el óptimo del autor.
- Minimización de masa sísmica y maximización del promedio μX/μY. La masa difiere del objetivo peso total en tonf del antecedente.
- Siete puntos Lobatto, fibras base, 160 incrementos y tope 0,065H. Bilineal con segunda rama inclinada por igualdad de áreas y corte al 85 % del máximo. Refuerzo supuesto por cuantía, sin diseño automático normativo.
- Se admiten estimaciones censuradas al tope, marcadas por eje. No se impone 0,007 como parada del pushover; su comprobación de demanda espectral sigue pendiente.
- RF de 60 árboles; NSGA-II sobre surrogate con población 60 y 35 generaciones; control NSGA-II directo con población cinco. La población barata no consume evaluaciones estructurales, pero sí tiempo contabilizado.
- Caja HV fija por edificio: extremos exactos de masa de su dominio y μ∈[1;30]; referencia normalizada r=(1,1;1,1). Se informa HV/1,21. No se reajustó la escala a los resultados.

## Calidad con igual presupuesto

| Edificio | Inicial común HV/1,21 | Geométrico + RF | Aleatorio | NSGA-II directo | ΔHV geom./aleatorio | ΔHV geom./NSGA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0,149655 | 0,210592 | 0,157608 | 0,171146 | 33,62 % | 23,05 % |
| B | 0,150770 | 0,219881 | 0,153169 | 0,168456 | 43,55 % | 30,53 % |
| C | 0,164900 | 0,223079 | 0,174805 | 0,183337 | 27,62 % | 21,68 % |
| D | 0,149167 | 0,219609 | 0,159925 | 0,165544 | 37,32 % | 32,66 % |

El HV compara frentes completos de masa–ductilidad, no sólo el diseño de mayor μ. El porcentaje relativo usa el HV final del control como denominador. Las cajas de masa son propias de cada edificio; no se interpreta su HV como una comparación física absoluta entre edificios. HV/1,21 tampoco es un porcentaje de cercanía a un óptimo desconocido.

## Coste del propuesto

| Edificio | Simulación de 10 diseños (s) | RF (s) | Búsqueda Pareto (s) | Geometría (s) | Sobrecoste/total | Sobrecoste/sólo etapa nueva | Sobrecoste en evaluaciones nuevas equivalentes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 239,00 | 0,171 | 1,220 | 0,160 | 0,64 % | 1,33 % | 0,068 |
| B | 228,12 | 0,168 | 1,177 | 0,164 | 0,66 % | 1,32 % | 0,067 |
| C | 319,77 | 0,179 | 1,278 | 0,150 | 0,50 % | 1,11 % | 0,056 |
| D | 215,87 | 0,163 | 1,266 | 0,181 | 0,74 % | 1,52 % | 0,077 |

La última columna divide todo el sobrecoste de las cinco adquisiciones por el tiempo medio de una de sus evaluaciones estructurales nuevas. Es una equivalencia descriptiva; los tiempos reales varían según el diseño.

| Edificio | Tiempo geométrico (s) | Tiempo aleatorio (s) | Tiempo NSGA-II directo (s) | Válidas G / A / N | Censuradas entre válidas G / A / N |
| --- | ---: | ---: | ---: | --- | --- |
| A | 240,55 | 242,33 | 245,25 | 10 / 10 / 10 | 9 / 9 / 9 |
| B | 229,63 | 224,31 | 227,22 | 10 / 10 / 10 | 9 / 9 / 9 |
| C | 321,38 | 328,86 | 357,48 | 10 / 10 / 10 | 9 / 9 / 7 |
| D | 217,48 | 210,97 | 225,39 | 10 / 10 / 10 | 7 / 9 / 9 |

Son tiempos instrumentados de simulación más algoritmos, cargando por igual los cinco iniciales a cada método. La ejecución física compartió esos iniciales: veinte llamadas por edificio, ochenta en total, equivalentes a ciento sesenta análisis X/Y. El tiempo físico de proceso acumulado fue 33,60 min, sin incluir preparación ni las figuras finales. No se suma tres veces la inicialización para atribuir tiempo físico de campaña.

## Tiempo observado para una calidad común

Objetivo descriptivo: alcanzar el HV final del control aleatorio de cada edificio. Esta regla se documentó durante la corrida de A, antes de conocer los frentes finales de los controles; es un análisis exploratorio, no un registro previo formal de todos los análisis. Cada celda muestra evaluación y tiempo acumulado registrado hasta el primer cruce; no se interpola un resultado no evaluado.

| Edificio | Objetivo HV/1,21 | Geométrico: evaluación / segundos | Aleatorio: evaluación / segundos | NSGA-II: evaluación / segundos |
| --- | ---: | --- | --- | --- |
| A | 0,157608 | 6 / 146,54 | 9 / 218,64 | 10 / 245,25 |
| B | 0,153169 | 6 / 138,25 | 9 / 202,31 | 7 / 160,24 |
| C | 0,174805 | 6 / 204,43 | 9 / 297,35 | 10 / 357,48 |
| D | 0,159925 | 6 / 133,23 | 10 / 210,97 | 10 / 225,39 |

Este tiempo acumulado suma simulación y sobrecoste asignado a cada registro; la selección ambiental de NSGA-II queda incluida en su total de método, con una pequeña diferencia respecto del acumulado por registros. No prueba tiempos hasta una calidad externa no observada.

## Surrogate y límites de interpretación

| Edificio | Adquisiciones geométricas efectivas | MAE prospectivo de μ |
| --- | ---: | ---: |
| A | 5/5 | 0,4739 |
| B | 5/5 | 0,9221 |
| C | 5/5 | 0,5356 |
| D | 5/5 | 0,7875 |

El MAE prospectivo compara la predicción previa con la nueva evaluación, sin reentrenar antes de medir el error. Con n0=5 el reparto 70/30 deja sólo una muestra de validación en la primera actualización; su R² no es informativo. No se usa para declarar precisión general.

Se detectaron **0 registros válidos fuera de la caja HV**. El archivo de auditoría identifica cualquier caso; no se recortaron respuestas para encajarlas.

La viabilidad computacional de este ciclo y la validación estructural son preguntas distintas. El refuerzo por cuantía, el confinamiento y la discretización son decisiones propias; el control sísmico y el estado último requieren verificación adicional. También faltan réplicas y presupuestos mayores para separar el efecto de la adquisición del azar. El sobrecoste medido con conjuntos de cinco a nueve datos no se extrapola automáticamente a cientos de evaluaciones.

La comparación con aleatorio y NSGA-II directo tampoco aísla la contribución específica del selector geométrico respecto de otros selectores que aprovechen el objetivo masa barato. Los frentes incluyen compromisos distintos; el mayor HV resume su cobertura bajo la escala declarada.

Los varios días del antecedente corresponden a un flujo diferente, con población 200, veinte generaciones, diseño/verificaciones y cachés propios. Estas mediciones no son una reproducción de esos tiempos ni permiten atribuir causalmente la diferencia sólo a la complejidad del edificio.

## Sensibilidad posterior de la referencia HV

Además de la referencia principal predeclarada, se recalcularon los mismos frentes, sin nuevas simulaciones, con ductilidad física de referencia 0 y 1. La masa de referencia conserva el máximo del dominio más su margen del 10 %. Es una comprobación posterior de sensibilidad, no un cambio del indicador principal. Las celdas muestran ventaja relativa del propuesto frente a aleatorio / NSGA-II.

| Edificio | μ de referencia 0 | μ de referencia 1 |
| --- | ---: | ---: |
| A | 29,51 % / 20,98 % | 26,10 % / 19,22 % |
| B | 40,43 % / 27,06 % | 37,82 % / 24,19 % |
| C | 24,60 % / 18,75 % | 22,17 % / 16,39 % |
| D | 33,01 % / 29,34 % | 29,42 % / 26,54 % |

## Evidencia y reproducción

- Protocolo previo y criterios: `docs-local/replica-orejon/protocolo_hipotesis_n5_B10.md`.
- Configuración completa: `03_Ensayos_y_Modelado/config/orejon_hipotesis_n5_B10_s20261031.json`.
- Ejecutor autónomo: `03_Ensayos_y_Modelado/tests/run_orejon_hypothesis.py`; adaptador: `src/experiments/orejon_problem.py`.
- Resultados por diseño, curvas, diagnósticos, resúmenes y figuras: `03_Ensayos_y_Modelado/data/results/orejon_hipotesis_n5_B10_s20261031_run02/`.
- Copias del código y de las entradas de la corrida: `source_snapshot.zip` e `input_snapshot.zip` en esa misma carpeta; incluyen manifiestos SHA256.
- Auditoría consolidada: `docs-local/replica-orejon/hipotesis_n5_B10/summary.json` y `summary.csv`; figuras `hv_por_presupuesto.png` y `tiempos_y_sobrecoste.png`.
- Pruebas: 34/34, incluyendo dominios, equivalencia de masa, presupuesto inicial permitido y referencia HV fija. Registro: `docs-local/replica-orejon/tests_hipotesis_n5.log`.

Desde la carpeta 03, con el entorno activado, se reproduce con:

```powershell
python tests/run_orejon_hypothesis.py --buildings A B C D --output nombre_nuevo
```

La salida debe ser nueva. Se conserva el primer intento abortado por permisos del directorio temporal, sin cambiar protocolo ni semilla. No se modificaron resultados históricos.
