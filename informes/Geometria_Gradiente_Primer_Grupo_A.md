# Primer grupo de la campaña de adquisición geométrica

Fecha de revisión 2026-11-03. Resultado preliminar de las tres primeras semillas del pórtico A, con ocho políticas, veinte diseños iniciales compartidos y presupuesto total de cincuenta consultas por trayectoria.

## Condiciones y verificaciones

La campaña emplea el evaluador 2D con `gradientInelasticBeamColumn` y una cuadratura de Simpson explícita. La configuración es `03_Ensayos_y_Modelado/config/geometria_20261103/gradient_v2.json`. Las longitudes características dependen de las secciones y de los miembros, según las hipótesis documentadas en `docs-local/GEOMETRIA_DIAGNOSTICO_GRADIENTE.md`. La calibración experimental de estas hipótesis permanece pendiente.

Los cuarenta diseños de control superaron los ocho casos de sensibilidad. La máxima diferencia relativa en ductilidad o cortante máximo fue 0,291 %, inferior al umbral del 5 %. Las 63 pruebas de regresión pasaron. La referencia exhaustiva del pórtico A contiene 625 diseños con respuesta admisible.

Las semillas examinadas son 2588673155, 374482018 y 2297051861. Se verificaron 24 trayectorias completas y 1200 consultas lógicas. Los pools iniciales coinciden entre políticas para cada semilla. Cada trayectoria contiene cincuenta diseños distintos. El entrenamiento utilizó todas las respuestas admisibles conocidas. Una recomputación independiente del hipervolumen por franjas reprodujo los 1200 valores registrados con diferencia máxima cero en la aritmética utilizada.

## Hipervolumen final

Los porcentajes representan `HV observado / HV del frente exhaustivo`, con normalización fija del catálogo y referencia normalizada (1.1, 1.1). Todas las políticas parten de una cobertura media del 78,05 % al completar las veinte consultas iniciales.

| Política | Rodilla / GAP / aleatorio | Cobertura media a B50 | Diferencia frente a mix_A | Victorias frente a mix_A |
|---|---|---:|---:|---:|
| mix_A | 0 / 0 / 100 % | 90,70 % | — | — |
| mix_B | 25 / 25 / 50 % | 88,78 % | −1,92 puntos porcentuales | 0/3 |
| mix_C | 50 / 25 / 25 % | 86,47 % | −4,22 puntos porcentuales | 0/3 |
| mix_D | 25 / 50 / 25 % | 86,12 % | −4,58 puntos porcentuales | 0/3 |
| mix_E | 50 / 50 / 0 % | 85,82 % | −4,88 puntos porcentuales | 0/3 |
| Rodilla pura | 100 / 0 / 0 % | 87,11 % | −3,58 puntos porcentuales | 0/3 |
| GAP puro | 0 / 100 / 0 % | 86,38 % | −4,32 puntos porcentuales | 0/3 |
| Condicional | Regla según forma del frente | 84,43 % | −6,27 puntos porcentuales | 0/3 |

La selección aleatoria sobre el frente estimado obtuvo mayor hipervolumen final en las tres semillas, frente a cada alternativa geométrica. La mezcla B fue la alternativa más cercana en promedio. La ventaja del control aleatorio se aprecia especialmente en las adquisiciones finales de las curvas medias.

![Evolución y frente observado](../03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis_first_group/evolution_pareto_A.png)

La figura de Pareto reúne soluciones de las tres semillas por política. Esa unión tiene un presupuesto acumulado mayor que una trayectoria B50. La comparación principal utiliza los resultados individuales pareados de la tabla.

## Error prospectivo y ramas efectivas

Se registró la predicción antes de consultar cada diseño. La distancia utiliza objetivos normalizados del mismo diseño, con masa calculada directamente y ductilidad predicha. Los errores medios normalizados fueron 0,0619 para mix_A, 0,0717 para mix_B, 0,0596 para mix_C, 0,0655 para mix_D, 0,0667 para mix_E, 0,0712 para rodilla pura, 0,0721 para GAP puro y 0,0652 para la regla condicional.

Mix_C obtuvo un error predictivo medio ligeramente menor que mix_A y un hipervolumen final inferior. En este grupo, reducir el error en los puntos seleccionados no coincide necesariamente con ampliar la cobertura multiobjetivo.

Ninguna de las 720 adquisiciones posteriores a la inicialización requirió reemplazar la rama solicitada por selección aleatoria. La regla condicional utilizó la cuerda no convexa en sus noventa adquisiciones. En mix_B se ejecutaron 24 rodillas, 31 GAP y 35 puntos aleatorios. Las diferencias respecto a las proporciones nominales corresponden al sorteo por paso establecido en el protocolo.

## Interpretación y continuidad

Estos resultados son preliminares y desfavorables al aporte adicional de la preferencia geométrica en el pórtico A. Las tres semillas constituyen una revisión del arranque. Las pruebas bilaterales de signos dan p=0,25 y el análisis parcial mantiene desactivada la corrección confirmatoria de las 28 comparaciones previstas. La conclusión global queda pendiente de completar las treinta semillas y los cuatro pórticos.

La continuación completa los oráculos B–D y las trayectorias pendientes. La evidencia del primer grupo queda conservada en `03_Ensayos_y_Modelado/data/results/geometria_gradient_v2_run/analysis_first_group`, incluidos `runs.csv`, `steps.csv`, `paired_comparisons.csv`, `reference_A.json`, `audit.json` y las figuras. El estado del proceso se registra en `execution_status.json` y la salida en `background.stdout.log` y `background.stderr.log`.
