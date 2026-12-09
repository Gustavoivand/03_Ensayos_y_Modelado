# Ensayo 03: límite local 0,007 y presupuesto 50

## Resultado

Se ejecutó la petición del investigador: límite de deriva **entre pisos 0,007 (0,7 %) en X e Y**, presupuesto **50 evaluaciones por método**, semilla **20261101**. Se creó una configuración y una carpeta de resultados nuevas. Se mantuvieron los demás parámetros del ensayo 02: modelo piloto 3D de tres pisos, diez diseños iniciales compartidos, demanda `0,15P(x)`, 160 incrementos nominales, RF 70/30 y selección geométrica sin exploración aleatoria periódica. El código del evaluador no cambió para esta corrida.

**En esta semilla y configuración, el geométrico supera a los dos controles en hipervolumen final.** La ventaja es de **28,42 % frente al aleatorio** y **18,91 % frente a NSGA-II directo**. Esto aporta evidencia preliminar favorable a la hipótesis de calidad por presupuesto de consultas. No demuestra superioridad general ni ahorro de tiempo.

| Método | Diseños válidos | HV final ↑ | HV medio por consulta ↑ | IGD+ empírico ↓ | Frente | Tiempo instrumentado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometría + RF | 23/50 | **1,177439** | **1,004631** | **0,0049** | 7 | 34,01 s |
| Aleatorio | 38/50 | 0,916861 | 0,771543 | 0,1877 | 4 | 11,88 s |
| NSGA-II directo | 45/50 | 0,990222 | 0,809936 | 0,0989 | 4 | 12,29 s |

El HV normalizado puede superar uno: con referencia `(1,1;1,1)` la caja normalizada tiene área 1,21. No es un porcentaje de rendimiento. El IGD+ usa el frente empírico conjunto de esta corrida. El tiempo es la suma instrumentada de simulación y algoritmo, con la inicialización atribuida a cada método; no incluye todo el trabajo de exportación y auditoría.

## Validez y comportamiento

Todos los métodos consumieron sus cincuenta consultas, incluidas las descartadas. Los 27 descartes del geométrico, 12 del aleatorio y 5 de NSGA-II fueron por **cortante basal insuficiente** según el criterio implementado. No se contaron como frente válido. El geométrico produce menos soluciones válidas, pero su archivo válido cubre mejor la región de compromiso bajo esta referencia.

Los extremos observados entre diseños válidos son:

| Método | Masa mínima [t] | Ductilidad máxima |
| --- | ---: | ---: |
| Geometría + RF | 160,8664 | 1,319012 |
| Aleatorio | 163,9906 | 1,304730 |
| NSGA-II directo | 165,2986 | 1,323388 |

Masa mínima y ductilidad máxima no necesariamente pertenecen al mismo diseño. NSGA-II consigue una ductilidad máxima ligeramente mayor que el geométrico, pero no obtiene el mejor HV conjunto. Las cuarenta adquisiciones del geométrico fueron 39 selecciones por rama no convexa y una selección con frente de dos puntos; no se ejercitó la rama de rodilla de un frente convexo con tres o más puntos.

El límite 0,007 se aplica como **criterio de terminación de capacidad** en nodos maestros de diafragma. No constituye una comprobación de deriva demandada por un sismo, ni acredita cumplimiento reglamentario integral. La ductilidad reportada corresponde al estado límite usado para truncar la curva, y cambia al modificar ese límite.

## Verificación

- Se verificaron cincuenta vectores distintos por método y la misma muestra inicial común. Los 150 registros representan **130 diseños únicos**, con 260 curvas direccionales almacenadas.
- Se verificaron los límites locales de ambos ejes en las trayectorias guardadas y los criterios de resistencia de todos los candidatos aceptados. El objetivo de ductilidad coincide con `min(μX,μY)`.
- Los HV recalculados desde el frente guardado coinciden con los del resumen; la huella de código y configuración coincide con la corrida.
- La clasificación **geométrico > NSGA-II > aleatorio** se conserva para referencias normalizadas diagonales de 1,05; 1,1; 1,2; 1,5 y 2. La comprobación se limita a esos puntos de referencia.
- Se reevaluó con 320 incrementos el diseño de mayor ductilidad válida de cada método, fuera del presupuesto de búsqueda. Los tres conservaron su validez; μ cambió **0,1252 %**, **0,0435 %** y **0,1483 %**, respectivamente. Esta es una comprobación local de discretización, no una validación física completa del modelo ni del frente entero.

Dentro de la escala común de **este ensayo**, los HV a las consultas 30 y 50 fueron:

| Método | HV a B=30 | HV a B=50 |
| --- | ---: | ---: |
| Geometría + RF | 1,174298 | 1,177439 |
| Aleatorio | 0,812279 | 0,916861 |
| NSGA-II directo | 0,847029 | 0,990222 |

El geométrico ya llevaba ventaja a la consulta treinta; las veinte consultas finales elevaron su HV solo **0,268 %**. Por tanto, la mejora respecto del relato del ensayo 02 no puede atribuirse simplemente al mayor presupuesto: también cambió el estado límite, la factibilidad y la respuesta aprendida. Los HV de ensayos con distinta normalización y distinto objetivo físico no deben compararse directamente.

## Lectura de la hipótesis

Este resultado favorece continuar la investigación con réplicas previamente fijadas. La evidencia sigue siendo mixta entre las dos configuraciones estudiadas: antes ganó el aleatorio; ahora gana el geométrico. Eso sugiere estudiar la dependencia respecto del estado límite y de las restricciones, sin seleccionar únicamente los casos favorables. La ventaja actual es por presupuesto de consultas, con mayor tiempo y menor tasa de factibilidad del selector geométrico.

## Archivos

- [Configuración exacta](../config/ensayo_03_deriva007_B50_s20261101.json).
- [Resumen, versiones y procedencia](../data/results/ensayo_03_portico_3pisos_deriva007_B50_s20261101/experiment_summary.json).
- [Evaluaciones](../data/results/ensayo_03_portico_3pisos_deriva007_B50_s20261101/evaluations_log.csv).
- [Auditoría numérica](material/ensayo-03-deriva007/verificacion.json).
- [Comparación gráfica](../data/results/ensayo_03_portico_3pisos_deriva007_B50_s20261101/pareto_and_hv_comparison.png).

Reproducción desde la raíz `TESIS`, conservando la corrida existente:

```powershell
& .\03_Ensayos_y_Modelado\.venv\Scripts\python.exe -B .\03_Ensayos_y_Modelado\tests\run_first_trial.py --config .\03_Ensayos_y_Modelado\config\ensayo_03_deriva007_B50_s20261101.json --output-subdir replica_ensayo03_007_B50
```
