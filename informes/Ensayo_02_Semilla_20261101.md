# Ensayo 02: semilla 20261101 con límite de deriva entre pisos

## Resultado y decisión provisional

**La nueva semilla no confirma superioridad frente al muestreo aleatorio.** La selección geométrica obtiene un hipervolumen final 10,12 % menor que el control aleatorio, aunque supera a NSGA-II directo en 11,11 %. El promedio de hipervolumen durante las consultas queda prácticamente empatado con el aleatorio. Estos datos justifican continuar con una comprobación acotada de la hipótesis; no justifican afirmar que el método ya es mejor, ni descartar toda la línea a partir de una sola semilla.

El resultado negativo se conserva íntegro. La semilla se fijó antes de consultar respuestas y no se sustituyó por otra más favorable. El criterio principal de lectura es la calidad final del conjunto verificado bajo igual presupuesto; AUC, IGD+ empírico y tiempo son complementarios.

## Estado del código recibido y correcciones

Se recibieron cambios sin commit en `pushover_runner.py` y `runner.py`: medición de deriva por piso, límite opcional por dirección y exportación parcial de esos diagnósticos. Se conservaron esos cambios y una copia del diff inicial en `docs-local/cierre-ensayo-01/cambios-recibidos.patch`. La suite de partida pasó 16/16 pruebas.

Se identificaron y corrigieron los siguientes problemas:

1. **Interpolación incorrecta al cambiar el piso crítico.** Interpolar el máximo de las derivas entre dos pasos no equivale a encontrar el primer cruce del límite por cada piso. Por ejemplo, para derivas `[0,02;0,01] → [0,025;0,04]`, el cruce de 0,03 está a 2/3 del incremento, no a 1/2. Ahora se interpolan los desplazamientos y las derivas firmadas de cada piso y se toma el primer cruce. También se cubre inversión de signo.
2. **Diagnóstico bidireccional mezclado.** La causa de terminación y la curva pertenecían al eje gobernante, pero las banderas de caída resistente y límite local combinaban ejes mediante AND/OR. Ahora los campos globales corresponden al eje gobernante y se conserva un diagnóstico independiente para X e Y, con sus causas, ductilidades, desplazamientos y perfiles.
3. **Falta de conservación de la trayectoria local.** Se guardan matrices de deriva de todos los pisos por paso y dirección en `capacity_curves.npz`, además de las curvas globales y sus diagnósticos.
4. **Residuo bilineal no independiente.** Al despejar Δy a partir del área y usarlo para verificar esa misma área, el residuo era cero por construcción. Ahora Δy se calcula desde la rigidez secante final y el área se comprueba de manera independiente. Se conserva el rechazo de curvas sin fluencia identificable.
5. **Límites no finitos.** Se rechazan límites de deriva NaN o infinitos, además de cero y negativos.

Se añadieron cinco pruebas de regresión. La suite final pasó **21/21**. Esto verifica los casos implementados y las regresiones existentes; las hipótesis de confinamiento, torsión, límites del acero y discretización del modelo aún requieren justificación física independiente.

## Configuración fijada antes de la corrida

| Parámetro | Valor |
| --- | --- |
| Modelo | `portico_prueba_var.e2k`: pórtico 3D de tres pisos, H=9,9 m |
| Espacio de diseño | Seis grupos de sección, ocho alternativas por grupo; 262 144 diseños |
| Semilla | **20261101**, elegida explícitamente, sin selección Maximin ni consulta previa de respuestas |
| Muestra inicial y presupuesto | Diez diseños iniciales comunes; treinta consultas por método |
| Objetivos | Masa sísmica mínima y ductilidad gobernante `min(μX,μY)` máxima |
| Direcciones | X e Y con reconstrucción independiente del modelo |
| Demanda de referencia | `Vreq,d(x)=0,15·M(x)·g`, comprobada contra Vy bilineal |
| Estado de terminación | Primero entre caída de resistencia al 80 % del máximo registrado y deriva entre pisos de 0,03 en cada eje |
| Tope global de respaldo | 0,065·H; las curvas que solo alcanzan ese tope se consideran censuradas y no válidas en este ensayo |
| Discretización de carga | 160 incrementos nominales; P–Δ activado; patrón lateral proporcional a masa |
| Sustituto | RF propio, 60 árboles, profundidad máxima 10, partición interna 70/30 |
| Optimización sobre sustituto | NSGA-II propio: población 60, 35 generaciones |
| Selector | `conditional_geometry`, tolerancia de no convexidad 0,001; 300 muestras inversas extra |
| Exploración periódica | **Desactivada**, para examinar la política geométrica sin la mezcla periódica del piloto anterior |

El 3 % y el coeficiente 0,15 son parámetros exploratorios de este benchmark, no una acreditación reglamentaria ni criterios universales de seguridad. La deriva se mide entre nodos maestros de diafragmas; no representa automáticamente el máximo de todos los puntos de planta bajo torsión. Masa sísmica tampoco equivale a coste o masa total de materiales.

La configuración exacta está en [ensayo_02_deriva03_s20261101.json](../config/ensayo_02_deriva03_s20261101.json). La definición y varios parámetros cambiaron respecto de la corrida histórica: sus HV y ductilidades no deben compararse directamente.

## Respuestas verificadas

| Método | Válidas | HV final ↑ | HV medio por consulta ↑ | IGD+ empírico ↓ | Puntos del frente | Tiempo instrumentado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometría + RF | 30/30 | **0,787665** | **0,694151** | **0,061232** | 8 | 25,03 s |
| Aleatorio | 30/30 | **0,876392** | 0,693418 | 0,063857 | 5 | 19,54 s |
| NSGA-II directo | 30/30 | 0,708890 | 0,645519 | 0,084722 | 7 | 18,22 s |

El HV medio del geométrico supera al aleatorio solo un 0,106 %: se interpreta como un empate práctico en esta ejecución, sin prueba estadística. El método geométrico tarda un 28,09 % más que el aleatorio según los bloques instrumentados. Estos tiempos atribuyen a cada método el coste de la inicialización compartida y excluyen exportación y otros trabajos; no son el tiempo completo de la sesión.

| Extremo observado | Geometría + RF | Aleatorio | NSGA-II directo |
| --- | ---: | ---: | ---: |
| Masa mínima [t] | 160,0474 | 165,9466 | 165,8290 |
| Ductilidad máxima | 2,004728 | 2,195613 | 2,004728 |

Cada extremo puede corresponder a un diseño distinto; no debe combinarse masa mínima con ductilidad máxima para inventar un candidato. El geométrico alcanza una masa mínima un 3,55 % menor que el aleatorio, pero el aleatorio descubre mayor ductilidad. La máxima ductilidad del geométrico ya estaba en la muestra inicial común: sus veinte consultas adicionales no mejoraron ese extremo.

![Frentes verificados y trayectoria del hipervolumen](../data/results/ensayo_02_portico_3pisos_deriva03_s20261101/pareto_and_hv_comparison.png)

El gráfico muestra la concentración del geométrico en la región de menor masa, mientras el aleatorio extiende la región de mayor ductilidad. Es compatible con explotación localizada del frente predicho, pero una sola corrida no identifica causalmente cuál componente la provoca. Un menor IGD+ empírico no contradice el menor HV: los indicadores ponderan de forma diferente la cobertura y la distancia a una referencia finita.

Las veinte consultas activas usaron la rama no convexa. El error absoluto prospectivo medio de ductilidad fue **0,03852**. Ese error caracteriza los puntos que el propio selector consultó; no mide precisión en todas las regiones desconocidas. Un sustituto preciso en la zona visitada puede seguir sin descubrir otro extremo importante. No hay evidencia estructural en esta corrida para evaluar el aporte de la rama de rodilla.

## Comprobaciones posteriores

- Los diez vectores iniciales coinciden en los tres métodos; no hay duplicados dentro de cada método. Los noventa registros equivalen a **setenta diseños únicos: setenta pushovers en X y setenta en Y**, es decir, 140 análisis direccionales en total.
- Todos los candidatos resultaron válidos con los criterios de este ensayo. El menor cociente capacidad/demanda observado fue **1,50384**. La restricción basal no eliminó diseños en esta semilla.
- Todas las respuestas terminaron por el límite local de deriva, con perfiles y trayectorias de ambos ejes dentro de 0,03, incluida la interpolación del último paso. No hay valores aceptados por alcanzar solamente el tope global ni fallos numéricos convertidos en ductilidad válida.
- Se recalcularon los HV desde los objetivos guardados y coinciden con el resumen. La huella del código/configuración coincide con la de la corrida.
- Se varió el punto de referencia normalizado entre `(1,05;1,05)`, `(1,1;1,1)`, `(1,2;1,2)`, `(1,5;1,5)` y `(2;2)`: el orden se mantuvo **aleatorio > geométrico > NSGA-II** en los cinco casos. Esto es una sensibilidad limitada a referencias diagonales en la misma escala, no una garantía para cualquier referencia.
- Se refinaron a 320 incrementos los diseños de máxima ductilidad de cada método. Son tres comprobaciones sobre **dos diseños únicos**, porque geométrico y NSGA-II comparten el mismo extremo inicial. Los cambios relativos de μ fueron **0,00629 %** y **0,00272 %**; mantuvieron validez. Es una buena estabilidad local frente al paso, no una validación de todas las secciones, mallas o parámetros físicos. Estas comprobaciones adicionales están fuera del presupuesto de búsqueda.
- Los cuatro artefactos del piloto histórico conservaron sus SHA-256 originales.

## Qué significa para la hipótesis

Si la hipótesis es que la regla geométrica obtiene sistemáticamente un mejor frente que elegir consultas al azar bajo igual presupuesto, **esta semilla aporta evidencia desfavorable al HV final**, no una confirmación. Tampoco demuestra que el método sea inútil: mejora la región de baja masa y supera al control evolutivo dentro del presupuesto muy corto de dos generaciones nuevas.

Mi recomendación es **seguir con un experimento pequeño y predefinido**, antes de una campaña grande o de abandonar la investigación: fijar varias semillas adicionales sin observar resultados, mantener esta configuración y comparar diferencias pareadas de HV. Reportar también el tamaño de la mejora, su variabilidad y el tiempo. Para identificar mecanismos, ejecutar después las ablaciones ya disponibles con el mismo protocolo; no cambiar simultáneamente tolerancia, RF, restricciones y exploración para intentar ganar esta semilla.

Un resultado consistentemente nulo o negativo también puede ser una conclusión de investigación útil si el objetivo es estudiar cuándo funciona la política y por qué. Si la continuidad depende de demostrar una mejora práctica, esa decisión debe apoyarse en réplicas y un umbral de utilidad previamente definido, no en contar indicadores favorables de esta corrida.

## Evidencia y reproducción

- [Resumen completo y procedencia](../data/results/ensayo_02_portico_3pisos_deriva03_s20261101/experiment_summary.json).
- [Tabla de evaluaciones](../data/results/ensayo_02_portico_3pisos_deriva03_s20261101/evaluations_log.csv).
- [Análisis independiente de integridad y sensibilidad](material/cierre-ensayo-01/analisis_semilla.json).
- [Registro de 21 pruebas](material/cierre-ensayo-01/pruebas-despues.txt).

Desde la raíz `TESIS`, puede repetirse conservando la corrida original con:

```powershell
& .\03_Ensayos_y_Modelado\.venv\Scripts\python.exe -B .\03_Ensayos_y_Modelado\tests\run_first_trial.py --config .\03_Ensayos_y_Modelado\config\ensayo_02_deriva03_s20261101.json --output-subdir replica_ensayo02_20261101
```

El resumen conserva versiones exactas y hashes del modelo y de `src`. Los cambios recibidos y las correcciones de esta revisión permanecen sin commit; el diff final y los archivos nuevos se conservan también bajo `docs-local/cierre-ensayo-01`. No se alteraron capítulos académicos para declarar como aprobadas las decisiones exploratorias del ensayo.
