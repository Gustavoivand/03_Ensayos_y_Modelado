# Contraste con Zhang et al. (2023): novedad y líneas futuras

2 de noviembre de 2026. Borrador de análisis académico. Las propuestas experimentales siguientes no modifican las campañas existentes ni constituyen decisiones aprobadas. No se ejecutaron simulaciones nuevas.

## Dictamen provisional

El paper es pertinente para relacionar aprendizaje, geometría e hipervolumen, pero su algoritmo no equivale al procedimiento implementado. La diferencia identifica una contribución candidata; no acredita originalidad frente a toda la literatura. Aleatorio y NSGA-II directo son controles válidos para preguntas concretas, aunque insuficientes para atribuir la mejora a la geometría o establecer superioridad frente a métodos especializados en evaluaciones costosas.

La prioridad del investigador es calidad con presupuesto limitado de evaluaciones reales. La convergencia queda como pregunta independiente para futuras investigaciones.

## Fuentes y trazabilidad

Zhang, X.; Lin, X.; Xue, B.; Chen, Y.; Zhang, Q. (2023). *Hypervolume Maximization: A Geometric View of Pareto Set Learning*. NeurIPS 36. [PDF oficial](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf). Copia íntegra en `01_Investigacion/Zhang et al., 2023.pdf`; texto auxiliar en `docs-local/extraccion-pdf/Zhang_2023.txt`. Páginas físicas y numeradas del cuerpo principal coinciden. Se revisaron las secciones 1–7 y los pasajes teóricos relevantes.

Método propio contrastado con `03_Ensayos_y_Modelado/src/experiments/runner.py` (`_run_active_geometry_method`), `src/optimization/geometry.py` y `docs-local/CONTEXTO.md`. No se utilizó como definición vigente la nota preliminar de septiembre.

## Comparación técnica

Ambos enfoques usan aprendizaje para aproximar compromisos multiobjetivo y reconocen que la forma del frente y la distribución de soluciones importan. La geometría interviene en operaciones distintas.

| Aspecto | Zhang et al. (2023) | Método implementado |
| --- | --- | --- |
| Qué aprende | Generador neuronal: ángulo/preferencia → diseño, xβ(θ). | Sustituto: diseño → respuesta costosa predicha. |
| Finalidad | Representar el conjunto Pareto y generar diseños para preferencias nuevas. | Decidir consultas reales para mejorar el archivo verificado con pocas simulaciones. |
| Geometría | Distancias proyectadas en coordenadas polares; funciones PSL-HV1 y PSL-HV2. | Cadena convexa inferior, rodilla, brecha y cuerda del frente predicho normalizado. |
| Búsqueda | Actualización de la red por gradientes a través de los objetivos. | RF, NSGA-II interno, selección geométrica y búsqueda inversa de un diseño no evaluado. |
| Papel del HV | Principio de construcción de la función de entrenamiento. | Métrica de desempeño; el selector no maximiza explícitamente EHVI ni ΔHV. |
| Dominio | Formulación continua y generador neuronal. | Catálogo discreto de secciones; masa barata y simulación sin gradientes usados por el optimizador. |
| Recursos | Entrenamiento e inferencia; lotes de 256 y 1000 iteraciones para varios métodos (p. 8–9). | Presupuesto B total de consultas reales, con inicialización e intentos inválidos. |

Evidencia del paper: generador y objetivo en p. 3; coordenadas polares en p. 4; funciones y algoritmo en p. 5; comparación y limitaciones en p. 9–10. «Surrogate hypervolume function» en p. 5 designa una función alternativa de entrenamiento; no equivale a un RF que predice respuesta estructural.

La rama no convexa propia es más específica que «consultar el mayor gap»: identifica el bolsillo de máxima separación de la cadena convexa, amplía su intervalo para incluir la rodilla y selecciona por distancia a la cuerda resultante. La búsqueda inversa usa archivo de candidatos, vecinos y candidatos aleatorios, prioriza factibilidad predicha y proximidad al objetivo y excluye diseños evaluados. Generar candidatos aleatorios no garantiza que regiones desconocidas reciban evaluaciones reales.

## Novedad candidata

Formulación prudente:

> Se propone y evalúa una política secuencial de adquisición para optimización biobjetivo con un objetivo barato y otro costoso, que utiliza la geometría del frente predicho para condicionar la elección entre rodilla y una construcción de brecha/cuerda, con el propósito de mejorar la calidad del archivo verificado bajo un presupuesto limitado de evaluaciones reales.

Usar RF, NSGA-II, rodillas, convexificación o reentrenamiento no establece por sí solo novedad. La contribución candidata reside en la especificación y utilidad de la política combinada. Ser diferente tampoco implica ser mejor.

Antecedentes prioritarios para delimitarla:

1. Lin et al. (2022), [*Pareto Set Learning for Expensive Multi-Objective Optimization*](https://arxiv.org/abs/2210.08495): el resumen confirma presupuesto limitado, aprendizaje del conjunto Pareto y búsqueda de adquisición. Más próximo en régimen de información que PSL-HV. Esta revisión se limita al resumen; no se atribuyen ecuaciones ni garantías.
2. Konaković Luković et al. (2020), [DGEMO](https://papers.nips.cc/paper_files/paper/2020/hash/cd3109c63bf4323e6b987a5923becb96-Abstract.html): el resumen oficial confirma representación Pareto por partes y selección por diversidad y mejora de HV. La geometría para decidir evaluaciones costosas ya tiene antecedentes.
3. Tang, Wang y Xiong (2023), [SAEA-KPF](https://doi.org/10.1016/j.swevo.2023.101252): resumen y fragmentos editoriales describen estimación del frente, identificación de rodillas, agregación, Kriging y adquisición EI. Es próximo a la rama de rodilla, aunque orientado a soluciones preferidas. Falta leer el texto completo antes de afirmar diferencias exhaustivas.

## Comparación propuesta para campañas nuevas

Conservar los resultados históricos y distinguir dos preguntas: si el sistema completo aprovecha B mejor que los controles directos y si la regla geométrica aporta frente a otros selectores dentro del mismo sistema.

El control prioritario compartiría inicialización, RF, restricciones, NSGA-II interno y candidatos admisibles, seleccionando aleatoriamente entre no dominados predichos no evaluados. Compartir componentes e hiperparámetros no significa compartir observaciones futuras: cada trayectoria diverge con sus consultas. Para aislar estrictamente la elección del objetivo geométrico, mantener también la construcción del conjunto de candidatos de búsqueda inversa y cambiar solo su regla de selección.

Después: rodilla sola, brecha sola y mejora de HV predicha con el mismo sustituto. Esta última no es EHVI si no integra incertidumbre. Como comparador externo especializado, considerar EHVI con q=1 o ParEGO, adaptando la búsqueda al catálogo discreto y conservando exacta la masa barata. [Daulton et al. (2020)](https://proceedings.nips.cc/paper_files/paper/2020/hash/6fec24eac8f18ed793f5eaad3dd7977c-Abstract.html) es el antecedente de qEHVI; cualquier adaptación debe identificarse.

Fijar B total, inicialización y semillas pareadas, evaluador congelado y referencia HV común previa. Separar consultas reales de evaluaciones del sustituto. Medir HV final verificado, trayectoria/AUC, factibilidad, cobertura de extremos y tiempo total. Para comparar un método orientado a rodillas, añadir calidad regional: HV no representa por sí solo su finalidad. No comparar directamente tiempos ni cifras de HV entre artículos con otros problemas y escalas.

## Qué convergencia podría investigarse

La sección 5 del paper distingue estimación estadística del HV y generalización de PSL-HV1. En p. 6–7 separa errores de generalización, optimización y aproximación. Supone pequeño el error de optimización hacia una solución local y discute el de aproximación. La tasa de orden 1/√N se refiere a términos estadísticos bajo supuestos sobre objetivos y red: N son muestras angulares, no B simulaciones estructurales. En p. 10 reconoce óptimos locales. Esas garantías no se transfieren al RF y la política propios.

Líneas futuras concretas:

1. **Definir qué converge:** error del sustituto, estabilidad del frente predicho, HV del archivo real o recuperación del Pareto verdadero. Son propiedades diferentes.
2. **Consistencia discreta:** con catálogo finito, evaluador fijo y consultas nuevas hasta agotar el dominio, se recupera el Pareto de ese evaluador. Es exhaustividad elemental, no eficiencia con B pequeño. Antes de atribuirla al código, probar ausencia de bloqueos o parada prematura.
3. **Cobertura:** estudiar una variante con exploración real explícita. En dominio finito, una mezcla con probabilidad εt cuya suma diverja y muestreo de soporte completo ofrece una vía de análisis bajo condiciones apropiadas. No atribuirla a campañas sin esa exploración.
4. **Propagación de errores:** separar error predictivo, aproximación Pareto por NSGA-II y búsqueda inversa; estudiar cuándo cambian la selección. Analizar normalización, tolerancia de convexidad y frentes desconectados, pequeños o casi colineales.
5. **Vínculo con utilidad:** comprobar si la señal geométrica predice ΔHV real o cobertura regional. Registrar señal, predicción, respuesta y ganancia marginal. Gran brecha no implica mejora ni reducción del error en cada paso.

Con archivo acumulado, evaluador fijo y referencia fija, el HV verificado no disminuye al añadir observaciones válidas. Si está acotado, su valor converge como sucesión monótona, pero puede estabilizarse por debajo del óptimo. Esto no certifica convergencia del sustituto ni recuperación del Pareto verdadero. Censura, fallos y convenciones del simulador determinan además qué problema se optimiza: consistencia respecto al evaluador no equivale a validación física.

Es posible sostener una hipótesis empírica de eficiencia a B limitado sin resolver estas preguntas. La afirmación debe indicar problemas, presupuestos, controles y variabilidad observados. La revisión de originalidad sigue abierta hasta cotejar los antecedentes próximos y rastrear sus referencias y trabajos posteriores.
