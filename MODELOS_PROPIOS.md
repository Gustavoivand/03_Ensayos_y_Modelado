# Usar tus propios pórticos sin asistencia

Puedes preparar y ejecutar tus propios modelos de pórticos de concreto armado con vigas y columnas rectangulares. ETABS proporciona geometría, secciones, armado y cargas mediante `.e2k`; la evaluación no lineal se realiza en OpenSeesPy. No necesitas modificar `src` ni solicitar nuevas semillas a una IA.

## 1. Preparar el modelo en ETABS

- Utiliza secciones rectangulares de concreto, vigas horizontales y columnas verticales. Define apoyos y un diafragma rígido por nivel, asignado a los nodos de ese piso; esa hipótesis permite medir deriva local en este flujo.
- Las secciones de columnas que pueden variar deben comenzar con `VAR-C_` o `VAR_C_`. Las de vigas variables, con `VAR-V_` o `VAR_V_`. Deben tener su tipo columna/viga correctamente definido. Ejemplos: `VAR-C_40X40-V1`, `VAR-V_30X50-V1`.
- Incluye en el archivo el catálogo completo de alternativas que quieras ofrecer al optimizador, con dimensiones, material y armado explícitos. El catálogo de columnas y el de vigas se mantienen separados. Las secciones sin prefijo `VAR` permanecen fijas.
- Define materiales, fuente de masa y cargas gravitacionales. El importador procesa cargas uniformes gravitacionales de vigas, cargas verticales nodales y ciertas cargas de losas convertidas a cargas nodales. Las losas no se construyen como elementos de cascarón con rigidez propia.
- Declara el armado longitudinal y transversal. La ausencia de algunos campos puede activar valores predeterminados del importador; revisa su traducción antes de atribuir significado físico al resultado.
- Exporta un archivo de texto `.e2k` y cópialo a `data/e2k/`. No basta con renombrar un `.edb`.

El preparador realiza una inspección básica de topología, unidades, secciones, grupos variables y diafragmas. No es un verificador exhaustivo de todos los registros posibles de ETABS: liberaciones, offsets, resortes, enlaces y otras características no implementadas no deben formar parte del problema que pretendes representar con este flujo. Los modelos de referencia incluidos muestran el contrato de entrada actualmente comprobado.

## 2. Abrir el entorno

En PowerShell, entra a `03_Ensayos_y_Modelado` y utiliza Python 3.12 con las dependencias del proyecto:

```powershell
Set-Location "D:\02.Estudios\1.UNI\2026-II\TESIS\03_Ensayos_y_Modelado"
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
```

Las rutas relativas de los ejemplos siguientes parten de esta carpeta. El preparador también admite una ruta absoluta a un `.e2k` externo; conservar el modelo dentro del proyecto facilita trasladarlo a otra máquina.

## 3. Inspeccionar, evaluar el diseño inicial y crear la configuración

Suponiendo que tu archivo se llama `data/e2k/mi_portico.e2k`:

```powershell
python tests/prepare_experiment.py --e2k data/e2k/mi_portico.e2k --name mi_portico_007_B50 --cs-x 0.15 --cs-y 0.15 --drift-limit 0.007 --budget 50 --n-initial 10 --num-seeds 10 --seed-base 20261102 --evaluate-seed
```

**Los coeficientes 0,15 son solo un ejemplo. Debes sustituirlos por los que definan tu ensayo.** El programa exige introducir X e Y explícitamente: utiliza `Vreq,d(x)=Cs,d·M(x)·g`, no calcula por su cuenta una norma sísmica.

Las configuraciones nuevas adoptan el promedio `(muX+muY)/2`, bilineal de tres puntos con segunda rama inclinada y caída al 85 % del máximo. Los ejes se conservan por separado; un eje fallido impide aceptar el promedio. La curva y Δy/Δu escalares del reporte pertenecen al eje de menor ductilidad, no a una curva del promedio. `has_censored_axis` indica que algún eje terminó en el tope de desplazamiento sin observar la caída prescrita.

`--drift-limit 0.007` sigue siendo aquí una **parada local exploratoria del pushover**. No implementa el control de deriva de demanda sísmica de Orejón. Para la reconstrucción independiente A–D, que separa esos conceptos, utiliza `tests/run_orejon_reconstruction.py` y `config/orejon_reconstruccion.json`; decisiones y resultados en `../docs-local/REPLICA_OREJON_ABCD.md`.

El comando:

1. Lee tu modelo e imprime nodos, elementos, pisos, grupos de decisión y tamaño del espacio discreto.
2. Genera semillas reproducibles sin seleccionarlas por respuestas físicas.
3. Con `--evaluate-seed`, ejecuta el diseño inicial en X/Y con tu límite local y demanda; muestra estado, ductilidad y holgura resistente. Si ese diseño no es válido, muestra el diagnóstico y no guarda la configuración. Ello no demuestra que todo el catálogo sea inviable: revisa el caso inicial antes de lanzar una campaña o genera la configuración omitiendo esa evaluación si tienes un motivo experimental para hacerlo.
4. Calcula los límites de masa del catálogo y fija la caja de HV para tu modelo. La caja de ductilidad por defecto es [1;2], configurable con `--mu-min` y `--mu-max`; no es un límite físico demostrado. Escógela antes de las réplicas definitivas, con una calibración separada, y comprueba que los valores evaluados no salgan de ella. No se recortan respuestas para forzarlas a [0;1].
5. Escribe `config/mi_portico_007_B50.json` y muestra los comandos exactos para ejecutarlo. Si el archivo ya existe, exige otro nombre para no reemplazarlo accidentalmente.

Para inspeccionar sin simular ni escribir configuración, añade `--check-only` y omite `--evaluate-seed`.

### Parámetros que puedes cambiar

| Parámetro | Efecto |
| --- | --- |
| `--e2k` | Modelo estructural de entrada. |
| `--name` | Nombre nuevo de configuración y resultados. |
| `--cs-x`, `--cs-y` | Demanda basal de referencia por eje. |
| `--drift-limit` | Límite de deriva entre pisos, aplicado en ambos ejes; por defecto 0,007. Para límites distintos, edita `story_drift_limit_x/y` en el JSON generado. |
| `--budget` | Consultas totales por método, incluidas las iniciales y las descartadas; por defecto 50. |
| `--n-initial` | Muestra inicial común; mínimo 10 y menor que el presupuesto. |
| `--num-seeds` | Entre 1 y 10 réplicas. |
| `--seed-base` | Entero para generar la lista reproducible. El mismo entero produce la misma lista; puedes usarla en varios modelos para mantener un esquema de réplicas común. |
| `--steps` | Incrementos nominales del pushover; por defecto 160, mínimo admitido por el preparador 40. |
| `--ductility-aggregation` | `mean` por defecto para configuraciones nuevas; `minimum` para estudiar la convención anterior. |
| `--capacity-idealization` | `bilinear_endpoint` por defecto; `elastoplastic` conserva la alternativa anterior. |
| `--ultimate-drop-ratio` | Fracción de Vmax que define el corte pospico; por defecto 0,85. |
| `--grouping section` | Todos los elementos con la misma sección variable original comparten decisión, incluso entre pisos. Es la opción predeterminada. |
| `--grouping story_section` | Una decisión por combinación de piso y sección original. |
| `--grouping frame` | Una decisión por elemento variable; aumenta mucho la dimensión del problema. |
| `--mu-min`, `--mu-max` | Límites de ductilidad de la caja de reporte común de HV. |

El presupuesto no puede superar el número de diseños distintos disponibles. Cambiar la cantidad de elementos del edificio no equivale a cambiar el número de variables: depende de la agrupación elegida. El preparador imprime ambas cantidades.

## 4. Ejecutar una semilla o toda la campaña

Una semilla, para revisar primero que todo funciona:

```powershell
python tests/run_first_trial.py --config config/mi_portico_007_B50.json
```

Las diez semillas con los tres métodos:

```powershell
python tests/run_multiseed_vm.py --config config/mi_portico_007_B50.json --num-seeds 10 --resume
```

Al terminar se imprime una tabla con **HV medio bajo referencia común**, dispersión descriptiva, tiempo medio y diferencias pareadas con victorias/empates/derrotas. No necesitas que una IA lea los archivos para saber qué método ganó. El agregado conserva además AUC, IGD+ empírico y los resultados individuales.

Puedes volver a ejecutar el mismo comando con `--resume`: comprueba las huellas y omite semillas completas compatibles. Recupera entre semillas; una semilla interrumpida se vuelve a ejecutar desde el inicio.

Si cambias modelo o parámetros, utiliza un nuevo `--name` al preparar o un nuevo `--output-tag` al ejecutar la campaña. Una reanudación con huella incompatible se rechaza. Conserva tus modelos, configuraciones y resultados: `data/results` está excluida de Git y necesita su propia copia de respaldo.

## 5. Leer los resultados

La campaña se guarda en:

```text
data/results/mi_portico_007_B50_multiseed/
    multiseed_aggregate.json
    seed_01_.../
        experiment_summary.json
        evaluations_log.csv
        capacity_curves.npz
        pareto_and_hv_comparison.png
        timing_and_surrogate_diagnostics.png
        RUN_COMPLETE.json
    seed_02_.../
    ...
```

Para comparar semillas, utiliza `global_common_reference_by_method` y `paired_differences_global_hv` del agregado. Los HV con normalización local de cada semilla quedan como diagnóstico. La DE impresa por el ejecutor es descriptiva con divisor n; los intervalos inferenciales requieren un análisis estadístico adicional.

Una mayor cifra de HV significa mejor cobertura bajo **esa misma referencia**. No compares directamente los HV de edificios diferentes o de límites de deriva diferentes como si representaran el mismo problema. Las gráficas individuales muestran los candidatos verificados, y los estados permiten distinguir resistencia insuficiente, límite local y fallos numéricos.

### Pre-evaluación modal opcional

Si necesitas peso, modos y coeficientes para definir la demanda:

```powershell
python tests/pre_evaluate.py --config config/mi_portico_007_B50.json
```

Esta herramienta obtiene información del modelo inicial con cargas unitarias. Su curva pushover usa el tope global de su propio flujo; **no aplica el límite local `story_drift_limit_x/y` de la campaña**. Para comprobar la ductilidad con tu configuración completa usa `--evaluate-seed` en el preparador. No confundas ambos reportes.

## 6. Cómo probar la hipótesis sobre coste

El tiempo instrumentado separa simulación de RF, optimización aproximada y geometría. Si el coste de simulación aumenta mientras la dimensión, el presupuesto y los hiperparámetros se mantienen aproximadamente iguales, el coste relativo del algoritmo puede disminuir:

```text
fracción de sobrecoste ≈ H / (B·C + H)
```

`H` es el coste de entrenar/buscar/seleccionar, `B` el número de consultas y `C` su coste medio. Al aumentar `C`, esa fracción baja si `H` permanece similar. Si también aumentan variables, muestras o generaciones, `H` puede crecer.

**Con el mismo B no se obtiene automáticamente una reducción del tiempo total:** los tres métodos siguen pagando sus consultas y el propuesto añade su algoritmo. Para comprobar ahorro temporal hay que comparar **tiempo para alcanzar un mismo HV**, o **HV alcanzado bajo el mismo tiempo total**, además de calidad bajo igual número de consultas. En edificios diferentes usa una referencia fija por problema y reporta efectos relativos por problema; no mezcles sus HV absolutos.

## Verificación del flujo

El preparador se comprobó contra los cuatro benchmarks rectangulares incluidos; se verificaron rechazo de unidades desconocidas, secciones no rectangulares y ausencia de grupos variables. La suite pasó 25 pruebas. Se probó además el flujo completo sobre el pórtico de 4×4 ejes y dos pisos: preparación, evaluación inicial X/Y y comparación corta de una semilla con B=11. Esa prueba técnica no constituye una nueva campaña científica.
