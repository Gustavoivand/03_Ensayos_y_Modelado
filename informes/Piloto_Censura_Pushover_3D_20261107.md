# Piloto de censura del pushover 3D en A–D

Se amplió el desplazamiento de techo de 6,5 % a 8,45 % de la altura. El primer horizonte dejó cinco diseños con caída del 15 % de resistencia en ambos ejes y el segundo dejó once. Quedaron 21 de 32 con censura en al menos un eje. Los cuatro pórticos mostraron la misma dificultad en la muestra.

| Pórtico | Caída en ambos ejes a 6,5 % | Caída en ambos ejes a 8,45 % | Censurados a 8,45 % |
|---|---:|---:|---:|
| A | 1/8 | 3/8 | 5/8 |
| B | 1/8 | 2/8 | 6/8 |
| C | 2/8 | 3/8 | 5/8 |
| D | 1/8 | 3/8 | 5/8 |
| **Total** | **5/32** | **11/32** | **21/32** |

Se tomaron, en orden, los primeros ocho vectores de secciones de la primera semilla de A (956222175). Los mismos índices se aplicaron a A–D, con las dimensiones que corresponde a cada catálogo. Es un piloto pareado de sensibilidad y sus frecuencias describen esos ocho diseños por pórtico.

El escenario extendido usa 208 pasos frente a los 160 originales, ambos con el mismo incremento nominal por altura. Se conservó el criterio de caída al 85 % del pico y la idealización bilineal. Se comparó contra el archivo original en A y contra un corte a 6,5 % de las curvas extendidas en B–D. El análisis definitivo reconstruye el corte por desplazamiento, porque los pasos de recuperación pueden añadir filas a los recorders. El campo auxiliar original_prefix de cada diagnóstico contiene las primeras 160 filas. El resumen definitivo usa el corte por desplazamiento. En los 16 ejes de A este corte reprodujo exactamente el estado de terminación, la ductilidad, el desplazamiento último y el pico de cortante del archivo original.

Los cruces detectados en el escenario extendido ocurrieron con derivas máximas de entrepiso de aproximadamente **6,0 % a 14,6 %**. Estos valores caracterizan la trayectoria numérica del modelo. Para interpretarlos como capacidad física hay que verificar que el modelo de los componentes represente la degradación a esas deformaciones. [Guía NIST para pórticos de concreto armado](https://nvlpubs.nist.gov/nistpubs/gcr/2017/NIST.GCR.17-917-46v3.pdf)

Se verificó la sensibilidad de los diseños 1 y 7 de cada pórtico con medio incremento y, por separado, con nueve puntos Lobatto frente a siete. Una comparación por eje pasa si conserva la terminación y si las diferencias relativas en ductilidad, desplazamiento último y pico de cortante son, cada una, como máximo 5 %. Se reestimó además la ductilidad truncando las curvas al primer cruce de una deriva de entrepiso de 3 %, como estado límite exploratorio. Ese corte cambia la definición de la respuesta y requiere justificación para el uso estructural.

| Criterio | Medio paso | Lobatto 7 a 9 | Diferencia máxima de ductilidad |
|---|---:|---:|---:|
| Caída del 15 % con tope extendido | 16/16 | 14/16 | 9,00 % |
| Corte exploratorio al 3 % de deriva de entrepiso | 16/16 | 16/16 | 1,84 % |

En el perfil extendido, los dos ejes fuera de tolerancia pertenecen al diseño 7 de A (X, 9,00 % en ductilidad) y B (Y, 6,97 %). Los dos conservaron el cruce de la caída. En los 21 diseños que siguieron censurados, la ductilidad media X/Y reportada al tope aumentó una mediana de 25,9 % al extenderlo. Por ello, aumentar el horizonte cambia la respuesta aun cuando el estado último sigue sin observarse.

En el corte exploratorio, los 32 diseños alcanzaron el estado de deriva en ambos ejes y produjeron una idealización válida. Cuatro simulaciones directas, una por pórtico, reprodujeron exactamente el corte por posproceso en sus ocho ejes. Las 52 simulaciones nuevas incluyen 32 extensiones, 16 refinamientos y cuatro verificaciones directas.

C fue el candidato más favorable del piloto si se conserva la caída de resistencia. Empató con A y D en cruces de ambos ejes al extender el horizonte y su muestra refinada pasó las comprobaciones. Las derivas máximas de entrepiso al cruce fueron 6,14–11,98 % en C y 6,03–14,56 % en D. La muestra incluye solo un diseño con caída en ambos ejes por pórtico entre los dos casos refinados, de modo que el empate de cruces y la diferencia de derivas son diagnósticos para escoger casos de verificación.

El siguiente contraste entre selectores debería fijar primero un estado límite común que tenga interpretación estructural. La deriva exploratoria mostró menor sensibilidad en el piloto. Su valor definitivo requiere justificación para estos modelos 3D. Una vez fijado, se debe entrenar y ejecutar de nuevo cada método con el mismo evaluador para estudiar cómo cambia la adquisición secuencial.

Los datos y curvas quedan en [orejon_censoring_pilot_20261107](../03_Ensayos_y_Modelado/data/results/orejon_censoring_pilot_20261107/). El manifiesto conserva los vectores, perfiles y huellas. Se reproducen desde la raíz de la etapa de ensayos con:

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -u -m tests.run_orejon_censoring_pilot --jobs 6
.\.venv\Scripts\python.exe -X utf8 -u -m tests.analyze_orejon_censoring_pilot --verify-drift
~~~
