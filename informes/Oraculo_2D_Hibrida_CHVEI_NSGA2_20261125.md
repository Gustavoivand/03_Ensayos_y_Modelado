# Banco 2D con oráculo: híbrida `anchor_CHVEI_f10` frente a CHVEI y NSGA-II

Fecha 2026-11-25. Confirmación fuera de la suite sintética (BNH/SRN) en un problema estructural con frente verdadero conocido.

## Decisiones previas

Las fijó el investigador antes de correr:
- Solo se usa el banco 2D.
- Se añade NSGA-II como competidor.
- Se propone un tope de evaluaciones.

El piso φ = 0,10 se adoptó como decisión de diseño a partir de la suite BNH/SRN y no se ajustó con estos datos. El protocolo, el tope y las métricas están escritos en `03_Ensayos_y_Modelado/config/planar_oracle_suite_20261125.json` desde antes de la ejecución.

## Banco y protocolo

- **Banco.** Cuatro pórticos planos A–D, de dos pisos, con 625 diseños cada uno: 4 genes (columna y viga por piso) con 5 secciones. El pushover con regularización por gradiente ya estaba calculado para todo el catálogo (`data/results/geometria_gradient_v2_run/oracle`). Las 2 500 respuestas son válidas, sin censura, así que no se necesita PoF. El frente verdadero tiene entre 29 y 32 puntos.
- **Selectores.** Solo reciben las respuestas que consultan. No se ejecutó ningún pushover nuevo.
- **Pares.** Son las mismas 30 semillas y los mismos 20 diseños iniciales por semilla que en la ablación 2D de 960 trayectorias. Hay 120 pares (pórtico, semilla).
- **Métodos:**
  - `random`: muestreo uniforme del catálogo.
  - `CHVEI`: Loka et al., con GP Matérn 5/2 sobre índices normalizados; maximiza sobre todo el catálogo no consultado.
  - `anchor_CHVEI_f10`: la ventana de `mix_C_anchor` sobre el frente de la media del GP, con piso de radio 0,10 del rango barato del frente; se elige el máximo de CHVEI dentro de la ventana.
  - `NSGA2`: NSGA-II directo; población de 20 formada por los diseños iniciales compartidos, 20 hijos por generación y la implementación propia (`src/optimization/nsga2.py`).
- **Tope de evaluaciones costosas:**
  - B = 50 para todos: 8 % del catálogo, igual que en la ablación previa.
  - NSGA-II se extiende hasta 125 = 2,5 × 50, la misma razón que Loka et al. conceden a NSGA-II (250 frente a 100).
  - Se reporta NSGA-II a 50 (mismo presupuesto) y a 125 (presupuesto generoso), y cuántas evaluaciones necesita para igualar a la propuesta.
- **Métrica principal.** Cobertura de la región de rodilla con ρ = 0,1: porcentaje de los puntos del frente verdadero a distancia ≤ ρ de la rodilla verdadera (misma regla de cuerda; objetivos normalizados por el frente) que fueron observados. En catálogo discreto, sin repeticiones, cobertura y puntos recuperados coinciden. La región contiene 4–5 puntos con ρ = 0,1 y 7–10 con ρ = 0,2.
- **Métricas secundarias:** ρ = 0,2; cobertura de HV del oráculo (misma definición que la ablación previa); puntos interiores del frente verdadero.
- **Verificación.** La cobertura de HV a 20 evaluaciones reproduce exactamente la de la campaña previa en las semillas comprobadas (80,31 % y 84,62 %). Pruebas: 16/16, incluidas las nuevas de `tests/test_planar_oracle_suite.py` (inicio compartido, sin repeticiones, elección dentro de la ventana).
- **Ejecución.** `tests/run_planar_oracle_suite.py`; resultados en `data/results/planar_oracle_suite_20261125/` (`summary.txt`, `summary.json`, `evolution.png` y la trayectoria completa por corrida). Son 480 trayectorias.

## Resultados (120 pares)

Medias en porcentaje; los puntos interiores, en número:

| Método | Rodilla ρ=0,1 | Rodilla ρ=0,2 | Cobertura HV | Interiores |
|---|---:|---:|---:|---:|
| random @50 | 10,4 | 8,7 | 87,65 | 2,6 |
| NSGA-II @50 | 10,1 | 10,2 | 85,88 | 3,0 |
| CHVEI @50 | 12,5 | 16,9 | **92,82** | 6,2 |
| **anchor_CHVEI_f10 @50** | **20,7** | **21,9** | 90,19 | 6,1 |
| NSGA-II @125 | 37,5 | 35,9 | 93,16 | 9,9 |

Diferencias pareadas `anchor_CHVEI_f10@50 − método`, con IC95 y G/E/P:

| Contraste | Rodilla ρ=0,1 | Rodilla ρ=0,2 | Cobertura HV | Interiores |
|---|---|---|---|---|
| vs CHVEI @50 | **+8,2 [+3,8; +12,7]** 45/59/16 | +5,0 [+1,7; +8,2] 50/47/23 | −2,6 [−3,2; −2,1] 26/0/94 | −0,1 [−0,5; +0,4] 48/19/53 |
| vs NSGA-II @50 | +10,6 [+6,2; +15,0] 46/59/15 | +11,7 [+8,4; +15,1] 66/37/17 | +4,3 [+3,6; +5,1] 104/0/16 | +3,1 [+2,6; +3,7] 99/9/12 |
| vs NSGA-II @125 | −16,8 [−22,3; −11,3] 16/33/71 | −14,0 [−18,2; −9,6] 22/14/84 | −3,0 [−3,7; −2,3] 26/0/94 | −3,7 [−4,4; −3,1] 11/12/97 |

Por pórtico, en la métrica principal frente a CHVEI:

| Pórtico | CHVEI | Híbrida | Diferencia [IC95] | Δ HV (pp) |
|---|---:|---:|---|---:|
| A | 5,0 | 17,5 | +12,5 [+5,8; +19,2] | −2,3 |
| B | 22,5 | 25,8 | +3,3 [−8,3; +13,4] | −1,8 |
| C | 13,3 | 26,0 | +12,7 [+4,7; +20,7] | −3,1 |
| D | 9,2 | 13,3 | +4,2 [−3,3; +13,3] | −3,3 |

**Cuánto necesita NSGA-II para igualar a la propuesta a B = 50.** Solo se cuentan los pares en que la propuesta mejoró sobre el diseño inicial, y se busca desde la evaluación 20:

| Métrica | Pares que NSGA-II iguala dentro de 125 evaluaciones | Mediana de evaluaciones |
|---|---|---:|
| Rodilla ρ=0,1 | 39 de 55 | 67 |
| Rodilla ρ=0,2 | 60 de 82 | 70,5 |
| Cobertura HV | 94 de 120 | 77,5 |
| Interiores | 106 de 117 | 75,5 |

Como referencia sin pareo calculado: con las mismas semillas e inicios, la ablación previa obtuvo una cobertura de HV de 89,32 % con `mix_A` (RF) y 87,71 % con `mix_C`.

## Interpretación

1. **Se confirma la hipótesis principal fijada antes de correr.** Con presupuesto igual, la híbrida cubre más la región de rodilla que CHVEI (+8,2 pp, IC positivo) y que NSGA-II (+10,6 pp), también con ρ = 0,2.
2. **El efecto absoluto es modesto y heterogéneo.**
   - La región tiene 4–5 puntos, así que la diferencia equivale a unos 0,4 puntos de rodilla adicionales por corrida en promedio.
   - La mitad de los pares empata.
   - La ventaja es clara en A y C; en B y D el intervalo incluye cero.
3. **El costo en HV es mayor que en la suite sintética.** Aquí son −2,6 pp frente a CHVEI, contra 0,05–0,2 pp en BNH/SRN. Con un frente de unos 30 puntos discretos, concentrar la búsqueda resta exploración del resto del frente. Aun así, la híbrida supera la cobertura de HV que obtuvieron las mezclas geométricas con RF en la ablación previa. Los puntos interiores recuperados son iguales a los de CHVEI.
4. **Frente a NSGA-II con el mismo presupuesto, la híbrida gana en todas las métricas.** NSGA-II necesita en mediana entre 67 y 78 evaluaciones (1,3–1,6 veces más) para igualarla, y en parte de los pares no lo logra dentro de 125. Con 2,5 veces el presupuesto, NSGA-II la supera en todo. En el 3D, cada pushover tarda una mediana de ~60 s; 20–30 evaluaciones adicionales equivalen a 20–30 minutos por corrida. Esa conversión debe hacerse explícita al discutir ahorro.
5. **Formulación defendible para la tesis.** El operador de región desplaza la adquisición hacia la zona de compromiso con un costo de cobertura global medible, y la ventaja depende del pórtico. No es una mejora uniforme sobre CHVEI.

## Limitaciones

- La rodilla verdadera usa la misma regla de cuerda que guía a los selectores.
- La región es pequeña (4–5 puntos), así que la métrica es discreta y produce muchos empates.
- Problema de baja dimensión (4 variables) y sin censura; el 3D introduce censura y 14 variables.
- φ = 0,10 se eligió en BNH/SRN; este banco lo confirma, pero no prueba que sea óptimo para él.
