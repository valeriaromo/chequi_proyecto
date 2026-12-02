    ######  #     #   #######   ######   #     #   #######      #######   #######   ######   #     #   #######   ######  #######  #######
    #       #     #   #         #    #   #     #      #         #     #   #     #   #    #   #     #   #         #          #     #     #
    #       #######   ###       #    #   #     #      #         #######   #####     #    #   #######   ###       #          #     #     #    
    #       #     #   #         #   ##   #     #      #         #         #   #     #    #      #      #         #          #     #     #   
    ######  #     #   #######   ######   #######   #######      #         #    #    ######      #      ######    ######     #     #######  
                                      # 
                                      
# ChequiProyecto

Pronóstico de lluvia y temperatura mínima a un día para los 11 municipios de Aguascalientes, con un panel web que muestra el pronóstico, verifica si el de ayer acertó y señala qué tan confiable es el pronóstico de lluvia en cada municipio.

## Contenido

1. [Resumen del piloto](#resumen-del-piloto)
2. [Fuentes de datos](#fuentes-de-datos)
3. [Ingesta y configuración](#ingesta-y-configuración)
4. [Limpieza y tabla maestra](#limpieza-y-tabla-maestra)
5. [Conflicto de OpenAQ y MAIAC](#conflicto-de-openaq-y-maiac)
6. [Decisiones antes del modelo](#decisiones-antes-del-modelo)
7. [Reglas de entrenamiento](#reglas-de-entrenamiento)
8. [Resultados](#resultados)
9. [Monitoreo de resultados (Fase 3)](#monitoreo-de-resultados-fase-3)
10. [La aplicación](#la-aplicación)
11. [Ejecución](#ejecución)
12. [Licencias y atribución](#licencias-y-atribución)

---

## Resumen del piloto

El piloto defendible son dos pronósticos a h=1 (un día), a escala municipal:

- **Probabilidad de lluvia** (≥ 1 mm): BSS = 0.24, AUC = 0.85.
- **Temperatura mínima (`T2M_MIN`)**, modelo global: skill = 0.19 frente al mejor baseline suavizado.

Quedan fuera `T2M_MAX`, los horizontes de 3 y 7 días y el monto de lluvia, porque no superan a la climatología (ver [Resultados](#resultados)).

---

## Fuentes de datos

| Fuente | Contenido | Credenciales |
|---|---|---|
| NASA POWER | T2M, T2M_MAX, T2M_MIN, RH2M, WS2M, PS, radiación, precipitación (~50 km) | No |
| CHIRPS v2.0 | Precipitación diaria (~5 km) | No |
| MAIAC (AOD 0.55 µm) | Profundidad óptica de aerosoles | `GEE_PROJECT` (Google Earth Engine) |
| INEGI | Geometría, población, elevación, ríos | `INEGI_TOKEN` (opcional) |
| CENAPRED | Ciclones históricos | No |
| OpenAQ v3 | PM2.5 (solo capital; **excluido del master**) | `OPENAQ_API_KEY` |

---

## Ingesta y configuración

### Scripts de ingesta

| Script | Contenido |
|---|---|
| `inegi.py` | Geometría + población + elevación + ríos |
| `chirps.py` | Precipitación, zonal sobre polígono |
| `nasa_power.py` | Meteorología, centroide real |
| `openaq.py` | PM2.5, point-in-polygon, solo Aguascalientes |
| `maiac_aod.py` | AOD 1 km, zonal sobre polígono, 11 municipios |
| `cenapred.py` | Ciclones, estática |

Para la ingesta se necesita obtener la clave API de OpenAQ y el id del proyecto de Google Earth Engine.

Cada script sigue produciendo un parquet en `data/processed/` con:

- `date` (o nada si es estática),
- `municipio` (nombre exacto igual a las llaves de `MUNICIPIOS_AGS`),
- `source`, `year`,
- sus columnas de valor propias.

`municipio` sigue siendo el campo de join universal entre fuentes.

### Configuración (`config/settings.py`)

Constantes:

- `BBOX_AGS`.
- `MUNICIPIOS_AGS` con centroides fijos.
- `INEGI_MUNICIPIOS_AGS` con claves AGEM.
- Rangos de fechas `FECHA_INICIO` / `FECHA_FIN` para la ingesta diaria y `FECHA_INICIO_MASTER` / `FECHA_FIN_MASTER` para la tabla final.
- Rutas `RAW`, `PROCESSED` y `MASTER_DIR`.

---

## Limpieza y tabla maestra

### Limpieza (`clean.py`)

Lee cada parquet de `data/processed/` y escribe una versión validada en `data/master/`, sin modificar el origen. El problema de datos incompletos de OpenAQ se resuelve con la arquitectura que usa MAIAC AOD.

Cada fuente tiene su limpiador, registrado en `FUENTES_DINAMICAS` (llave `date`+`municipio`) o `FUENTES_ESTATICAS` (llave `municipio`). Todos aplican los mismos pasos:

1. Normalizar el nombre del municipio contra el catálogo `MUNICIPIOS_AGS` (llave universal de join).
2. Convertir sentinelas a NaN y eliminar duplicados (XGBoost maneja NaN de forma nativa).
3. MAIAC valida `aod_055_count`, `aod_055_mean` y `aod_qa_best_pct`, marca celdas con menos de 10 px y conserva `qc_aod_imputed` como indicador de calidad.

Si cualquier fuente falla, el pipeline se detiene con error para que no se construya un master incompleto.

### Tabla maestra (`build_master_table.py`)

Construye un grid canónico municipio por día (11 × 2,404 = 26,444 filas) y hace left join de las fuentes dinámicas por `date`+`municipio`, con `validate="many_to_one"` para detectar duplicados. La ausencia de cualquier fuente es un error.

De las estáticas solo se conservan elevación, distancia al río y centroide; población, viviendas, área y ciclones quedan en `dim_municipios.parquet`, porque:

- con 11 municipios cada estática funciona como un identificador,
- los conteos históricos de ciclones incluyen años posteriores a cada fila.

Las features derivadas usan solo información hasta el día *t*:

- lags de 1, 2, 3 y 7 días,
- medias móviles de 7 y 30 días,
- lluvia acumulada de 3 a 90 días,
- días sin lluvia,
- rango térmico,
- déficit de presión de vapor,
- AOD móvil de 7 días,
- estacionalidad cíclica.

Los targets no se crean aquí porque dependen del horizonte, y `year` se conserva únicamente para el walk-forward.

---

## Conflicto de OpenAQ y MAIAC

Para evaluar las dos fuentes, `clean.py` les aplicó controles de nombres de municipio normalizados contra el catálogo, sentinelas y valores fuera de rango convertidos a NaN, y duplicados eliminados. En MAIAC se verificó la coherencia entre `aod_055_count`, `aod_055_mean` y `aod_qa_best_pct`, y se marcaron las celdas con menos de 10 píxeles.

En `build_master_table.py`, OpenAQ quedó fuera del master porque cubre el 3.4 % de las celdas, todas de la capital.

Para medir la utilidad de MAIAC se calculó la correlación de Spearman entre `aod_055_mean` y `pm25_mean` en la capital, solo con días de AOD observado (n = 896): **ρ = −0.12**, es decir, casi sin señal. Con eso:

- se descartó calibrar AOD a PM2.5;
- como la proporción imputada fue 0 %, se confirmó que no hay fuga por gap filling (`qc_aod_imputed` es constante y no debe entrar a X);
- el AOD se mantiene en el master (79.4 % de cobertura), pero sus columnas no se usan como features del modelo evaluado.

La evaluación walk-forward descrita abajo ya se usó para decidir qué modelos tienen habilidad y cuáles conviene congelar; no se plantea como una invitación a seguir entrenando hasta encontrar una mejora.

---

## Decisiones antes del modelo

### Auditoría temporal y resultados de `rain_leakage.py`

`rain_leakage.py` reúne tres evaluaciones reproducibles:

- **`leakage`**: se reconstruyen las features con `build_master_table.add_features` y se comparan con las almacenadas en el master. Además, se alteran los valores de las fuentes en fechas posteriores a 12 cortes aleatorios y se comprueba que las features de fechas anteriores no cambien. Las 53 features evaluadas reproducen las del master y pasan esta prueba de no uso de información futura.
- **`rain`**: la única habilidad útil es la probabilidad de ocurrencia a un día: BSS = 0.24 y AUC = 0.85. La predicción del monto de lluvia, tanto en el modelo de dos etapas como con Tweedie, no supera la climatología. Por tanto, estos resultados respaldan congelar el clasificador de ocurrencia a h=1, no seguir ajustando un modelo de monto.
- **`scope`**: para `T2M_MIN`, el modelo global iguala o supera al ajuste independiente por municipio; a h=1 obtiene skill = 0.19 frente al mejor baseline evaluado. `T2M_MAX` no muestra habilidad en ninguno de los horizontes. A h=3 y h=7, ningún modelo supera el baseline suavizado.

Los CSV de estas corridas se escriben en `outputs_fase2/` (`rain_eval.csv` y `scope_<variable>.csv`).

### Alcance operacional

Los resultados acotan el uso operacional: **temperatura mínima global y ocurrencia de lluvia, ambos a un día**. No respaldan poner en producción `T2M_MAX`, horizontes de 3 o 7 días ni una predicción del monto de lluvia.

---

## Reglas de entrenamiento

- Targets con `groupby("municipio")[var].shift(-h)`, h ≥ 1, fuera del master.
- X excluye `date`, `municipio`, `year`, los targets y `qc_aod_imputed`.
- Walk-forward por año con ventana expansiva (folds 2023–2026; 2026 es año parcial).
- Baselines: persistencia y climatología por municipio y día del año.
- Corrida A (sin AOD) y corrida B (con AOD).

---

## Resultados

- **Primer test de XGBoost:** AOD no aporta de forma consistente y queda fuera (`usar_aod=False`). Los skills iniciales, medidos contra una climatología sin suavizar, estaban inflados.
- **Fase 2, leakage:** 12 cortes aleatorios; las 53 features no usan información futura y reproducen el master.
- **Fase 2, lluvia (≥ 1 mm):** solo hay habilidad en probabilidad de ocurrencia a h=1 (BSS 0.24, AUC 0.85, positivo en los 4 años). A h=3 y h=7 el BSS es negativo. Tweedie es peor que la climatología. El modelo de dos etapas gana en deviance solo en 2 de 4 años a h=1, por lo que el monto de lluvia no es confiable.
- **Fase 2, `T2M_MIN`:** skill global contra el mejor baseline suavizado de 0.19 a h=1 (positivo en los 4 años), 0.03 a h=3 y −0.03 a h=7. El modelo global supera al de por municipio en 9 de 12 combinaciones, así que se elige el global.
- **Fase 2, `T2M_MAX`:** skill de 0.003, −0.04 y −0.045 a h=1, 3 y 7, con un patrón que cambia de signo entre años (pierde en 2023-24, gana en 2025-26). Se excluye del piloto.

**Conclusión:** el piloto defendible es `T2M_MIN` global a h=1 y probabilidad de lluvia a h=1, a escala municipal, no vecinal.

---

## Monitoreo de resultados (Fase 3)

La Fase 3, en `fase3_produccion.py` (requiere `rain_leakage.py` en la misma carpeta), congela esos dos modelos y los monitorea:

```bash
python fase3_produccion.py train [FECHA_CORTE]   # ej. 2025-06-30 (ensayo)
python fase3_produccion.py monitor [VENTANA]     # default: 90 días
```

### `train`: congelar los modelos

Entrena con los datos hasta la fecha de corte (o con todos, si no se indica) y guarda en `models/modelo_v1.joblib`:

- un `XGBRegressor` para `T2M_MIN` a h=1 y un `XGBClassifier` para P(lluvia ≥ `WET_MM`) a h=1, con las mismas features;
- los perfiles climatológicos suavizados por municipio y día del año;
- la fecha hasta la que se entrenó (`trained_through`), el número de filas y la versión.

### `monitor`: skill móvil contra el baseline congelado

El monitoreo calcula el skill móvil de 90 días contra el baseline congelado, solo con fechas posteriores a `trained_through`. Con menos días que la ventana devuelve `SIN_DATOS_SUFICIENTES`.

| Producto | Métrica | Baseline |
|---|---|---|
| `T2M_MIN` | Skill = 1 − MAE del modelo / MAE del baseline, en media móvil | El menor error entre climatología suavizada y persistencia |
| Probabilidad de lluvia | Brier skill score (BSS) en media móvil | Frecuencia climatológica de lluvia suavizada |

Regla de estado (se aplica por separado a cada producto):

| Estado | Condición |
|---|---|
| `OK` | El skill de la ventana actual es ≥ 0. |
| `ALERTA` | El skill es negativo hoy, pero no lo era una ventana antes. |
| `RETIRAR` | El skill es negativo hoy y también una ventana antes. |
| `SIN_DATOS` | No hay skill calculable en el periodo. |

También vigila el porcentaje de NaN en las columnas base: si el máximo de los últimos 30 días supera 5 %, el estado de datos es `ALERTA`.

El resultado se imprime y se guarda en `status.json`. Para ensayar la regla hace falta un corte anterior a mediados de 2025 y al menos 180 días posteriores.

---

## La aplicación

La app es un panel web en español con dos pantallas. Ambas permiten simular "hoy" con un selector de fecha, porque trabajan sobre el histórico del master y no sobre datos en vivo.

### Cómo se generan las predicciones (`predictor.py`)

`predictor.py` es el punto donde la app usa los modelos. Su flujo es:

1. **Carga una sola vez** (con caché) los modelos `rain_occ.joblib` y `t2m_min.joblib` (en `src/pipeline/exp_ai/outputs/models/`) y la tabla `master_table.parquet`.
2. **Recalcula las features derivadas** con `_engineered`, una copia de `exp_ai/data.py::_engineered`. Si se modifica una, hay que modificar la otra.
3. **Valida las features:** `_X` toma exactamente las columnas que espera cada modelo y falla con un error explícito si el master no las tiene.
4. **Predice para el día siguiente:** dada una fecha base ("hoy"), toma las filas de ese día para los 11 municipios y calcula, con datos hasta esa fecha:
   - `p_rain`: probabilidad de ≥ 1 mm de lluvia al día siguiente;
   - `t2m_min_pred`: temperatura mínima esperada.
5. **Compara con lo normal:** `t2m_min_baseline` es la climatología de `T2M_MIN` en una ventana de ±7 días del día del año, con datos hasta la fecha base. La tarjeta muestra la diferencia ("más cálida/fría de lo normal", o "similar" si es menor a 0.5 °C).
6. **Limita el rango de fechas:** se puede simular desde 90 días después del primer dato (la ventana `rain_90d` debe estar completa) hasta un día antes del último dato (debe existir el día siguiente). Fuera de ese rango se lanza un error.
7. **Avisa si la fecha está en el periodo de entrenamiento:** si la fecha base es anterior a `TEST_START`, la app muestra una advertencia porque los resultados se verán mejor de lo real.

Constantes definidas en `predictor.py`:

| Constante | Valor | Uso |
|---|---|---|
| `RAIN_MM` | 1.0 | Umbral de día lluvioso (mm). Debe coincidir con `exp_ai/cfg.py`. |
| `TEST_START` | `2026-01-01` | Inicio del periodo fuera de muestra. |
| `SKILL_T2M_MIN` | 0.19 | Skill mostrado en la app, tomado de la evaluación walk-forward. |
| `SKILL_RAIN` | 0.24 | BSS mostrado en la app, tomado de la evaluación walk-forward. |
| `VENTANA_MIN_DIAS` | 90 | Días mínimos de historia para simular una fecha. |
| `UMBRAL_LLUVIA` | 0.5 | Probabilidad desde la cual se considera que se esperaba lluvia (solo para verificar el pronóstico de ayer). |
| `TOL_TEMP` | 1.5 °C | Diferencia máxima para considerar acertada la mínima. |

Los skills mostrados no cambian con la fecha seleccionada. `UMBRAL_LLUVIA` y `TOL_TEMP` se definen en `predictor.py`, no vienen del pipeline.

### Verificación del pronóstico de ayer

Para cada municipio, el predictor repite la predicción hecha el día anterior (con datos hasta `fecha base − 1`) y la compara con lo observado en la fecha base:

- **Lluvia:** se esperaba lluvia si `p_rain ≥ 0.5`, y llovió si `precipitation_mm ≥ 1`. Acierta si ambas coinciden.
- **Temperatura mínima:** acierta si la diferencia absoluta entre lo pronosticado y lo observado es ≤ 1.5 °C.
- **Veredicto:** *acertó* si aciertan todas las mediciones disponibles, *no acertó* si no acierta ninguna y *acertó en parte* en otro caso. Si falta algún dato observado, se evalúa solo con lo disponible; sin datos no hay veredicto.

### Pantalla 1: Pronóstico para mañana

- **Selector de fecha** con botones de día anterior y siguiente, y un texto que aclara qué día se simula y para qué día es el pronóstico.
- **Resumen superior:** número de municipios con probabilidad ≥ 30 % ("Posible lluvia en N de 11 municipios", o "Lluvia poco probable en todo el estado" si ninguno llega a 30 %), la probabilidad máxima y el rango de temperaturas mínimas esperadas.
- **Tarjetas por municipio**, ordenadas de mayor a menor probabilidad de lluvia, con:
  - probabilidad de lluvia y etiqueta: Muy baja (< 10 %), Baja (< 30 %), Moderada (< 60 %) o Alta;
  - temperatura mínima esperada, comparación con lo normal y la etiqueta "Posible helada" si es ≤ 0 °C;
  - un botón de información que despliega el pronóstico de ayer para hoy, con un punto de color (verde: acertó; ámbar: acertó en parte; rojo: no acertó), el detalle de lluvia y temperatura y los criterios usados.
- **Bloque de confianza:** muestra la mejora del modelo frente al historial (lluvia y temperatura mínima), aclara que no garantiza un día en particular y enlaza a la pantalla de confiabilidad.
- **Aclaración de resolución:** los datos satelitales tienen resolución de decenas de kilómetros, por eso municipios cercanos tienen valores muy parecidos.

### Pantalla 2: Confiabilidad del pronóstico de lluvia

Muestra, para la fecha elegida, el estado de cada municipio revisando los 90 días anteriores:

- **Resumen:** "N de 11 municipios con pronóstico confiable" y cuántos requieren revisión.
- **Grupos por estado**, en este orden: No usar (`RETIRAR`), Revisar (`ALERTA`), Sin datos suficientes (`SIN_DATOS`) y Confiable (`OK`). Cada municipio aparece con su estado, una explicación en lenguaje sencillo y dos barras: skill de los últimos 90 días y skill de los 90 días anteriores.
- **Cómo leer las barras:** el centro es la referencia (la frecuencia histórica de lluvia en esas fechas). A la derecha el modelo aporta; a la izquierda es peor que mirar el historial. La barra se satura en ±0.40.
- **Estados:** *Revisar* si el modelo dejó de superar al historial en los últimos 90 días; *No usar* si además no lo superaba 90 días antes; *Sin datos suficientes* si llovió muy pocos días en el periodo.
- Incluye la misma advertencia de fechas dentro del periodo de entrenamiento.

### Cómo funciona el piloto en la práctica

1. El usuario elige una fecha ("hoy" simulado) en cualquiera de las dos pantallas.
2. `predictor.py` genera el pronóstico a un día para los 11 municipios.
3. El panel presenta la probabilidad de lluvia y la temperatura mínima, y permite revisar si el pronóstico de ayer acertó.
4. La pantalla de confiabilidad indica, con base en el skill móvil de 90 días, en qué municipios se puede confiar en el pronóstico de lluvia y en cuáles no.
5. Solo se pronostican lluvia y temperatura mínima a un día; nada más está respaldado por la evaluación.

---

## Ejecución

### Pipeline de datos

Instalar dependencias (`requirements.txt`):

- Windows: `install.bat`
- Linux/macOS: `bash install.sh`

Activar el entorno:

```bash
source .venv/bin/activate
```

### Aplicación (Docker)

Construir la imagen y levantar el servicio:

```bash
docker compose up --build -d
```

Ver los logs de la app:

```bash
docker compose logs -f app
```

La aplicación corre en el puerto 5000: <http://localhost:5000>.

---

## Licencias y atribución

Este proyecto usa datos ambientales, meteorológicos, geoespaciales y de calidad del aire de acceso público para desarrollar un pipeline reproducible de análisis de riesgo ambiental para los 11 municipios de Aguascalientes, México.

### Fuentes y documentación oficial

| Fuente | Datos usados | Documentación |
|---|---|---|
| NASA POWER | Temperatura cercana a superficie, humedad relativa, viento, presión, radiación solar y precipitación | https://power.larc.nasa.gov/docs/ |
| CHIRPS v2.0 | Estimaciones de precipitación diaria | https://www.chc.ucsb.edu/data/chirps |
| NASA MAIAC / MODIS | Profundidad óptica de aerosoles (AOD), ~0.55 µm | https://developers.google.com/earth-engine/datasets |
| INEGI | Límites municipales, población, elevación e información de ríos | https://www.inegi.org.mx/ |
| CENAPRED | Información histórica de ciclones, sujeta a los términos del conjunto de datos de origen | https://www.gob.mx/cenapred |
| OpenAQ API v3 | PM2.5 del municipio de Aguascalientes; excluido del master en el pipeline actual | https://docs.openaq.org/ |

### Política de atribución

El proyecto distingue entre el software desarrollado en este repositorio y los conjuntos de datos de terceros que sus scripts consultan o procesan.

- **NASA POWER:** se reconoce con la referencia y la guía de cita recomendadas por el proveedor. Se debe registrar la versión y la fecha de acceso de cada conjunto usado.
- **CHIRPS:** los datos están disponibles públicamente para uso y redistribución según los términos del producto. Se deben conservar la atribución y las referencias científicas.
- **MAIAC / MODIS:** las condiciones de licencia y redistribución del producto satelital exacto deben revisarse de forma independiente a los términos de Google Earth Engine. Este repositorio no reclama la propiedad de los datos satelitales originales.
- **INEGI:** la información se atribuye a INEGI conforme a sus términos de libre uso. Se conservan los metadatos de origen cuando aplica y las modificaciones y análisis derivados se identifican como trabajo de este proyecto.
- **CENAPRED:** los términos del conjunto de datos específico se revisan antes de redistribuir archivos fuente. Que un dato sea públicamente accesible no se toma como prueba de derechos de redistribución irrestrictos.
- **OpenAQ:** se revisan la licencia y los requisitos de atribución de OpenAQ y del proveedor original antes de redistribuir mediciones o datos derivados.

### Redistribución de datos

Este repositorio prioriza la reproducibilidad mediante scripts documentados de extracción y procesamiento, no la redistribución irrestricta de datos de terceros.

Mientras no se verifiquen los términos aplicables a un conjunto de datos, los archivos fuente descargados y los archivos derivados no se incluyen en el repositorio público. Los usuarios deben obtener los datos de los proveedores oficiales y cumplir sus términos de uso.

Los conjuntos procesados, incluida la tabla maestra, pueden contener información de varios proveedores. Su redistribución debe evaluarse según las condiciones de las fuentes subyacentes.

### Credenciales de API

Las credenciales solo se usan para acceder a los servicios correspondientes y no deben subirse al control de versiones. Variables de entorno que pueden requerirse:

- `GEE_PROJECT`
- `INEGI_TOKEN` (opcional, según el método de acceso)
- `OPENAQ_API_KEY`

Cada usuario debe configurar sus propias credenciales de forma local, siguiendo las instrucciones de configuración del proyecto. Los valores secretos, tokens personales y archivos de credenciales deben permanecer fuera del repositorio público.

### Aviso legal

Este proyecto es una iniciativa independiente de investigación y educación. No está afiliado, respaldado ni apoyado oficialmente por NASA, Google, el Climate Hazards Center, INEGI, CENAPRED u OpenAQ.

Los conjuntos de datos ambientales pueden contener incertidumbres de medición, errores de estimación, observaciones faltantes y cambios de metodología o disponibilidad. Los resultados de este proyecto son análisis independientes y no deben interpretarse como evaluaciones ni alertas oficiales de los proveedores de datos.

Los usuarios son responsables de verificar las licencias y términos aplicables antes de redistribuir datos, publicar productos derivados o usar los resultados con fines operativos o comerciales.