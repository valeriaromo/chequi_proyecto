    ######  #     #   #######   ######   #     #   #######      #######   #######   ######   #     #   #######   ######  #######  #######
    #       #     #   #         #    #   #     #      #         #     #   #     #   #    #   #     #   #         #          #     #     #
    #       #######   ###       #    #   #     #      #         #######   #####     #    #   #######   ###       #          #     #     #    
    #       #     #   #         #   ##   #     #      #         #         #   #     #    #      #      #         #          #     #     #   
    ######  #     #   #######   ######   #######   #######      #         #    #    ######      #      ######    ######     #     #######  
                                      # 
                                      
# Pipeline de riesgo ambiental para los 11 municipios de Aguascalientes

Pipeline reproducible que ingiere datos ambientales públicos, construye una tabla maestra diaria por municipio, audita fugas temporales, evalúa modelos con walk-forward y monitorea los modelos congelados. Alcance piloto: municipal, diario, horizonte `h=1`, con dos objetivos: probabilidad de lluvia (`≥ 1 mm`) y temperatura mínima (`T2M_MIN`).

---

## Contenido

1. [Estructura del repositorio](##estructura-del-repositorio)
2. [Ejecución e instalación](##ejecución-e-instalación)
3. [Bases de datos e ingesta](##bases-de-datos-e-ingesta)
4. [Limpieza y tabla maestra](##limpieza-y-tabla-maestra)
5. [Tabla con PCA](##tabla-con-pca)
6. [Conflicto de OpenAQ y MAIAC](##conflicto-de-openaq-y-maiac)
7. [Decisiones antes del modelo](##decisiones-antes-del-modelo)
8. [Reglas de entrenamiento](##reglas-de-entrenamiento)
9. [Resultados de la línea XGBoost](##resultados-de-la-línea-xgboost)
10. [Comparación de modelos (`src/pipeline/models`)](##comparación-de-modelos-srcpipelinemodels)
11. [Cómo analizar los resultados](##cómo-analizar-los-resultados)
12. [Monitoreo](##monitoreo)
13. [Pendientes y límites conocidos](##pendientes-y-límites-conocidos)
14. [Datos, licencias y atribución](##datos-licencias-y-atribución)

---

## Estructura del repositorio

config/                      settings.py: constantes (BBOX_AGS, MUNICIPIOS_AGS, fechas, rutas)
src/
├── ingestion/               un script por fuente (inegi, chirps, nasa_power, openaq, maiac_aod, cenapred)
├── pipeline/
│   ├── clean.py             validación por fuente: data/processed -> data/master
│   ├── build_master_table.py  grid municipio x día + features derivadas
│   ├── build_master_pca.py  tabla maestra + componentes principales por bloque
│   ├── rain_leakage.py      auditoría temporal, lluvia y alcance (Fase 2)
│   ├── monitor_rain.py      monitoreo de modelos congelados (Fase 3)
│   ├── outputs_fase2/       CSV de la Fase 2 (rain_eval.csv, scope_<variable>.csv)
│   └── models/              comparación de 6 modelos sklearn (ver sección propia)
│       └── outputs/         resultados por tabla y feature set
├── data_analysis/           análisis exploratorio y PCA (pca_walkforward, pca_variantes, pca_bloques,
│                            ref_produccion, regularizado, base8, sin_aod, variable_analysis)
├── utils/                   utilidades compartidas (p. ej. io_utils)
app/                         aplicación web (routes, services, templates, static, data/mock)


Las carpetas `app/` y `src/data_analysis/` solo se describen por su nombre; documenta aquí su propósito y cómo se ejecutan.

---

## Ejecución e instalación

1. Instalar dependencias: Windows `install.bat`; Linux/macOS `bash install.sh`.
2. Activar el entorno: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).
3. Credenciales (variables de entorno, nunca en git): `GEE_PROJECT`, `OPENAQ_API_KEY`, `INEGI_TOKEN` (opcional).

### `src/data_analysis/`

Contiene la suite analítica exploratoria y experimental previa al pipeline de producción:

- `variable_analysis.py`: Genera mapas de calor de correlación (Spearman/Pearson) y la matriz de hipótesis.
- `pca_bloques.py` & `pca_walkforward.py`: Experimentos de reducción dimensional por bloques y validación de la estabilidad de los eigenvectors en ventanas *walk-forward* (sin usar datos del futuro).
- `output/`: Almacena los reportes tabulares (`analysis_report.md`), visualizaciones de distribuciones y resúmenes por fold.

### `app/`

Consola de visualización Web construida en **Flask** para auditoría e interpretabilidad operacional del modelo:

- `/dashboard`: Gráficos interactivos (`charts.js`) con indicadores de riesgo pluviométrico y térmico por municipio.
- `/alerts`: Matriz y semaforización de alertas meteorológicas (`alert.js`).
- `/model/shap` y `/model/walk_forward`: Vistas técnicas de diagnóstico de *SHAP values* (`shap.js`) y descomposición del rendimiento por fold de entrenamiento.
- `data/mock/`: Archivos JSON de prueba que permiten testear la interfaz sin procesar datasets pesados.

### Orden del pipeline

```bash
python -m src.ingestion.<fuente>              # una por fuente
python -m src.pipeline.clean
python -m src.pipeline.build_master_table
python -m src.pipeline.build_master_pca       # opcional, ver "Tabla con PCA"
python -m src.pipeline.rain_leakage
cd src/pipeline/models && python run_all.py --features base

```

## Ejecución con Docker

Se utiliza **Docker y Docker Compose** para encapsular su entorno de ejecución, gestionar dependencias y garantizar la reproducibilidad de sus procesos. Mediante una imagen construida a partir del `Dockerfile`, se integran Python, las bibliotecas necesarias y el código fuente del proyecto, evitando depender directamente de la configuración del entorno local. Docker Compose administra el servicio principal `app`, encargado de ejecutar la aplicación web desarrollada con Flask, mientras que los diferentes procesos de ingesta, limpieza, construcción de datos maestros, modelado y validación se ejecutan en contenedores independientes bajo demanda.

La persistencia de información se gestiona mediante volúmenes que conectan directorios locales con el entorno del contenedor. El directorio `data` almacena los datos de entrada, procesamiento y tablas maestras, mientras que `outputs_fase2` conserva los resultados correspondientes a esa fase. Asimismo, las credenciales de Google Earth Engine se montan en modo de solo lectura para permitir el acceso a los servicios geoespaciales. Los resultados generados en otras carpetas, como los correspondientes a XGBoost, SHAP, LIME, segmentación y Deep Learning, se copian al entorno local una vez finalizada la ejecución cuando no están configurados como volúmenes persistentes.

Los pipelines se ejecutan individualmente mediante `docker compose run --rm`, lo que permite utilizar el mismo entorno de ejecución para cada etapa sin mantener contenedores innecesarios. Este mecanismo se utiliza para realizar la ingesta de fuentes externas, la limpieza y transformación de datos, la construcción de `master_table.parquet`, el entrenamiento de modelos, la segmentación territorial y la validación de resultados. Por otro lado, la aplicación web se inicia mediante `docker compose up --build -d`, utilizando el archivo `run.py` como punto de entrada de Flask. El servicio escucha en el puerto 5000 y permite consultar los resultados desde el navegador a través de `http://localhost:5000`.

De esta manera, Docker permite separar los procesos de adquisición y procesamiento de datos, experimentación con modelos de aprendizaje automático y visualización web, manteniendo un entorno consistente para su ejecución. Esta arquitectura facilita la reproducibilidad de los experimentos, la administración de dependencias y el despliegue de ChequiProyecto sin necesidad de configurar manualmente cada componente en el sistema anfitrión.

## Bases de datos e ingesta

`inegi.py` (geometría + población + elevación + ríos), chirps.py (precipitación, zonal sobre polígono), nasa_power.py (meteorología, centroide real), openaq.py (PM2.5, point-in-polygon, solo Aguascalientes), maiac_aod.py (AOD 1 km, zonal sobre polígono, 11 municipios), cenapred.py (ciclones, estática).

Cada script produce un parquet en data/processed/ con: date (o nada si es estática), municipio (nombre exacto igual a las llaves de MUNICIPIOS_AGS), source, year y sus columnas de valor. municipio es el campo de join universal entre fuentes.

`config/settings.py` define: BBOX_AGS, MUNICIPIOS_AGS (centroides fijos), INEGI_MUNICIPIOS_AGS (claves AGEM), FECHA_INICIO/FECHA_FIN (ingesta diaria), FECHA_INICIO_MASTER/FECHA_FIN_MASTER (tabla final) y rutas RAW/PROCESSED/MASTER_DIR.

Fuente	Contenido	Credenciales
NASA POWER	T2M, T2M_MAX, T2M_MIN, RH2M, WS2M, PS, radiación, precipitación (~50 km)	No
CHIRPS v2.0	Precipitación diaria (~5 km)	No
MAIAC (AOD 0.55 µm)	Profundidad óptica de aerosoles	GEE_PROJECT (Google Earth Engine)
INEGI	Geometría, población, elevación, ríos	INEGI_TOKEN (opcional)
CENAPRED	Ciclones históricos	No
OpenAQ v3	PM2.5 (solo capital; excluido del master)	OPENAQ_API_KEY

# Limpieza y tabla maestra

`clean.py` lee cada parquet de data/processed/ y escribe una versión validada en data/master/, sin modificar el origen. Cada fuente tiene su limpiador, registrado en FUENTES_DINAMICAS (llave date+municipio) o FUENTES_ESTATICAS (llave municipio). Todos aplican los mismos pasos:

Normalizar el nombre del municipio contra el catálogo MUNICIPIOS_AGS.
Convertir sentinelas a NaN y eliminar duplicados (XGBoost maneja NaN de forma nativa).
MAIAC valida aod_055_count, aod_055_mean y aod_qa_best_pct, marca celdas < 10 px y conserva qc_aod_imputed como indicador de calidad.
Si cualquier fuente falla, el pipeline se detiene con error para no construir un master incompleto.

`build_master_table.py` construye un grid canónico municipio × día (11 × 2,404 = 26,444 filas) y hace left join de las fuentes dinámicas por date+municipio, con validate="many_to_one". La ausencia de cualquier fuente es un error.

Estáticas conservadas en el master: elevación, distancia al río y centroide. Población, viviendas, área y ciclones quedan en dim_municipios.parquet, porque con 11 municipios cada estática funciona como identificador del municipio, y los conteos históricos de ciclones incluyen años posteriores a cada fila (fuga).
Features derivadas (solo información hasta el día t): lags de 1, 2, 3 y 7 días, medias móviles de 7 y 30 días, lluvia acumulada de 3 a 90 días, días sin lluvia, rango térmico, déficit de presión de vapor, AOD móvil de 7 días y estacionalidad cíclica.
Los targets no se crean aquí porque dependen del horizonte; year se conserva solo para el walk-forward.
Tabla con PCA

`build_master_pca.py` agrega componentes principales al master y produce master_table_pca.parquet, un manifest y los objetos congelados (pca_bloques.joblib) en data/master/pca/<version>/.

Bloques (sin AOD; el script verifica que cada columna esté en exactamente un bloque): temp, lluvia, atmos. La lluvia y sus derivadas pasan por log1p.
Transformación: se resta una climatología suavizada (ventana circular de 15 días) por municipio y día del año, se estandariza con z-score y se aplica SVD por bloque.
Columnas nuevas: temp_PC1…, lluvia_PC1…, atmos_PC1…, con el número de componentes que alcanza 80 %, 90 % o 95 % de varianza acumulada (--max-level, default 0.95).
Representaciones del manifest: orig65, solo_pcs_<nivel> y orig+pcs_<nivel>.
Verificación: al terminar, recarga los objetos congelados y comprueba que los PCs guardados coinciden con la transformación.

Fuga en backtests. Por defecto el PCA se ajusta con todos los años, así que master_table_pca.parquet filtra información del futuro a cualquier backtest. Para evaluar con walk-forward genera un corte único anterior al primer fold:

python -m src.pipeline.build_master_pca --fit-until 2022-12-31

Esto produce master_table_pca_fit20221231.parquet. Para usarlo en models/, agrega esa ruta a TABLES en model_config.py. Para PCs reajustados por fold, usa src/data_analysis/pca_walkforward.py.

## Hallazgos clave del Análisis Exploratorio (EDA)

Basado en el análisis de $26,444$ filas y $75$ columnas guardadas en la tabla maestra:

Zero-Inflation en Lluvia: El 70% de las observaciones de lluvia son exactamente $0\text{ mm}$ (mediana $0\text{ mm}$, media $1.39\text{ mm}$, asimetría/skewness $4.82$). Esto justifica separar el modelado en probabilidad de ocurrencia (clasificación) antes que intentar predecir montos continuos.
Faltantes en AOD (MAIAC): Presenta un 20.6% de datos faltantes a nivel anual, concentrados estacionalmente debido a la nubosidad (41% de faltantes en septiembre vs. 5% en marzo).
Incertidumbre CHIRPS vs. NASA POWER: Coinciden en clasificar días secos/mojados en el 84.2% de los casos, con una correlación de Spearman $\rho = 0.49$.
Estabilidad Térmica: `T2M_MIN` muestra una distribución simétrica con media de $10.37^\circ\text{C}$ y mediana de $10.80^\circ\text{C}$, confirmándose como un objetivo de regresión estable.

# Segmentación inteligente K means

`src/pipeline/segmentation/` agrupa los municipios-mes de Aguascalientes en regímenes ambientales con K-Means. Es un análisis descriptivo: no genera predicciones ni evaluaciones oficiales, y el AOD, los lags, las medias móviles, los targets y las columnas estáticas o de ciclones quedan fuera.

`seg_config.py` concentra las constantes: ruta del master, variables, umbral de varianza de PCA (0.90), rango de K (2 a 10), K mínimo final (3), semilla y umbrales de preparación para analítica avanzada.

`prepare.py` agrega las variables meteorológicas crudas por municipio y mes (la lluvia se suma y el resto se promedia), descarta los meses con menos de 20 días observados, estandariza con z-score y aplica un PCA único sobre toda la matriz municipio-mes. Es distinto del PCA walk-forward de `src/data_analysis/pca_walkforward.py`: aquel se ajusta por fold para evitar fuga en el pronóstico, y este es descriptivo, por lo que un ajuste global es suficiente.

`kmeans.py`corre K-Means sobre los componentes para K de 2 a 10. Reporta inercia y silhouette, marca el codo y elige la K con mayor silhouette entre K ≥ 3, porque K=2 suele ser solo una separación estacional. El parámetro `--k` de `run_all.py` permite forzar otra K.

`characterize.py`  calcula el perfil de cada cluster, la varianza de cada variable explicada por los clusters (η²) y la validación:
- silhouette global y por cluster;
- Davies-Bouldin y Calinski-Harabasz;
- estabilidad por bootstrap (ARI en 30 ajustes con submuestras del 80 %);
- NMI contra mes calendario y contra municipio.

`visualize.py`genera las figuras en `outputs/`:
- PCA scatter con centroides;
- pair plot;
- heatmap de centroides;
- tamaños de cluster;
- distribución por mes calendario;
- composición por municipio.

`report.py`  escribe `outputs/intelligent_segmentation.md` con todas las matrices, la clasificación del proyecto (READY FOR ADVANCED ANALYTICS, CONDITIONALLY READY o ADDITIONAL DATA REQUIRED) y el Executive Summary.

## Ejecución de la segmentación

```bash
cd src/pipeline/segmentation
python run_all.py          # pipeline completo
python run_all.py --k 4    # fuerza K
python report.py           # regenera solo el markdown a partir de outputs/
```

Antes de correrlo hay que revisar en `seg_config.py` el nombre del archivo master y los de las columnas de `VARS`; si algún nombre no coincide, `prepare.py` se detiene y lista las columnas disponibles.

## Resultados y límites de la segmentación

Los resultados completos están en `src/pipeline/segmentation/outputs/intelligent_segmentation.md`. Los segmentos pueden ser en buena medida estacionales, y el reporte lo cuantifica con el NMI contra el mes calendario. Solo hay 11 municipios que comparten sistemas meteorológicos. La agregación mensual oculta la variabilidad intramensual. K-Means asume clusters compactos y de tamaño similar. No hay validación externa de los segmentos.

## Conflicto de OpenAQ y MAIAC

clean.py aplicó a ambas fuentes nombres normalizados, sentinelas y fuera de rango a NaN, y duplicados eliminados. En MAIAC se verificó la coherencia entre aod_055_count, aod_055_mean y aod_qa_best_pct, y se marcaron celdas con menos de 10 píxeles.

OpenAQ quedó fuera del master porque cubre el 3.4 % de las celdas, todas de la capital.
Correlación de Spearman entre aod_055_mean y pm25_mean en la capital, solo con AOD observado (n = 896): ρ = −0.12, casi sin señal. Se descartó calibrar AOD a PM2.5.
La proporción imputada fue 0 %: no hay fuga por gap filling (qc_aod_imputed es constante y no debe entrar a X).
El AOD se mantiene en el master (79.4 % de cobertura), pero sus columnas no se usan como features del modelo evaluado.
Decisiones antes del modelo

## Auditoría temporal y resultados de rain_leakage.py

Reúne tres evaluaciones reproducibles:

leakage: reconstruye las features con build_master_table.add_features y las compara con las del master. Además altera los valores de las fuentes en fechas posteriores a 12 cortes aleatorios y comprueba que las features anteriores no cambien. Las 53 features evaluadas reproducen las del master y no usan información futura.
rain: la única habilidad útil es la probabilidad de ocurrencia a un día: BSS = 0.24 y AUC = 0.85. El monto de lluvia (dos etapas y Tweedie) no supera la climatología. Se congela el clasificador de ocurrencia a h=1 y no se sigue ajustando un modelo de monto.
scope: para T2M_MIN, el modelo global iguala o supera al ajuste por municipio; a h=1 obtiene skill = 0.19 frente al mejor baseline evaluado. T2M_MAX no muestra habilidad en ningún horizonte. A h=3 y h=7 ningún modelo supera el baseline suavizado.

Los CSV se escriben en src/pipeline/outputs_fase2/ (rain_eval.csv, scope_<variable>.csv). Los resultados acotan el uso operacional a temperatura mínima global y ocurrencia de lluvia, ambos a un día; no respaldan T2M_MAX, horizontes de 3 o 7 días ni predicción del monto de lluvia.

Verificar: el README original habla de 53 features auditadas, pero build_master_pca.py y los resúmenes de models/ cuentan 65 columnas base (sin AOD). Aclara qué 12 columnas separan ambas cifras (por ejemplo, features agregadas después de la auditoría) o actualiza el número.

53 features:Subconjunto de variables meteorológicas dinámicas estrictamente auditadas contra *data leakage* temporal hasta el día $t$.
65 features (`base`): Conjunto numérico completo de la tabla maestra (agrega métricas de radiación y estacionalidad amplia). Es la corrida recomendada.
72 features (`all`): Suma a la base las 7 variables estáticas (geometría, población, viviendas y declaratorias históricas de ciclones).

## Auditoría de targets y calibración (lluvia, h=1)

**Scripts:** `src/pipeline/audit_targets.py`, `src/pipeline/audit_calibration.py` (salidas en `outputs_fase2/audit/`).

**Targets:** 5 chequeos en PASS sobre `master_table.parquet` (grid diario sin huecos, `shift(-h)` igual a reconstrucción independiente por fecha+h para rain y tmin, sin contaminación entre municipios, sin features copia del target o del futuro). El solapamiento train/test por horizonte es de 11 filas por fold y se excluye con `train_mask`.

**Calibración (walk-forward 2023-2026, referencia: climatología por municipio y día del año):**
- BSS = 0.234, IC95% [0.170, 0.284] (bootstrap por bloques de mes). La habilidad se sostiene.
- El modelo crudo es sobreconfiado: pendiente 0.66, ECE 0.040, `mean_p` 0.152 frente a `obs_rate` 0.18.
- Por fold, la pendiente cruda va de 0.61 a 0.71 (estable) y el intercepto de -0.29 a +0.09 (deriva de tasa base).
- Platt/isotónica bajan el ECE a ~0.013 sin mejorar el BSS: ganan confiabilidad, no habilidad.

**Pendiente:** regularizar el modelo (`max_depth`, `min_child_weight`, `reg_lambda`) con criterio fijado antes de mirar los folds, y recalibrar con varios años previos o monitorear `mean_p` frente a `obs_rate` en operación.

**Limitaciones:** solo 4 folds anuales; calibrar con un único año previo es inestable en el intercepto; `master_table_pca_fit20231231` no es válida para el fold 2023.

## Reglas de entrenamiento
Targets con groupby("municipio")[var].shift(-h), h ≥ 1, fuera del master.
X excluye date, municipio, year, los targets y qc_aod_imputed.
Walk-forward por año con ventana expansiva (folds 2023–2026; 2026 es año parcial).
Baselines: persistencia y climatología por municipio y día del año.
Corrida A (sin AOD) y corrida B (con AOD).
Resultados de la línea XGBoost
Primer test de XGBoost: el AOD no aporta de forma consistente y queda fuera (usar_aod=False). Los skills iniciales, medidos contra una climatología sin suavizar, estaban inflados.
Fase 2, leakage: 12 cortes aleatorios; las 53 features no usan información futura y reproducen el master.
Fase 2, lluvia (≥ 1 mm): solo hay habilidad en probabilidad de ocurrencia a h=1 (BSS 0.24, AUC 0.85, positivo en los 4 años). A h=3 y h=7 el BSS es negativo. Tweedie es peor que la climatología. El modelo de dos etapas gana en deviance solo en 2 de 4 años a h=1.
Fase 2, T2M_MIN: skill global contra el mejor baseline suavizado de 0.19 a h=1 (positivo en los 4 años), 0.03 a h=3 y −0.03 a h=7. El global supera al de por municipio en 9 de 12 combinaciones.
Fase 2, T2M_MAX: skill de 0.003, −0.04 y −0.045 a h=1, 3 y 7, con signo cambiante entre años. Se excluye del piloto.
Conclusión: el piloto defendible es T2M_MIN global a h=1 y probabilidad de lluvia a h=1, a escala municipal, no vecinal.
Comparación de modelos (src/pipeline/models)

Compara seis modelos de scikit-learn con el mismo protocolo walk-forward. Es una línea independiente de XGBoost: usa imputación por mediana y estandarización dentro de cada fold, y no depende de NaN nativos.

Tarea	Target	Modelos
Clasificación	Lluvia al día siguiente (precipitation_mm ≥ 1 mm, RAIN_THRESHOLD_MM)	Naive Bayes, Neural Network, SVM
Regresión	T2M_MIN al día siguiente	Linear Regression, Neural Network Regressor, Support Vector Regression
Archivos
Archivo	Función
model_config.py	Rutas, tablas (master, pca), feature sets, horizonte (HORIZON=1), folds (FOLD_YEARS), RANDOM_STATE=42, columnas de lluvia y temperatura
dataset.py	build_dataset: carga la tabla, une estáticas según el feature set, crea el target con shift(-h) y devuelve X, y, año y persistencia; feature_group clasifica cada columna
runner.py	ModelSpec (nombre, tarea, parámetros, complejidad, interpretabilidad, despliegue) y run_model: walk-forward, métricas, importancia por permutación, gráficos y *_summary.json
evaluation.py	Métricas de clasificación (accuracy, precision, recall, F1, ROC AUC) y regresión (MAE, MSE, RMSE, R²)
plots.py	Matriz de confusión, ROC, overlay de ROC, predicho vs real, importancia y heatmap de importancia
report.py	Lee los *_summary.json y genera machine_learning_challenge.md y las matrices de importancia
run_all.py	Corre los seis modelos y el reporte
naive_bayes.py, svm_classifier.py, mlp_classifier.py, linear_regression.py, svr.py, mlp_regressor.py	Un SPEC por modelo
Feature sets (--features)
Set	Contenido	Estado
base	Todas las columnas numéricas de la tabla, sin llaves, sin targets, sin AOD y sin columnas constantes	Recomendado
aod	base + columnas AOD	Solo para comparar
static	base + geom_area_km2, pob, viv (desde dim_municipios.parquet)	Exploratorio: identifican municipios
all	static + 4 columnas de declaratorias por ciclones; sin AOD	Exploratorio: los conteos de ciclones incluyen años posteriores a cada fila (fuga)

Una columna con un solo valor en la tabla se descarta, y un assert falla si se cuela una columna AOD fuera del set aod. Con --table pca, las features son las 65 originales más todos los PCs guardados en el parquet, lo que añade redundancia fuerte y hereda la fuga del PCA ajustado con todos los años (ver Tabla con PCA).

# Protocolo
Validación: walk-forward por año con ventana expansiva (folds 2023–2026); cada año de prueba se predice con un modelo entrenado en los años anteriores.
Pipeline por fold: SimpleImputer(mediana) → StandardScaler → modelo, ajustado solo con filas de entrenamiento.
Sin ajuste de hiperparámetros: los parámetros están fijos en cada script para no usar los folds de prueba en la selección.
Importancia: permutación sobre el último fold (2026, año parcial), muestra de 1,000 filas y 3 repeticiones. Mide el aumento de MAE o la caída de ROC AUC.
Baseline de regresión: persistencia (T2M_MIN de hoy). Skill = 1 − MAE_modelo / MAE_persistencia.
Clasificación: umbral fijo de 0.5. Las métricas de ranking (ROC AUC) usan predict_proba o, en SVM, decision_function; SVM no entrega probabilidades.
Parámetros
Modelo	Parámetros	Complejidad	Interpretabilidad	Despliegue
Naive Bayes	var_smoothing=1e-9	Low	High	Low
Neural Network	capas (64, 32), relu, alpha=1e-4, early_stopping=True, max_iter=300, random_state=42	High	Low	Medium
SVM	rbf, C=1.0, gamma=scale, class_weight=balanced	Medium	Low	Medium
Linear Regression	fit_intercept=True	Low	High	Low
Neural Network Regressor	igual que la red de clasificación; target estandarizado	High	Low	Medium
Support Vector Regression	rbf, C=1.0, epsilon=0.1, gamma=scale; target estandarizado	Medium	Low	Medium
Regla de selección

El mejor modelo es el de mayor ROC AUC (clasificación) o menor MAE (regresión). Si varios quedan a menos de 2 % del mejor, gana el de menor complejidad. Umbrales del veredicto:

Criterio	Clasificación	Regresión
Útil	ROC AUC ≥ 0.70	MAE por debajo de persistencia
Fuerte	ROC AUC ≥ 0.80	≥ 10 % de mejora en MAE
Confiable	Todos los folds cumplen "útil"	Todos los folds cumplen "útil"

Veredicto: READY FOR MODEL VALIDATION (todo cumple), CONDITIONALLY READY (alguna tarea es útil) o ADDITIONAL DATA REQUIRED.

Ejecución
cd src/pipeline/models
python run_all.py --table master --features base     # corrida recomendada
python run_all.py --table master --features all      # exploratoria
python naive_bayes.py --features base                # un solo modelo
python report.py --features base                     # regenera solo el reporte
Salidas

Se guardan en src/pipeline/models/outputs/[<tabla>/][<features>/]: la tabla master con base va en outputs/, master con all en outputs/all/ y pca con all en outputs/pca/all/.

# Archivo	Contenido
<slug>_summary.json	Parámetros, lista de features, métricas agregadas, baseline y tiempos
<slug>_folds.csv	Métricas por fold
<slug>_predictions.parquet	y_true, y_pred, y_score (y persistencia en regresión)
<slug>_importance.csv / .png	Importancia por permutación
clf_*_confusion_matrix.png, clf_*_roc.png, clf_roc_overlay.png	Gráficos de clasificación
reg_*_pred_vs_actual.png	Predicho vs real
classification_feature_importance_matrix.csv, regression_feature_importance_matrix.csv	Importancia de todas las features por modelo
*_importance_heatmap.png	Heatmap de las 20 features más importantes
machine_learning_challenge.md	Reporte completo (inventario de features, evaluación, comparación, selección, insights, resumen)

El reporte solo incluye los modelos que tengan *_summary.json en la carpeta de esa corrida; si falta un modelo, revisa que su script terminó sin error.

# Resultados de la corrida exploratoria (master, all, 72 features, 26,433 filas)

Clasificación (lluvia ≥ 1 mm a h=1; lluvia en 18.0 % de los días de prueba):

Modelo	Accuracy	Precision	Recall	F1	ROC AUC	CV de AUC por fold
Naive Bayes	0.768	0.417	0.721	0.528	0.808	5.3 %
Neural Network	0.835	0.545	0.522	0.533	0.792	5.5 %
SVM (seleccionado)	0.820	0.500	0.701	0.584	0.845	3.5 %

Regresión (T2M_MIN a h=1; MAE de persistencia 1.322):

Modelo	MAE	RMSE	R²	vs persistencia	Tiempo de ajuste
Linear Regression (seleccionado)	0.986	1.269	0.884	+25 %	1.2 s
Support Vector Regression	1.133	1.454	0.847	+14 %	235.8 s
Neural Network Regressor	1.336	1.712	0.789	−1 % (no supera)	89.4 s

Lectura: el modelo lineal gana en regresión, así que la señal de T2M_MIN a un día es en su mayoría lineal (persistencia y estacionalidad) y el modelo complejo no aporta. En lluvia, el SVM tiene el mejor ranking, pero no es comparable con el BSS de 0.24 de rain_leakage.py: aquí no hay baseline de climatología ni probabilidades calibradas.

# Cómo analizar los resultados

Orden recomendado de lectura del reporte: Feature Inventory (qué columnas entraron) → Model Evaluation Matrix → Stability (CV y peor fold) → Feature Evaluation → Limitations. Qué revisar en cada parte:

Confirma el feature set antes de leer métricas. El encabezado del reporte y el resumen ejecutivo lo declaran. Una corrida all o static no es comparable con base.
No compares skills de baselines distintos. models/ mide contra persistencia (+25 % MAE); la Fase 2 mide contra el mejor baseline suavizado (skill 0.19). El README documenta que medir contra climatología sin suavizar infla el skill. Para decidir, usa la Fase 2.
Desconfía de importancias gigantes. En la regresión lineal, T2M_MIN, T2M_MAX y t2m_rango suman importancias de ~10⁵. Son dependientes exactas (t2m_rango = T2M_MAX − T2M_MIN), así que los coeficientes se cancelan y la permutación rompe esa cancelación. No significa que sean las variables más útiles; compara solo las importancias de las redes y del SVR, o quita t2m_rango.
Una estática en el top es mala señal. viv y pob aparecen entre las 10 principales de la regresión lineal. Identifican municipios, no explican el clima del día siguiente.
Lee el peor fold, no solo el promedio. El peor fold de los tres regresores es 2024; 2026 es año parcial y su prueba es más corta.
Con 4 folds no hay intervalos creíbles. Diferencias menores a ~2 % entre modelos no son concluyentes.
Importancia ≤ 0. Las features con importancia media ≤ 0 (21 de 72 en clasificación) son ruido o redundantes; sirven para podar.
Recall y precision en lluvia. Con 18 % de días lluviosos, accuracy engaña. El umbral de 0.5 no está optimizado para el costo de falsas alarmas o lluvias perdidas.
Cruza resultados entre carpetas. Compara outputs/ (base) contra outputs/all/ y outputs/pca/... para medir si más columnas realmente mejoran.
Monitoreo

La Fase 3 (monitor_rain.py) congela los dos modelos del piloto (entrenados hasta [FECHA_CORTE]) y los monitorea con una ventana de [VENTANA] días. Calcula el skill móvil de 90 días contra el baseline congelado: si es negativo hoy y hace 90 días, el estado es RETIRAR; si solo es negativo hoy, ALERTA. También vigila el porcentaje de NaN en las columnas base. Para ensayarlo hace falta un corte anterior a mediados de 2025 y al menos 180 días posteriores.

Completa [FECHA_CORTE] y [VENTANA] con los valores reales del script.
# Deep Learning (`pipeline/deep_learning/` y `pipeline/dl_validation/`)

Evalúa si un LSTM multivariante mejora a los modelos XGBoost congelados en las dos tareas del piloto (ocurrencia de lluvia ≥1 mm y T2M_MIN, ambas a h=1). No reemplaza al pipeline de ML: usa el mismo master, la misma validación walk-forward y los mismos baselines. **Conclusión: MACHINE LEARNING SUFFICIENT en ambos targets; el LSTM no justifica su complejidad.**

## `deep_learning/`: el modelo

| Archivo | Función |
|---|---|
| `params.py` | Única fuente de configuración: ventana, hiperparámetros, registro `TARGETS`, rutas |
| `data.py` | Carga del master, targets (`shift(-h)` por municipio), ffill hacia atrás, escalado por fold, ventanas por municipio |
| `model.py` | `MultiTaskLSTM`: LSTM compartido, capa densa y una cabeza lineal por target |
| `train.py` | Entrenamiento con early stopping, predicción, curvas de aprendizaje |
| `evaluate.py` | Accuracy, precision, recall, F1, ROC AUC, BSS, ECE (clasificación); MAE, RMSE, R² (regresión) |
| `report.py`, `run.py` | Generan `deep_learning.md` (Pasos 2 a 8) y orquestan la corrida |

**Arquitectura:** ventana de 30 días × 66 features por municipio (sin AOD ni `qc_aod_imputed`), LSTM de 1 capa (64 unidades) → Dropout 0.3 → Dense 32 (ReLU) → una cabeza lineal por target (logit para lluvia, valor estandarizado para T2M_MIN). **Entrenamiento:** Adam (lr 1e-3), batch 256, máximo 50 épocas, early stopping con paciencia 5, pérdida BCE-with-logits + MSE con pesos 1.0. **Validación:** walk-forward expansivo, test 2023–2026, validación = año anterior; escalador, estandarización del target y climatología se ajustan solo con años de entrenamiento.

Para añadir un target se agrega una entrada en `TARGETS` (tipo, columna, umbral, peso, CSV de baseline) y su clave en `ACTIVE_TARGETS`.

### Cambios hechos durante la validación

- `targets` y `seed` ahora se pasan como argumentos a `add_targets`, `build_fold`, `fit`, `predict`, `loss_fn` y `evaluate_fold`. Antes se leían de `params` al importar, por lo que cambiarlos en tiempo de ejecución no tenía efecto: las 5 semillas y las 3 configuraciones del primer benchmark producían la misma corrida, y las cifras de T2M_MIN de la configuración de un solo target correspondían a la columna equivocada.
- `build_fold` purga las filas de train y validación cuyo target cae en el periodo siguiente (h días), para que ningún target cruce el corte entre splits.
- Los `groupby` usan `observed=True`.
- `FASE2_DIR` se define en `params.py` y `dl_validation/cfg.py` lo reutiliza.
- La primera comparación (+0.188 de ganancia en lluvia y veredicto "DEEP LEARNING RECOMMENDED") era inválida: el baseline se promedió sobre los horizontes h=1, 3 y 7 de `rain_eval.csv`. Se retira.

## `dl_validation/`: la validación

| Archivo | Función |
|---|---|
| `cfg.py` | Semillas, configuraciones, baselines XGBoost (CSV, filtros, métrica), umbrales del gate, parámetros de explicabilidad |
| `common.py` (hoy en `pipeline/common.py`) | Carga, entrenamiento por fold, lectura del baseline, climatología suavizada, persistencia y scoring |
| `leakage.py` | Pruebas de integridad de targets |
| `benchmark.py` | 5 semillas × 4 folds × 3 configuraciones (rain_only, t2m_only, multitask) |
| `gate.py` | Decide el veredicto por target |
| `explain.py` | Permutation importance (por feature, grupo y bloque de lags) y gradient×input; solo si un target pasa el gate |
| `write_report.py`, `run_validation.py` | Generan `dl_validation.md` y ejecutan las etapas (`python run_validation.py [leakage benchmark gate explain report]`) |

Salidas en `pipeline/dl_validation/outputs/`: `leakage.json`, `benchmark_runs.csv`, `benchmark_summary.json`, `calibration.csv`, `gate.json`, `explain.json`, `figures/` y `dl_validation.md`.

### Proceso

1. **Integridad:** se verifican huecos de fechas por municipio, la alineación de cada target contra una reconstrucción por unión de fechas (no por `shift`), y un placebo con targets barajados dentro de cada municipio, que no debe mostrar habilidad.
2. **Benchmark justo:** cada modelo se compara en el mismo año de test contra el mismo baseline. En clasificación se usa BSS contra climatología suavizada por día del año. En regresión, skill = 1 − MAE / mejor(persistencia, climatología suavizada). El umbral de decisión de lluvia se ajusta en el año de validación (máximo F1) y se aplica en test. El baseline XGBoost se lee de `outputs_fase2/` (lluvia: `bss` a h=1; T2M_MIN: `skill_global` a h=1).
3. **Gate:** el LSTM se recomienda solo si supera a XGBoost por más de max(0.02, 2 × desviación entre semillas) en todos los folds y su skill es positivo en todos. Los empates se resuelven a favor de XGBoost.
4. **Explicabilidad:** solo se ejecuta sobre un target que pase el gate.

### Resultados

| Chequeo | Resultado |
|---|---|
| Huecos de fechas | 0 |
| Desalineaciones de targets | 0 de 26,433 (ambos targets) |
| Placebo (test 2025) | BSS 0.003 (lluvia), R² 0.009 (T2M_MIN): sin habilidad espuria |

Skill (BSS en lluvia) por año de test:

| Target | Modelo | Media | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| Lluvia ≥1 mm | LSTM multitask (std semillas 0.010) | 0.208 | 0.208 | 0.155 | 0.257 | 0.213 |
| | LSTM solo lluvia | 0.204 | 0.207 | 0.150 | 0.257 | 0.201 |
| | XGBoost | 0.236 | 0.291 | 0.159 | 0.245 | 0.248 |
| T2M_MIN | LSTM multitask (std 0.009) | 0.165 | 0.122 | 0.071 | 0.189 | 0.276 |
| | LSTM solo T2M_MIN | 0.152 | 0.111 | 0.045 | 0.172 | 0.279 |
| | XGBoost (global) | 0.190 | 0.184 | 0.114 | 0.181 | 0.281 |

Lluvia, clasificador multitask: ROC AUC 0.839, ECE 0.037, umbral ajustado 0.37, precision 0.601, recall 0.576, F1 0.582.

| Target | Ganancia media vs XGBoost | Umbral | Folds ganados | Multitask − single | Veredicto |
|---|---|---|---|---|---|
| Lluvia | −0.027 | 0.021 | 1/4 | +0.005 | MACHINE LEARNING SUFFICIENT |
| T2M_MIN | −0.025 | 0.020 | 1/4 | +0.013 | MACHINE LEARNING SUFFICIENT |

### Interpretación

- El LSTM queda por debajo de XGBoost en ambos targets con una diferencia mayor que la variabilidad entre semillas, y gana solo 1 de 4 folds en cada uno (2025 en ambos casos; en lluvia 2025 es 0.257 contra 0.245, y en T2M_MIN 0.189 contra 0.181).
- El encoder compartido (multitask) no aporta frente a un modelo por target: la diferencia (+0.005 y +0.013) está dentro del ruido.
- Con ~2,400 observaciones diarias por municipio, el costo adicional de un LSTM (dependencia de torch, secuencias, reentrenamiento) no se traduce en habilidad.
- No se activa la expansión a más variables, ya que XGBoost tampoco mostró habilidad en T2M_MAX, monto de lluvia ni h=3/h=7.

### Limitaciones

- 4 folds, 2026 parcial: los intervalos de confianza no son creíbles. La desviación entre semillas mide solo la variabilidad de inicialización, no la de los datos.
- El baseline XGBoost proviene de `outputs_fase2/` con su propia climatología suavizada; el LSTM se evalúa contra una climatología suavizada ajustada con años anteriores al test. Son comparables pero no idénticas.
- La calibración del LSTM se midió (ECE 0.037), pero la de XGBoost sigue pendiente de revisión.
- Los datos de NASA POWER, CHIRPS y MAIAC pueden tener revisiones históricas; no hay regla de detección todavía.

## Siguiente paso

Cerrada la línea de DL, la explicabilidad se aplica a los modelos XGBoost congelados (TreeSHAP, permutation importance por grupo de features y estabilidad entre los 4 folds) en un subdirectorio `pipeline/xai/`. Reabrir DL solo si cambian los datos (más años o fuentes) y el gate vuelve a evaluarse con las mismas reglas.

## exp_ai: Explainability of the frozen XGBoost pilot

### Purpose
`exp_ai` explains the XGBoost models that passed the `dl_validation` gate (no deep-learning model beat them) and judges how far they can be trusted. It covers two targets at h=1 day over 11 municipalities: **rain_occ** (rain ≥ 1 mm tomorrow, classifier) and **t2m_min** (tomorrow's minimum temperature, regressor). It explains a **single fold**: test year 2025, train on years < 2025 with an H-day purge so no training target overlaps the test year. `dl_validation`'s conclusions rest on four folds, so this report does not replace that evidence.

### Architecture
Pipeline run by `run.py`: `train → shap_analysis → lime_analysis → assess → report`.

| Stage | Script | Role |
|---|---|---|
| Config | `cfg.py` | Paths, horizon, seed, test year, targets, base hyper-parameters, tuning grid |
| Shared | `common.py` | JSON I/O, figure saving, dashboard registration, prediction, `md_table`, representative/critical case selector |
| Data | `data.py` | Builds shifted targets per municipality, engineered features, numeric feature selection, purged split |
| 1 | `train.py` | Walk-forward tuning (CV years 2023-2024), fits one model per target, writes `metrics.json` |
| 2 | `shap_analysis.py` | Global importance, half-year stability, per-municipality error and bias ratio, beeswarm/bar/waterfall/force plots, `shap_*.json` |
| 3 | `lime_analysis.py` | Explains the same selected cases on train-median-imputed data, measures top-5 overlap and sign agreement with SHAP, `lime_*.json` |
| 4 | `assess.py` | Converts the evidence into six qualitative levels, collects risk flags, writes `assessment.json` |
| 5 | `report.py` | Renders everything into `outputs/exp_ai.md` |

### Logic
**Features.** Beyond the master-table columns, `data.py` adds domain-wide same-day precipitation (mean and wet fraction across municipalities), 1-day changes in pressure, humidity and `T2M_MIN`, a 3-day `T2M_MIN` trend, `T2M_MIN` anomaly vs its 30-day mean, and dewpoint / dewpoint depression. All use information up to day t only.

**Training.** Hyper-parameters (depth, min child weight, learning rate / trees) are chosen by walk-forward validation on 2023 and 2024 (Brier for rain, MAE for temperature). 2025 is never used for tuning. Rain skill is the Brier Skill Score against a smoothed per-municipality climatology. Temperature skill is measured against a persistence baseline (today's `T2M_MIN`).

**Cases explained.** SHAP and LIME explain the same cases: two typical days (25th/75th percentile of prediction) plus critical ones. These are the most uncertain, missed event and false alarm for rain, and the largest over- and under-estimate for temperature.

**Assessment (`assess.py`).** Six criteria per target, each HIGH / MEDIUM / LOW:

| Criterion | Based on |
|---|---|
| Transparency | SHAP additivity error < 1e-3 and half-year ranking stability ρ ≥ 0.8 |
| Consistency | min(SHAP-LIME top-5 overlap, sign agreement) ≥ 0.6 with stability ≥ 0.8 |
| Interpretability | Share of impact held by the top-5 features (≥ 50% HIGH, ≥ 30% MEDIUM) |
| Trustworthiness | Skill > 0, calibration (ECE ≤ 0.05), municipal error ratio < 1.5, no flags |
| Stakeholder Readiness | Top-5 / top-10 concentration; **capped at MEDIUM when the persistence flag is raised** |
| Ethical Considerations | Only bias/proxy issues: static `geom_`/`elev`/`dist_` features, municipal error ratio ≥ 1.5, plus licence and scope limits. Never HIGH because source licences are unverified |

Model-quality weaknesses (single-driver dependence, miscalibration, SHAP/LIME disagreement, persistence, feature/lag sign flips) are **not** ethics items. They appear as Step 6 risks and lower Trustworthiness. Persistence is flagged for the regressor when the top driver is today's `T2M_MIN`, and for the classifier when same-day precipitation features carry ≥ 10% of total impact. The Step 8 recommendation comes from the mean level score (HIGH = 2, MEDIUM = 1, LOW = 0): ≥ 1.5 with no LOW → "EXPLAINABLE AND READY", ≥ 0.75 → "PARTIALLY EXPLAINABLE", otherwise "ADDITIONAL EXPLAINABILITY REQUIRED".

### Results (test year 2025)
| Target | Skill | Notes |
|---|---|---|
| rain_occ | AUC 0.892, Brier 0.096, **BSS 0.258**, ECE 0.033 | Tuned: depth 3, lr 0.05, 400 trees; 76 features |
| t2m_min | MAE 0.989 °C, R² 0.854, **skill vs persistence 0.212** | Tuned: depth 3, lr 0.03, 600 trees; 76 features |

| Criterion | rain_occ | t2m_min |
|---|---|---|
| Transparency | HIGH | HIGH |
| Consistency | HIGH | HIGH |
| Interpretability | MEDIUM | HIGH |
| Trustworthiness | MEDIUM | MEDIUM |
| Stakeholder Readiness | LOW | MEDIUM (capped) |
| Ethical Considerations | MEDIUM | MEDIUM |

**Recommendation: PARTIALLY EXPLAINABLE** (mean score 1.33 / 2).

**Main findings**
- **Rain** is driven by same-day, domain-wide precipitation (`dom_prectot_mean` 13%, `dom_precip_mean` 7%), dewpoint (7%) and radiation. Impact is spread over many features (top-5 hold only 37%), hence the LOW stakeholder rating. Rain is largely a nowcast of today's weather. Its failures are cases where the two precipitation sources (NASA POWER vs CHIRPS) disagree, and dry-season events the model misses.
- **t2m_min** leans on today's `T2M_MIN` (27%), `T2M` and dewpoint, which is the persistence flag. Skill beyond persistence is real but modest (0.21). Its largest errors occur on clear, dry nights.
- **SHAP and LIME agree** (top-5 overlap 64-80%, sign agreement 100%, all selected cases coherent), and municipal error is balanced (max/min ratio 1.24 rain, 1.07 temperature), so no bias flag fires.
- **Correlated features** (e.g. `ALLSKY_SFC_SW_DWN` vs its lag) show opposite directions. Read SHAP directions as attributions among correlated variables, not isolated causal effects.

### Limitations
- Single fold: one test year, so the results do not show stability across years.
- Source licences are unverified, which caps ethics at MEDIUM.
- The `dl_validation` gate numbers refer to the earlier pilot features and parameters and were not re-run.
- Scope: h=1 day, 11 municipalities, municipal-scale data (no personal data).

## Pendientes y límites conocidos
Definir quién re-entrena, monitorea y retira el modelo.
Falta probar que la construcción de targets no tenga fuga; la prueba actual solo cubre features.
La calibración de las probabilidades de lluvia no está verificada (y el SVM no entrega probabilidades).
Con 4 folds, los intervalos de confianza no son creíbles; 2026 es año parcial.
Los modelos de models/ no tienen ajuste de hiperparámetros; el early stopping de las redes usa una validación aleatoria dentro de los años de entrenamiento, no temporal.
Los 11 municipios comparten sistemas meteorológicos: las filas del mismo día no son independientes.
Reconciliar el conteo de features (53 auditadas vs 65 en models/).
Falta una regla para detectar cambios en NASA POWER, CHIRPS o MAIAC (revisiones históricas, flags de QA).
Revisar los términos de uso de INEGI, CENAPRED y OpenAQ.
Datos, licencias y atribución

## Data sources

Este proyecto usa datos ambientales, meteorológicos, geoespaciales y de calidad del aire de acceso público para desarrollar un pipeline reproducible de análisis de riesgo ambiental para los 11 municipios de Aguascalientes, México.

Source	Data used	Official documentation
NASA POWER	Near-surface temperature, relative humidity, wind speed, pressure, solar radiation, and precipitation variables	https://power.larc.nasa.gov/docs/
CHIRPS v2.0	Daily precipitation estimates	https://www.chc.ucsb.edu/data/chirps
NASA MAIAC / MODIS	Aerosol Optical Depth (AOD), approximately 0.55 µm	https://developers.google.com/earth-engine/datasets
INEGI	Municipal boundaries, population, elevation, and river-related geographic information	https://www.inegi.org.mx/
CENAPRED	Historical cyclone-related information, subject to the terms of the specific source dataset	https://www.gob.mx/cenapred
OpenAQ API v3	PM2.5 measurements for the municipality of Aguascalientes; excluded from the master dataset in the current pipeline	https://docs.openaq.org/
Licensing and attribution policy

The project distinguishes between the software developed for this repository and the third-party datasets accessed or processed by its scripts.

NASA POWER: data are acknowledged using the provider's recommended reference and citation guidance. The version and access date should be recorded for each dataset used.
CHIRPS: publicly available for use and redistribution under the applicable terms of the product. Appropriate source attribution and scientific references should be retained.
MAIAC / MODIS: the licensing and redistribution conditions of the exact satellite product must be checked independently of the Google Earth Engine service terms. This repository does not claim ownership of the original satellite data.
INEGI: information is attributed to INEGI in accordance with its official terms of free use. Source metadata are preserved where applicable, and modifications and derived analyses are identified as work performed by this project.
CENAPRED: the terms of the specific dataset are reviewed before redistributing source files. Public accessibility alone is not treated as proof of unrestricted redistribution rights.
OpenAQ: the applicable license and attribution requirements of both OpenAQ and the original data provider are checked before redistributing measurements or derived datasets.
Data redistribution

This repository prioritizes reproducibility through documented extraction and processing scripts rather than unrestricted redistribution of third-party data. Unless a dataset's applicable terms have been verified, downloaded source files and derived data files (including the master table and the contents of models/outputs/) are not included in the public repository. Users should obtain the data from the official providers and comply with the applicable terms of use.

# API credentials

Credentials are used only to access the relevant services and must not be committed to version control. Environment variables that may be required: GEE_PROJECT, INEGI_TOKEN (optional, depending on the access method) and OPENAQ_API_KEY. Secret values, personal access tokens, and credential files must remain outside the public repository.

# Disclaimer

This project is an independent research and educational initiative. It is not affiliated with, endorsed by, or officially supported by NASA, Google, the Climate Hazards Center, INEGI, CENAPRED, or OpenAQ.

Environmental datasets may contain measurement uncertainties, estimation errors, missing observations, and changes in methodology or availability. Results generated by this project are independent analyses and should not be interpreted as official assessments or warnings issued by the data providers. Users are responsible for verifying the applicable data licenses and terms before redistributing datasets, publishing derived products, or using the results for operational or commercial purposes.