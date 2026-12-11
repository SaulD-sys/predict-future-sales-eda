# Predict Future Sales: EDA y pipeline de Machine Learning

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Proyectos #1 y #2 del curso **Product Development** (Maestría), sobre el dataset
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data) de Kaggle.

| Fase | Objetivo | Notebooks |
|---|---|---|
| **Proyecto #1: EDA** | Analizar la estructura, calidad y patrones de las ventas para preparar el *forecasting* | `01` |
| **Proyecto #2: Pipeline de ML** | Construir el pipeline completo de ingeniería de características, entrenamiento e inferencia para predecir `item_cnt_month` (unidades vendidas por mes y par tienda-producto) en noviembre de 2015 | `02` a `05` |

> El RMSE reportado en este repositorio (**0.4327**) es el de una **validación histórica interna** (meses 27–33). **No es una puntuación oficial de Kaggle**: las predicciones no se han enviado a la competencia.

## Repositorios relacionados (Proyecto #3)

El pipeline entrenado (`models/full_pipeline.pkl`) se pone a disposición del equipo de negocio en el Proyecto #3, mediante un API y una web app en repositorios independientes:

| Pieza | Tecnología | Repositorio |
|---|---|---|
| **Investigación (Proyectos #1 y #2)** (este repositorio) | Jupyter, scikit-learn | [predict-future-sales-eda](https://github.com/SaulD-sys/predict-future-sales-eda) |
| API de predicción | FastAPI, Uvicorn, Pydantic · puerto 8000 | [predict_future_sales_api](https://github.com/SaulD-sys/predict_future_sales_api) |
| Web app (Dashboard y Predicción) | Streamlit, Plotly, pandas, requests · puerto 8501 | [predict_future_sales_webapp](https://github.com/SaulD-sys/predict_future_sales_webapp) |

El API incluye una copia exacta de `full_pipeline.pkl` (mismo SHA-256). La web app no carga el modelo: lo utiliza solo a través del API.

> **Publicar no es desplegar.** Los repositorios de GitHub contienen el código; ningún servidor queda en línea. El API y la web app se ejecutan localmente siguiendo las instrucciones de cada README.

## Integrantes del equipo

- Saúl De León
- Javier Estrada
- José Arenales

El presente proyecto comprende dos fases: análisis exploratorio de datos (EDA) y desarrollo del pipeline de Machine Learning.

Las evidencias de sincronización del repositorio por parte de los integrantes del equipo se encuentran en la carpeta [`ScreenShots_Pull/`](ScreenShots_Pull/).

## Datos

Ventas diarias de la cadena rusa 1C Company, de enero de 2013 (`date_block_num = 0`) a octubre de 2015 (`date_block_num = 33`). Fuente: [Kaggle · Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data).

| Archivo | Contenido |
|---|---|
| `sales_train.csv` | Ventas diarias históricas (una fila por producto, tienda y día) |
| `items.csv` | Catálogo de productos |
| `item_categories.csv` | Catálogo de categorías |
| `shops.csv` | Catálogo de tiendas |
| `test.csv` | 214,200 pares tienda-producto a predecir (noviembre de 2015, mes 34) |

Los datos (unos 100 MB) **no se versionan**: `.gitignore` excluye los CSV de Kaggle, el ZIP y el contenido de `data/`. Tampoco se versionan los PDF de instrucciones del curso.

## Estructura del repositorio

Estructura generada con la plantilla oficial **Cookiecutter Data Science** (v2.3.0):

```
├── data
│   ├── external, interim, processed   <- Carpetas de la plantilla (contenido no versionado; interim guarda temporales)
│   └── raw                            <- Archivos originales de Kaggle (no versionados)
├── docs, references, reports/figures  <- Carpetas de la plantilla
├── models
│   ├── preprocessing_pipeline.pkl     <- Pipeline de ingeniería de características (notebook 03)
│   ├── full_pipeline.pkl              <- Pipeline completo: preprocesamiento + modelo ganador (notebook 04)
│   └── predictions
│       └── submission.csv             <- Predicciones del mes 34 en formato Kaggle (notebook 05)
├── notebooks
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_exploration.ipynb
│   ├── 03_feature_creation.ipynb
│   ├── 04_model_training_n_tunning.ipynb
│   └── 05_inference_calculation.ipynb
├── src
│   ├── dataset.py                     <- Carga y limpieza reproducible (decisiones del EDA, con conciliación)
│   ├── features.py                    <- Mapper, grilla mensual, lags y transformadores del pipeline
│   └── modelos.py                     <- ModeloConRespaldo (paso final del pipeline completo)
├── ScreenShots_Pull                   <- Evidencias del pull de cada integrante
├── Makefile, pyproject.toml           <- Plantilla y dependencias del proyecto
└── README.md
```

## Instalación y reproducción

**Requisitos:** Python 3.12 (se usó 3.12.13) y las dependencias declaradas en `pyproject.toml`: pandas, numpy, scipy, statsmodels, matplotlib, seaborn, scikit-learn, lightgbm, pyarrow, joblib, psutil, jupyter e ipykernel. Versiones probadas: scikit-learn 1.9.1, lightgbm 4.7.0, pandas 3.1.1 y numpy 2.5.4.

1. **Clonar el repositorio**

   ```bash
   git clone https://github.com/SaulD-sys/predict-future-sales-eda.git
   cd predict-future-sales-eda
   ```

2. **Crear el entorno e instalar las dependencias** (con [uv](https://docs.astral.sh/uv/))

   ```bash
   uv venv .venv --python 3.12
   uv pip install --python .venv pandas numpy scipy statsmodels matplotlib seaborn scikit-learn lightgbm pyarrow joblib psutil jupyter ipykernel
   ```

3. **Descargar los datos de Kaggle.** Hace falta una cuenta gratuita y aceptar las reglas de la competencia. Extrae el ZIP **directamente** en `data/raw/`, de forma que queden `data/raw/sales_train.csv`, `items.csv`, `item_categories.csv`, `shops.csv`, `test.csv` y `sample_submission.csv`.

4. **Ejecutar los notebooks en orden** (01 → 05) con el kernel de `.venv`. Desde la línea de comandos:

   ```bash
   .venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/05_inference_calculation.ipynb
   ```

   En macOS o Linux, usa `.venv/bin/jupyter`. Cada notebook calcula sus rutas de forma relativa a la raíz del proyecto.

**Usar el pipeline entrenado sin reentrenar.** Las clases propias están en `src/`, así que la raíz del proyecto debe estar en la ruta de búsqueda de Python:

```python
import sys, joblib, pandas as pd
sys.path.insert(0, ".")                      # raíz del repositorio
pipeline = joblib.load("models/full_pipeline.pkl")
test = pd.read_csv("data/raw/test.csv").assign(date_block_num=34)
predicciones = pipeline.predict(test[["date_block_num", "shop_id", "item_id"]])
```

Se verificó que una copia que contiene **solo los archivos publicados** más los CSV de Kaggle carga ambos `.pkl` y reproduce `submission.csv` (diferencia máxima 3.55e-15).

**Recursos.** El proyecto se desarrolló en un equipo con **8 GB de RAM** (entre 1 y 2 GB disponibles) y un procesador de 4 núcleos, sin GPU. Las principales medidas de ahorro de memoria fueron:
- procesar los datos por bloques mensuales;
- usar float32;
- guardar temporales en `data/interim/` (alrededor de 2.6 GB, no versionados);
- entrenar los modelos de uno en uno, con 4 hilos.

En el notebook 04, el pico de memoria del proceso fue de alrededor de **3 GB**. El entrenamiento de las 15 configuraciones sumó 860 s, la sección completa de entrenamiento y validación tardó unos 29 minutos y la inferencia de los 214,200 pares, 6.1 s.

## Contenido de los notebooks

| Notebook | Contenido principal | Salida |
|---|---|---|
| **01_exploratory_data_analysis** | EDA de la fase 1: calidad de los datos, decisiones de limpieza, tendencia, estacionalidad, ACF/PACF e *insights* | Diagnóstico del dataset |
| **02_feature_exploration** | Grilla mensual sin fuga, selección de *lags* y demostración de los 6 procesos de ingeniería de características | Lista escrita de variables y transformaciones |
| **03_feature_creation** | Pipeline de scikit-learn (con `Mapper`) y pruebas automáticas de no fuga, integridad y serialización | `models/preprocessing_pipeline.pkl` |
| **04_model_training_n_tunning** | 5 modelos × 3 configuraciones, validación temporal, selección por RMSE y reentrenamiento final | `models/full_pipeline.pkl` |
| **05_inference_calculation** | Inferencia sobre `test.csv`, validación del formato y análisis descriptivo de las predicciones | `models/predictions/submission.csv` |

### Proyecto #1: hallazgos del EDA
- **Calidad:** datos estructuralmente confiables. No hay nulos, las fechas y los meses son coherentes y la integridad referencial es completa.
- **Limpieza** (trazable y conciliada): se excluyeron 6 duplicados exactos, se imputó 1 precio negativo (1,874), se unificaron 3 pares de tiendas duplicadas (0→57, 1→58, 11→10) y se conservaron las devoluciones.
- **Tendencia:** las unidades caen −17.22 % y −26.08 % interanual (enero–octubre).
- **Estacionalidad:** ciclo semanal (máximo en sábado) y pico anual en diciembre.
- **Cobertura de test:** solo el 52.04 % de sus pares tiene historial en el entrenamiento.

## Metodología del Proyecto #2

### Preparación y transformación de datos
- **Limpieza:** `src/dataset.py` reproduce exactamente la limpieza del EDA y la verifica contra sus totales conciliados (2,935,843 registros; 3,648,200 unidades netas).
- **Variable objetivo:** `item_cnt_month` es la suma mensual de `item_cnt_day`, recortada a **[0, 20]**. Las predicciones también se recortan a ese rango.
- **Grilla mensual sin fuga:** para cada mes *m*, se combinan las tiendas con ventas en *m − 1* con los productos con ventas en [*m − 3*, *m − 1*], y se rellena con 0 lo que no se vendió en *m*. La grilla nunca usa las ventas del mes que se predice.
- **Variables (154 columnas):**
  - ***lags* 1–12** del par, con indicadores de "sin historial disponible";
  - ventas de la tienda, del producto y de la categoría en *m − 1*;
  - antigüedad del producto, recencia del par y último precio;
  - un **respaldo para productos nuevos**: media de lanzamientos previos de su categoría × índice de la tienda;
  - calendario;
  - ciudad y tipo de tienda (con `Mapper`), grupo de categoría y **banderas de tienda**.

  **Ninguna variable de una fila del mes *m* usa ese mes ni meses posteriores.** Los *lags* llegan hasta 12 meses atrás. La antigüedad, la recencia, el último precio y el respaldo pueden usar todo el historial anterior a *m*.
- **Transformaciones** (ajustadas solo con datos de entrenamiento):
  - imputación numérica (0 o −1 más indicador; mediana para el precio) y categórica (constante "Desconocido");
  - *one-hot*;
  - tope del precio en el percentil 99.9;
  - `log1p`;
  - `StandardScaler`.

### Validación temporal
- **Particiones secuenciales, no aleatorias:** entrenamiento con los meses 0–26 (el mes 0 solo como historia), validación con los meses 27–33 y test con el mes 34.
- **Validación de un paso adelante:** cada mes de validación se predice con el historial disponible hasta el mes anterior, sin reentrenar.
- **Universo de validación principal:** tiendas con ventas en *m − 1* × productos con ventas en los 12 meses previos (3,914,743 filas). Se evalúa además por segmentos.
- **Pruebas automáticas:** confirman que alterar las ventas del mes evaluado o de meses posteriores no cambia ninguna característica.

### Modelos: 5 algoritmos × 3 configuraciones = 15 entrenamientos
Todos se entrenaron con la **misma submuestra estratificada por mes** (6.8 %, 801,042 filas; limitada por la RAM) y se evaluaron sobre las **mismas filas de validación**.

| Algoritmo | Mejor configuración | RMSE de validación |
|---|---|---|
| **Random Forest** | **B** | **0.4327** |
| HistGradientBoosting | A | 0.4346 |
| LightGBM | A | 0.4370 |
| Decision Tree | B | 0.4491 |
| Ridge | B | 0.5301 |
| *Referencia: ventas del mes anterior (lag 1)* | — | *0.5761* |
| *Referencia: predecir 0* | — | *0.6209* |

**Modelo ganador: Random Forest · B.** Sus hiperparámetros son `n_estimators=100`, `max_depth=16`, `max_features=0.3`, `min_samples_leaf=20`, `max_samples=0.5` y `random_state=42`.
- **Desempeño:** RMSE de validación histórica **0.4327**, un **24.9 % menor** que la referencia del *lag* 1. Es el mejor en 4 de los 7 meses de validación y se mantiene estable a lo largo de ellos.
- **Pipeline final:** se reentrenó con los meses 0–33 y se incluyó como paso final del pipeline, dentro de `ModeloConRespaldo`. Ese paso aplica el respaldo a los productos nuevos y recorta las predicciones a [0, 20].

### Predicciones del mes 34
- **Resultado:** se generaron **214,200 predicciones**, todas finitas y dentro de [0, 20], con media de 0.2624 unidades por par.
- **Formato:** coinciden con `sample_submission.csv` en columnas, tipos, `ID` y orden.
- **Productos nuevos:** los 15,246 pares de productos nuevos (7.12 % de test) reciben el respaldo de lanzamiento y aportan el 20.95 % de las unidades predichas.

## Principales hallazgos
- **Los ensambles de árboles son los mejores** (RMSE 0.4327–0.4407) y quedan muy juntos entre sí. Ridge es claramente inferior.
- **El respaldo para productos nuevos funciona.** El modelo no ve productos nuevos durante el entrenamiento, y en las celdas de lanzamiento de validación el respaldo reduce el RMSE entre un 7.6 % y un 11.5 % frente a cualquier modelo sin respaldo.
- **Más datos no cambian el resultado.** Entrenar LightGBM con 1.7 veces más datos apenas mejora su RMSE (de 0.4370 a 0.4365) y no cambia el ganador.

## Limitaciones
1. **Sin evaluación oficial:** no se conoce el desempeño real en noviembre de 2015. El RMSE de 0.4327 es de validación histórica.
2. **Submuestra:** por la RAM disponible, los modelos se entrenaron con el 6.8 % de la grilla por mes.
3. **Margen estrecho:** la diferencia entre el ganador y el segundo es pequeña (0.0019). Otra partición temporal podría cambiar el orden.
4. **Peso del respaldo:** el 20.95 % de las unidades predichas proviene del respaldo para productos nuevos, cuya precisión en el mes 34 no puede verificarse.
5. **Segmento no validado:** los productos sin ventas en los 12 meses previos (alrededor del 1.7 % de test) no forman parte del universo de validación principal.

## Bibliografía
- Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis, 120*, 70–83. https://doi.org/10.1016/j.csda.2017.11.003
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Hyndman, R. J., & Athanasopoulos, G. (s. f.). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21. https://doi.org/10.1145/2382577.2382579
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*. https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. *International Journal of Forecasting, 37*(4), 1632–1653. https://doi.org/10.1016/j.ijforecast.2021.03.004
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

## Uso de inteligencia artificial

De acuerdo con las instrucciones del curso, en el desarrollo de ambos proyectos se utilizó **Claude Code** dentro de VS Code.
