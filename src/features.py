"""Transformadores personalizados compatibles con scikit-learn para la fase 2.

Las clases viven en este módulo (y no dentro de un notebook) para que los pipelines serializados
con joblib/pickle puedan deserializarse desde cualquier notebook o proceso: pickle guarda la ruta
`src.features.<Clase>` y la importa al cargar el archivo.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class Mapper(BaseEstimator, TransformerMixin):
    """Equivalente al operador Mapper visto en clase: reemplaza valores según un diccionario.

    Parámetros
    ----------
    variables : list[str]
        Columnas a las que se aplica el mapeo.
    mappings : dict
        Puede ser un único diccionario {valor: nuevo_valor} aplicado a todas las variables, o un
        diccionario por variable {variable: {valor: nuevo_valor}}.
    default : object, default=np.nan
        Valor para las categorías que no aparecen en el mapeo. Con np.nan, un imputador posterior
        del pipeline puede tratarlas; con None se conserva el valor original.

    El mapeo es fijo (no se aprende de los datos), por lo que `fit` no puede introducir fuga de
    información; solo valida que las columnas existan.
    """

    def __init__(self, variables, mappings, default=np.nan):
        self.variables = variables
        self.mappings = mappings
        self.default = default

    def _mapeo_de(self, variable):
        por_variable = isinstance(self.mappings, dict) and all(
            v in self.mappings and isinstance(self.mappings[v], dict) for v in self.variables
        )
        return self.mappings[variable] if por_variable else self.mappings

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Mapper requiere un pandas.DataFrame")
        faltantes = set(self.variables) - set(X.columns)
        if faltantes:
            raise ValueError(f"Columnas inexistentes: {sorted(faltantes)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = X.copy()
        for variable in self.variables:
            mapeo = self._mapeo_de(variable)
            mapeado = X[variable].map(mapeo)
            sin_mapeo = ~X[variable].isin(list(mapeo.keys()))
            if self.default is None:
                mapeado = mapeado.where(~sin_mapeo, X[variable])
            else:
                mapeado = mapeado.where(~sin_mapeo, self.default)
            X[variable] = mapeado
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_


# --------------------------------------------------------------------------------------------
# Construcción mensual sin fuga de información
#
# Regla común: las variables de una fila del mes m solo consultan meses estrictamente
# anteriores (m - k, k >= 1). El mes m solo se usa para la variable objetivo.
# --------------------------------------------------------------------------------------------

CLIP_OBJETIVO = (0.0, 20.0)


def clave(m, tienda, producto) -> np.ndarray:
    """Clave entera única (mes, tienda, producto) para búsquedas vectorizadas."""
    return (np.asarray(m, dtype=np.int64) * 100 + np.asarray(tienda, dtype=np.int64)) * 100_000 + np.asarray(
        producto, dtype=np.int64
    )


def ventas_mensuales(sales_clean: pd.DataFrame) -> pd.DataFrame:
    """Agrega item_cnt_day por mes, tienda y producto (ventas netas) y el precio medio del mes."""
    mensual = (
        sales_clean.groupby(["date_block_num", "shop_id", "item_id"], observed=True)
        .agg(item_cnt_month=("item_cnt_day", "sum"), precio_medio=("item_price", "mean"))
        .reset_index()
    )
    return mensual.astype(
        {"date_block_num": "int8", "shop_id": "int8", "item_id": "int16", "item_cnt_month": "float32",
         "precio_medio": "float32"}
    )


def universo_mes(mensual: pd.DataFrame, m: int, ventana: int) -> tuple[np.ndarray, np.ndarray]:
    """Tiendas con ventas en m-1 y productos con ventas en [m-ventana, m-1].

    No consulta el mes m: el universo de pares es el que se conocería al inicio del mes.
    """
    previo = mensual[mensual["date_block_num"] == m - 1]
    ventana_df = mensual[mensual["date_block_num"].between(m - ventana, m - 1)]
    return np.sort(previo["shop_id"].unique()), np.sort(ventana_df["item_id"].unique())


def grilla_mes(mensual: pd.DataFrame, m: int, ventana: int) -> pd.DataFrame:
    """Producto cartesiano tiendas x productos del universo del mes m (sin mirar el mes m)."""
    tiendas, productos = universo_mes(mensual, m, ventana)
    return pd.DataFrame(
        {
            "date_block_num": np.full(len(tiendas) * len(productos), m, dtype="int8"),
            "shop_id": np.repeat(tiendas, len(productos)).astype("int8"),
            "item_id": np.tile(productos, len(tiendas)).astype("int16"),
        }
    )


def _indice(mensual: pd.DataFrame, valores) -> pd.Series:
    return pd.Series(np.asarray(valores), index=clave(mensual["date_block_num"], mensual["shop_id"], mensual["item_id"]))


def agregar_objetivo(filas: pd.DataFrame, mensual: pd.DataFrame) -> pd.DataFrame:
    """item_cnt_month real del mes de la fila (0 si el par no tuvo registros) y su versión recortada."""
    filas = filas.copy()
    real = _indice(mensual, mensual["item_cnt_month"]).reindex(
        clave(filas["date_block_num"], filas["shop_id"], filas["item_id"])).to_numpy()
    filas["item_cnt_month_original"] = np.nan_to_num(real, nan=0.0).astype("float32")
    filas["item_cnt_month"] = filas["item_cnt_month_original"].clip(*CLIP_OBJETIVO).astype("float32")
    return filas


def agregar_lags(filas: pd.DataFrame, mensual: pd.DataFrame, lags) -> pd.DataFrame:
    """Lags del par con ventas netas recortadas a [0, 20].

    - Mes m-k dentro del histórico y sin registros del par: 0 (mes sin ventas).
    - Mes m-k anterior al inicio del histórico (m-k < 0): NaN (sin historial disponible).
    """
    filas = filas.copy()
    m = filas["date_block_num"].to_numpy(dtype=np.int64)
    serie = _indice(mensual, mensual["item_cnt_month"].clip(*CLIP_OBJETIVO))
    for k in lags:
        assert k >= 1, "Un lag debe ser >= 1 para no usar el mes que se predice"
        valor = serie.reindex(clave(m - k, filas["shop_id"], filas["item_id"])).to_numpy()
        valor = np.where(np.isnan(valor), 0.0, valor)
        filas[f"lag_{k}"] = np.where(m - k < 0, np.nan, valor).astype("float32")
    return filas


def agregar_contexto(filas: pd.DataFrame, mensual: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Variables históricas agregadas (exógenas de tienda, producto y categoría), todas con meses < m.

    - item_lag1_total / tienda_lag1_total: unidades del producto (todas las tiendas) y de la tienda
      (todos los productos) en m-1.
    - categoria_lag1_media: unidades medias por par vendido de la categoría en m-1.
    - meses_desde_primera_venta_item: antigüedad del producto (NaN si nunca se vendió antes de m).
    - meses_desde_ultima_venta_par: recencia del par (NaN si el par nunca se vendió antes de m).
    - precio_item_ultimo: último precio medio conocido del producto antes de m (NaN si no hay).
    """
    filas = filas.copy()
    filas["_orden"] = np.arange(len(filas))
    m = filas["date_block_num"].astype("int16")
    cat = items.set_index("item_id")["item_category_id"]
    filas["item_category_id"] = filas["item_id"].map(cat).astype("int16")

    rec = mensual.assign(item_cnt_month=mensual["item_cnt_month"].clip(*CLIP_OBJETIVO),
                         item_category_id=mensual["item_id"].map(cat))
    por_item = rec.groupby(["date_block_num", "item_id"])["item_cnt_month"].sum()
    por_tienda = rec.groupby(["date_block_num", "shop_id"])["item_cnt_month"].sum()
    por_cat = rec.groupby(["date_block_num", "item_category_id"])["item_cnt_month"].mean()
    filas["item_lag1_total"] = por_item.reindex(pd.MultiIndex.from_arrays([m - 1, filas["item_id"]])).fillna(0).to_numpy()
    filas["tienda_lag1_total"] = por_tienda.reindex(pd.MultiIndex.from_arrays([m - 1, filas["shop_id"]])).fillna(0).to_numpy()
    filas["categoria_lag1_media"] = por_cat.reindex(
        pd.MultiIndex.from_arrays([m - 1, filas["item_category_id"]])).fillna(0).to_numpy()
    sin_previo = (m - 1 < 0).to_numpy()
    for c in ("item_lag1_total", "tienda_lag1_total", "categoria_lag1_media"):
        filas[c] = np.where(sin_previo, np.nan, filas[c]).astype("float32")

    primera = mensual.groupby("item_id")["date_block_num"].min()
    p = filas["item_id"].map(primera).to_numpy(dtype=float)
    filas["meses_desde_primera_venta_item"] = np.where(p < m, m - p, np.nan).astype("float32")

    # Recencia del par y último precio del producto: merge_asof estrictamente anterior (m' < m)
    filas_ord = filas.sort_values("date_block_num")
    pares = mensual[["date_block_num", "shop_id", "item_id"]].rename(columns={"date_block_num": "mes_venta"})
    pares = pares.sort_values("mes_venta")
    filas_ord = pd.merge_asof(filas_ord, pares.astype({"mes_venta": "int8"}), left_on="date_block_num",
                              right_on="mes_venta", by=["shop_id", "item_id"], allow_exact_matches=False)
    precios = (mensual.groupby(["date_block_num", "item_id"])["precio_medio"].mean().reset_index()
               .rename(columns={"date_block_num": "mes_precio", "precio_medio": "precio_item_ultimo"})
               .sort_values("mes_precio").astype({"mes_precio": "int8"}))
    filas_ord = pd.merge_asof(filas_ord, precios, left_on="date_block_num", right_on="mes_precio", by="item_id",
                              allow_exact_matches=False)
    filas_ord["meses_desde_ultima_venta_par"] = (filas_ord["date_block_num"] - filas_ord["mes_venta"]).astype("float32")
    filas_ord["precio_item_ultimo"] = filas_ord["precio_item_ultimo"].astype("float32")
    filas = filas_ord.drop(columns=["mes_venta", "mes_precio"]).sort_values("_orden").drop(columns="_orden")
    return filas.reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Transformadores del pipeline de preprocesamiento (notebook 03)
# --------------------------------------------------------------------------------------------

COLUMNAS_LLAVE = ["date_block_num", "shop_id", "item_id"]
NIVELES_RESPALDO = {1: "categoría", 2: "grupo de categoría", 3: "media global", 4: "sin lanzamientos previos (0)"}


def _grupo_categoria(item_categories: pd.DataFrame) -> pd.Series:
    nombres = item_categories.set_index("item_category_id")["item_category_name"]
    return nombres.str.split(" - ").str[0].str.strip()


def celdas_lanzamiento(mensual: pd.DataFrame, meses) -> pd.DataFrame:
    """Celdas de lanzamiento de cada mes m: tiendas con ventas en m-1 x productos vendidos por primera vez en m.

    Sirven para estimar (con meses anteriores) cuánto vende un producto nuevo; y = ventas recortadas a [0, 20].
    """
    primera = mensual.groupby("item_id")["date_block_num"].min()
    recortado = mensual.assign(y=mensual["item_cnt_month"].clip(*CLIP_OBJETIVO))
    y = _indice(recortado, recortado["y"])
    bloques = []
    for m in meses:
        nuevos = primera.index[primera.to_numpy() == m].to_numpy()
        tiendas = np.sort(mensual.loc[mensual["date_block_num"] == m - 1, "shop_id"].unique())
        if len(nuevos) == 0 or len(tiendas) == 0:
            continue
        g = pd.DataFrame({"date_block_num": m, "shop_id": np.repeat(tiendas, len(nuevos)),
                          "item_id": np.tile(nuevos, len(tiendas))})
        g["y"] = np.nan_to_num(y.reindex(clave(g["date_block_num"], g["shop_id"], g["item_id"])).to_numpy())
        bloques.append(g)
    if not bloques:
        return pd.DataFrame(columns=["date_block_num", "shop_id", "item_id", "y"])
    return pd.concat(bloques, ignore_index=True).astype(
        {"date_block_num": "int8", "shop_id": "int8", "item_id": "int16", "y": "float32"})


class ConstructorHistorico(BaseEstimator, TransformerMixin):
    """Construye las variables históricas de cada fila (mes, tienda, producto) sin fuga de información.

    Entrada: DataFrame con date_block_num, shop_id e item_id (filas de entrenamiento, validación o test).
    Salida: lags 1..12 del par, contexto histórico de tienda, producto y categoría, y el respaldo para
    productos nuevos. Toda variable de una fila del mes m usa solo meses < m.

    Parámetros
    ----------
    ventas_mensuales : DataFrame
        Ventas mensuales agregadas (src.features.ventas_mensuales). Es el único "estado" histórico que se
        guarda: no se almacena ninguna grilla. Que contenga meses >= m no afecta a las filas del mes m.
    items, item_categories : DataFrame
        Catálogos (categoría y grupo de categoría de cada producto).
    lags : tuple[int]
        Rezagos en meses calendario (m - k), k >= 1.
    """

    def __init__(self, ventas_mensuales, items, item_categories, lags=tuple(range(1, 13))):
        self.ventas_mensuales = ventas_mensuales
        self.items = items
        self.item_categories = item_categories
        self.lags = lags

    def fit(self, X, y=None):
        faltan = set(COLUMNAS_LLAVE) - set(X.columns)
        if faltan:
            raise ValueError(f"Faltan columnas llave: {sorted(faltan)}")
        if min(self.lags) < 1:
            raise ValueError("Todos los lags deben ser >= 1")
        self._preparar(self.ventas_mensuales)
        # Trazabilidad: meses de las filas con las que se ajustó el pipeline
        self.meses_ajuste_ = np.sort(X["date_block_num"].unique())
        return self

    def _preparar(self, mensual: pd.DataFrame) -> None:
        columnas = ["date_block_num", "shop_id", "item_id", "item_cnt_month", "precio_medio"]
        # Se reutiliza el mismo objeto cuando ya tiene el formato esperado: el .pkl no duplica el historial
        self.historial_ = mensual if list(mensual.columns) == columnas else mensual[columnas].copy()
        grupo = _grupo_categoria(self.item_categories)
        cat = self.items.set_index("item_id")["item_category_id"]
        # Estadísticas de lanzamiento por mes (agregadas; no se guardan las celdas)
        lanz = celdas_lanzamiento(self.historial_, range(1, int(self.historial_["date_block_num"].max()) + 1))
        lanz["item_category_id"] = lanz["item_id"].map(cat)
        lanz["grupo"] = lanz["item_category_id"].map(grupo)
        self.lanz_categoria_ = lanz.groupby(["date_block_num", "item_category_id"])["y"].agg(["sum", "count"])
        self.lanz_grupo_ = lanz.groupby(["date_block_num", "grupo"])["y"].agg(["sum", "count"])
        self.lanz_tienda_ = lanz.groupby(["date_block_num", "shop_id"])["y"].agg(["sum", "count"])
        self.lanz_global_ = lanz.groupby("date_block_num")["y"].agg(["sum", "count"])

    def con_historial(self, ventas_mensuales: pd.DataFrame) -> "ConstructorHistorico":
        """Copia ajustada con otro historial (para pruebas o para actualizar ventas), sin reajustar."""
        check_is_fitted(self, "historial_")
        nuevo = self.__class__(ventas_mensuales, self.items, self.item_categories, self.lags)
        nuevo._preparar(ventas_mensuales)
        nuevo.meses_ajuste_ = self.meses_ajuste_
        return nuevo

    @staticmethod
    def _acumulado_previo(tabla: pd.DataFrame, meses: np.ndarray, llaves) -> tuple[np.ndarray, np.ndarray]:
        """Suma y conteo de la tabla (mes, llave) para meses estrictamente anteriores a cada fila."""
        suma, cuenta = np.zeros(len(meses)), np.zeros(len(meses))
        for m in np.unique(meses):
            previo = tabla[tabla.index.get_level_values(0) < m]
            if llaves is None:
                s, c = previo["sum"].sum(), previo["count"].sum()
                suma[meses == m], cuenta[meses == m] = s, c
            else:
                agregado = previo.groupby(level=1).sum()
                sel = meses == m
                suma[sel] = agregado["sum"].reindex(llaves[sel]).fillna(0).to_numpy()
                cuenta[sel] = agregado["count"].reindex(llaves[sel]).fillna(0).to_numpy()
        return suma, cuenta

    def _respaldo(self, filas: pd.DataFrame) -> pd.DataFrame:
        """Respaldo para productos nuevos: media de lanzamientos previos de la categoría × índice de tienda.

        Jerarquía cuando no hay historial: categoría -> grupo de categoría -> media global -> 0.
        """
        meses = filas["date_block_num"].to_numpy()
        grupo = filas["item_category_id"].map(_grupo_categoria(self.item_categories)).to_numpy()
        s_cat, c_cat = self._acumulado_previo(self.lanz_categoria_, meses, filas["item_category_id"].to_numpy())
        s_gru, c_gru = self._acumulado_previo(self.lanz_grupo_, meses, grupo)
        s_tie, c_tie = self._acumulado_previo(self.lanz_tienda_, meses, filas["shop_id"].to_numpy())
        s_glo, c_glo = self._acumulado_previo(self.lanz_global_, meses, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            media_glo = np.where(c_glo > 0, s_glo / c_glo, np.nan)
            base = np.select([c_cat > 0, c_gru > 0, c_glo > 0],
                             [s_cat / np.maximum(c_cat, 1), s_gru / np.maximum(c_gru, 1), media_glo], default=0.0)
            nivel = np.select([c_cat > 0, c_gru > 0, c_glo > 0], [1, 2, 3], default=4)
            indice = np.where((c_tie > 0) & (media_glo > 0), (s_tie / np.maximum(c_tie, 1)) / media_glo, 1.0)
        filas["respaldo_lanzamiento"] = (base * indice).astype("float32")
        filas["nivel_respaldo"] = nivel.astype("int8")
        return filas

    def transform(self, X):
        check_is_fitted(self, "historial_")
        filas = X[COLUMNAS_LLAVE].astype({"date_block_num": "int8", "shop_id": "int8", "item_id": "int16"})
        filas = filas.reset_index(drop=True)
        filas = agregar_contexto(agregar_lags(filas, self.historial_, self.lags), self.historial_, self.items)
        filas = self._respaldo(filas)
        filas.index = X.index
        return filas

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            COLUMNAS_LLAVE + [f"lag_{k}" for k in self.lags]
            + ["item_category_id", "item_lag1_total", "tienda_lag1_total", "categoria_lag1_media",
               "meses_desde_primera_venta_item", "precio_item_ultimo", "meses_desde_ultima_venta_par",
               "respaldo_lanzamiento", "nivel_respaldo"], dtype=object)


class AtributosEstaticos(BaseEstimator, TransformerMixin):
    """Agrega atributos que no dependen de las ventas: tienda, producto y calendario.

    - ciudad y tipo_tienda: primer token del nombre de la tienda (se normalizan después con Mapper).
    - grupo_categoria: texto anterior a " - " en el nombre de la categoría.
    - no_comercial: regla del EDA (8c).
    - mes_del_anio, dias_mes, fines_de_semana: calendario del mes (conocido de antemano).
    """

    def __init__(self, shops, items, item_categories):
        self.shops = shops
        self.items = items
        self.item_categories = item_categories

    def fit(self, X, y=None):
        token = self.shops.set_index("shop_id")["shop_name"].str.replace("!", "", regex=False).str.split().str[0]
        self.token_tienda_ = token
        categorias = self.item_categories.set_index("item_category_id")["item_category_name"]
        info = self.items.set_index("item_id")
        self.grupo_item_ = info["item_category_id"].map(_grupo_categoria(self.item_categories))
        self.no_comercial_item_ = (info["item_category_id"].map(categorias).isin({"Служебные", "Доставка товара"})
                                   | info["item_name"].str.startswith("Фирменный пакет")).astype("int8")
        return self

    @staticmethod
    def calendario(meses: np.ndarray) -> pd.DataFrame:
        fechas = [pd.Timestamp(2013 + int(b) // 12, int(b) % 12 + 1, 1) for b in meses]
        return pd.DataFrame({
            "mes_del_anio": [f.month for f in fechas],
            "dias_mes": [f.days_in_month for f in fechas],
            "fines_de_semana": [int(pd.date_range(f, periods=f.days_in_month, freq="D").day_of_week.isin([5, 6]).sum())
                                for f in fechas],
        }, index=meses)

    def transform(self, X):
        check_is_fitted(self, "token_tienda_")
        X = X.copy()
        X["ciudad"] = X["shop_id"].map(self.token_tienda_)
        X["tipo_tienda"] = X["ciudad"]
        X["grupo_categoria"] = X["item_id"].map(self.grupo_item_)
        X["no_comercial"] = X["item_id"].map(self.no_comercial_item_).fillna(0).astype("int8")
        cal = self.calendario(np.unique(X["date_block_num"].to_numpy()))
        for col in cal.columns:
            X[col] = X["date_block_num"].map(cal[col]).astype("int8")
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(input_features) + ["ciudad", "tipo_tienda", "grupo_categoria", "no_comercial",
                                                  "mes_del_anio", "dias_mes", "fines_de_semana"], dtype=object)


class Winsorizador(BaseEstimator, TransformerMixin):
    """Limita cada variable al cuantil superior aprendido en el entrenamiento (tratamiento de outliers)."""

    def __init__(self, cuantil_superior=0.999):
        self.cuantil_superior = cuantil_superior

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.limites_ = X.quantile(self.cuantil_superior).to_numpy()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "limites_")
        return pd.DataFrame(X).clip(upper=self.limites_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class ConvertirFloat32(BaseEstimator, TransformerMixin):
    """Convierte la salida a float32 para reducir a la mitad la memoria de la matriz de características."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(getattr(X, "columns", range(X.shape[1])), dtype=object)
        return self

    def transform(self, X):
        return X.astype("float32") if isinstance(X, pd.DataFrame) else np.asarray(X, dtype="float32")

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def log1p_no_negativo(X):
    """log(1 + x) sobre valores no negativos (conteos y precios)."""
    return np.log1p(np.clip(X, 0, None))
