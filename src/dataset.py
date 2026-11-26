"""Carga y limpieza reproducible de los datos de Kaggle.

Reproduce exactamente las decisiones de limpieza aprobadas y conciliadas en el EDA de la fase 1
(notebooks/01_exploratory_data_analysis.ipynb, sección 4):

    4. Excluir los duplicados exactos (se conserva la primera aparición).
    6. Imputar el único precio negativo con la mediana de precios válidos del mismo
       producto, tienda y mes (1,874), conservando la cantidad.
    8. Conservar las devoluciones (item_cnt_day < 0) en las ventas netas.
    9. Unificar las tiendas duplicadas 0→57, 1→58 y 11→10, conservando shop_id_original.

Los CSV de data/raw/ solo se leen; toda transformación ocurre en memoria.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

ARCHIVOS = {
    "sales_train": "sales_train.csv",
    "items": "items.csv",
    "item_categories": "item_categories.csv",
    "shops": "shops.csv",
    "test": "test.csv",
}

COLUMNAS_VENTAS = ["date", "date_block_num", "shop_id", "item_id", "item_price", "item_cnt_day"]

# ID original -> ID unificado (el presente en test.csv); decisión 9 del EDA
MAPA_TIENDAS = {0: 57, 1: 58, 11: 10}

# Valores conciliados en el EDA de la fase 1 (sección 4, decisiones 4, 6, 8 y 9)
PRECIO_IMPUTADO_EDA = 1874.0
TOTALES_RAW_EDA = {"registros": 2_935_849, "unidades_netas": 3_648_206.0, "ingresos": 3_398_926_344.57}
TOTALES_LIMPIOS_EDA = {
    "registros": 2_935_843,
    "unidades_netas": 3_648_200.0,
    "registros_devolucion": 7_356,
    "unidades_devueltas": -7_541.0,
    "ingresos": 3_398_923_575.57,
    "registros_precio_<=_0": 0,
    "duplicados_exactos": 0,
    "tiendas": 57,
}
REGISTROS_REASIGNADOS_EDA = 16_034


def cargar_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Lee los cinco CSV obligatorios sin modificarlos."""
    return {nombre: pd.read_csv(Path(raw_dir) / archivo) for nombre, archivo in ARCHIVOS.items()}


def totales(df: pd.DataFrame) -> dict:
    """Indicadores de control usados en el EDA para conciliar antes y después de la limpieza."""
    return {
        "registros": len(df),
        "unidades_netas": float(df["item_cnt_day"].sum()),
        "registros_devolucion": int((df["item_cnt_day"] < 0).sum()),
        "unidades_devueltas": float(df.loc[df["item_cnt_day"] < 0, "item_cnt_day"].sum()),
        "ingresos": float((df["item_price"] * df["item_cnt_day"]).sum()),
        "registros_precio_<=_0": int((df["item_price"] <= 0).sum()),
        "duplicados_exactos": int(df.duplicated(subset=COLUMNAS_VENTAS).sum()),
        "tiendas": int(df["shop_id"].nunique()),
    }


def limpiar_ventas(sales_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica las decisiones 4, 6, 8 y 9 del EDA sobre una copia de sales_train.

    Devuelve (sales_clean, registro_limpieza). sales_clean conserva el índice original de cada
    fila, la columna shop_id_original y la bandera precio_imputado.
    """
    sales = sales_raw.copy()
    sales["date"] = pd.to_datetime(sales["date"], format="%d.%m.%Y")
    registro = []

    # Decisión 4: duplicados exactos
    copias = sales.duplicated(subset=COLUMNAS_VENTAS, keep="first")
    excluidas = sales[copias]
    registro.append(
        {
            "decision": "4. Excluir duplicados exactos",
            "indices_original": excluidas.index.tolist(),
            "registros_afectados": len(excluidas),
            "delta_registros": -len(excluidas),
            "delta_unidades": -float(excluidas["item_cnt_day"].sum()),
            "delta_ingresos": -float((excluidas["item_price"] * excluidas["item_cnt_day"]).sum()),
        }
    )
    sales = sales[~copias].copy()

    # Decisión 6: precio negativo
    sales["precio_imputado"] = False
    indices_neg = sales.index[sales["item_price"] < 0]
    assert len(indices_neg) == 1, f"Se esperaba un precio negativo; hay {len(indices_neg)}"
    idx = indices_neg[0]
    fila = sales.loc[idx]
    grupo = sales[
        (sales["item_id"] == fila["item_id"])
        & (sales["shop_id"] == fila["shop_id"])
        & (sales["date_block_num"] == fila["date_block_num"])
        & (sales["item_price"] > 0)
    ]
    mediana = float(grupo["item_price"].median())
    assert mediana == PRECIO_IMPUTADO_EDA, f"La mediana ({mediana}) no coincide con la del EDA"
    precio_anterior = float(fila["item_price"])
    sales.loc[idx, "item_price"] = mediana
    sales.loc[idx, "precio_imputado"] = True
    registro.append(
        {
            "decision": "6. Imputar precio negativo (mediana producto-tienda-mes)",
            "indices_original": [idx],
            "registros_afectados": 1,
            "delta_registros": 0,
            "delta_unidades": 0.0,
            "delta_ingresos": (mediana - precio_anterior) * float(fila["item_cnt_day"]),
        }
    )

    # Decisión 8: las devoluciones se conservan (no hay transformación)
    registro.append(
        {
            "decision": "8. Conservar devoluciones",
            "indices_original": [],
            "registros_afectados": 0,
            "delta_registros": 0,
            "delta_unidades": 0.0,
            "delta_ingresos": 0.0,
        }
    )

    # Decisión 9: unificación de tiendas
    sales["shop_id_original"] = sales["shop_id"]
    sales["shop_id"] = sales["shop_id"].replace(MAPA_TIENDAS)
    reasignados = int((sales["shop_id"] != sales["shop_id_original"]).sum())
    registro.append(
        {
            "decision": "9. Unificar tiendas 0→57, 1→58, 11→10",
            "indices_original": [],
            "registros_afectados": reasignados,
            "delta_registros": 0,
            "delta_unidades": 0.0,
            "delta_ingresos": 0.0,
        }
    )

    return sales, pd.DataFrame(registro)


def verificar_conciliacion(sales_raw: pd.DataFrame, sales_clean: pd.DataFrame, registro: pd.DataFrame) -> pd.DataFrame:
    """Compara los totales con los conciliados en el EDA y falla si alguno no coincide."""
    antes, despues = totales(sales_raw), totales(sales_clean)
    for clave, esperado in TOTALES_RAW_EDA.items():
        assert np.isclose(antes[clave], esperado, rtol=0, atol=0.01), f"Raw {clave}: {antes[clave]} != {esperado}"
    for clave, esperado in TOTALES_LIMPIOS_EDA.items():
        assert np.isclose(despues[clave], esperado, rtol=0, atol=0.01), f"Limpio {clave}: {despues[clave]} != {esperado}"
    reasignados = int(registro.loc[registro["decision"].str.startswith("9."), "registros_afectados"].iloc[0])
    assert reasignados == REGISTROS_REASIGNADOS_EDA, f"Reasignados {reasignados} != {REGISTROS_REASIGNADOS_EDA}"
    assert not set(MAPA_TIENDAS) & set(sales_clean["shop_id"]), "Quedan IDs de tienda sin unificar"

    tabla = pd.DataFrame({"raw": antes, "limpio": despues})
    tabla["esperado_EDA"] = pd.Series(TOTALES_LIMPIOS_EDA)
    tabla["coincide"] = np.isclose(tabla["limpio"], tabla["esperado_EDA"], rtol=0, atol=0.01)
    return tabla


def optimizar_tipos(sales_clean: pd.DataFrame) -> pd.DataFrame:
    """Reduce la memoria de las columnas enteras sin perder información.

    item_price e item_cnt_day se mantienen en float64 para conservar la precisión de los ingresos.
    """
    out = sales_clean.copy()
    for col, tipo in {"date_block_num": "int8", "shop_id": "int8", "shop_id_original": "int8", "item_id": "int16"}.items():
        assert out[col].between(np.iinfo(tipo).min, np.iinfo(tipo).max).all(), f"{col} no cabe en {tipo}"
        out[col] = out[col].astype(tipo)
    return out


def cargar_datos_limpios(raw_dir: Path = RAW_DIR, verificar: bool = True) -> dict:
    """Punto de entrada para los notebooks de la fase 2.

    Devuelve un diccionario con sales_clean (tipos optimizados), los catálogos, test sin modificar,
    el registro de limpieza y la tabla de conciliación con el EDA.
    """
    raw = cargar_raw(raw_dir)
    sales_clean, registro = limpiar_ventas(raw["sales_train"])
    conciliacion = verificar_conciliacion(raw["sales_train"], sales_clean, registro) if verificar else None
    return {
        "sales_clean": optimizar_tipos(sales_clean),
        "items": raw["items"],
        "item_categories": raw["item_categories"],
        "shops": raw["shops"],
        "test": raw["test"],
        "registro_limpieza": registro,
        "conciliacion": conciliacion,
    }
