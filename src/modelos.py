"""Estimadores para el pipeline completo de la fase 2 (notebook 04).

Las clases viven en este módulo para que models/full_pipeline.pkl pueda deserializarse desde cualquier
notebook o proceso (pickle guarda la ruta `src.modelos.<Clase>`).
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from src.features import CLIP_OBJETIVO

COLUMNA_PRODUCTO_NUEVO = "recencia_faltante__missingindicator_meses_desde_primera_venta_item"
COLUMNA_RESPALDO = "sin_cambio__respaldo_lanzamiento"


class ModeloConRespaldo(BaseEstimator, RegressorMixin):
    """Paso final del pipeline: un regresor con respaldo para productos nuevos y recorte a [0, 20].

    - Entrena el `estimador` con la matriz de características del preprocesamiento.
    - Al predecir, en las filas cuyo producto no tiene ninguna venta anterior al mes (indicador de producto
      nuevo = 1) sustituye la predicción del modelo por el respaldo de lanzamiento, calculado por el
      preprocesamiento solo con meses anteriores. El modelo no ve productos nuevos durante el entrenamiento
      porque la grilla sin fuga no los contiene.
    - Recorta toda predicción a [0, 20], el mismo intervalo de la variable objetivo.

    El estimador recibe matrices numpy float32 (sin nombres de columnas), lo que evita copias en memoria y
    que algunas librerías rechacen caracteres especiales de los nombres de las columnas one-hot.
    """

    def __init__(self, estimador, usar_respaldo=True, columna_producto_nuevo=COLUMNA_PRODUCTO_NUEVO,
                 columna_respaldo=COLUMNA_RESPALDO, recorte=CLIP_OBJETIVO):
        self.estimador = estimador
        self.usar_respaldo = usar_respaldo
        self.columna_producto_nuevo = columna_producto_nuevo
        self.columna_respaldo = columna_respaldo
        self.recorte = recorte

    def fit(self, X, y):
        if not hasattr(X, "columns"):
            raise TypeError("ModeloConRespaldo requiere un DataFrame con los nombres de columnas del preprocesamiento")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        columnas = list(X.columns)
        self.indice_producto_nuevo_ = columnas.index(self.columna_producto_nuevo)
        self.indice_respaldo_ = columnas.index(self.columna_respaldo)
        self.estimador_ = clone(self.estimador).fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32))
        return self

    def _matriz(self, X) -> np.ndarray:
        check_is_fitted(self, "estimador_")
        if hasattr(X, "columns") and list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Las columnas no coinciden con las del entrenamiento")
        return np.asarray(X, dtype=np.float32)

    def predecir_modelo(self, X) -> np.ndarray:
        """Predicción del estimador, recortada, sin aplicar el respaldo."""
        return np.clip(self.estimador_.predict(self._matriz(X)), *self.recorte)

    def predict(self, X) -> np.ndarray:
        matriz = self._matriz(X)
        pred = self.estimador_.predict(matriz).astype(np.float64)
        if self.usar_respaldo:
            nuevo = matriz[:, self.indice_producto_nuevo_] == 1
            pred = np.where(nuevo, matriz[:, self.indice_respaldo_], pred)
        return np.clip(pred, *self.recorte)
