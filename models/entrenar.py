"""Entrena y evalúa una RNN para recomendar zonas de emprendimiento."""

import json
import random
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


DIRECTORIO = Path(__file__).resolve().parent
RUTA_EXCEL = DIRECTORIO / "Dataset_RNN_Negocios_UMSS.xlsx"
if not RUTA_EXCEL.exists():
    RUTA_EXCEL = DIRECTORIO / "data" / "Dataset_RNN_Negocios_UMSS.xlsx"

RUTA_MODELO = DIRECTORIO / "modelo_rnn.keras"
RUTA_NORMALIZACION = DIRECTORIO / "normalizacion.json"
RUTA_GRAFICA = DIRECTORIO / "curva_entrenamiento.png"

SEMILLA = 42
PASOS = 4
CARACTERISTICAS_NUMERICAS = (
    "peatones_15min",
    "peat_pct_dia",
    "dist_parada_m",
    "dist_campus_m",
    "competidores_100m_calc",
    "negocios_100m_calc",
)
TIPOS_GRUPO = (
    "Fotocopias / Impresiones",
    "Comida",
    "Bebidas / Café",
    "Librería / Papelería",
    "Salud",
    "Tecnología",
    "Tienda",
    "Ropa / Accesorios",
    "Servicios",
    "Otro",
)


def cargar_secuencias(ruta):
    """Lee la hoja temporal y agrupa cada negocio en sus cuatro pasos."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el Excel: {ruta}. Colócalo junto a entrenar.py "
            "o dentro de la carpeta data."
        )

    libro = load_workbook(ruta, data_only=True, read_only=True)
    try:
        if "Secuencias_RNN" not in libro.sheetnames:
            raise ValueError("El Excel no contiene la hoja 'Secuencias_RNN'.")
        hoja = libro["Secuencias_RNN"]
        filas = hoja.iter_rows(values_only=True)
        encabezados = next(filas, None)
        if not encabezados:
            raise ValueError("La hoja 'Secuencias_RNN' está vacía.")
        columnas = {nombre: indice for indice, nombre in enumerate(encabezados)}
        requeridas = (
            "id_negocio",
            "zona_id",
            "tipo_grupo",
            "paso",
            "buena_zona",
            *CARACTERISTICAS_NUMERICAS,
        )
        faltantes = [nombre for nombre in requeridas if nombre not in columnas]
        if faltantes:
            raise ValueError(
                "Faltan columnas requeridas en 'Secuencias_RNN': "
                + ", ".join(faltantes)
            )

        grupos = {}
        for numero_fila, fila in enumerate(filas, start=2):
            identificador = fila[columnas["id_negocio"]]
            if identificador is None:
                continue
            tipo = fila[columnas["tipo_grupo"]]
            zona = fila[columnas["zona_id"]]
            if tipo not in TIPOS_GRUPO:
                raise ValueError(
                    f"Tipo de negocio no reconocido en la fila {numero_fila}: {tipo!r}."
                )
            paso = int(fila[columnas["paso"]])
            if paso < 1 or paso > PASOS:
                raise ValueError(
                    f"Paso inválido en la fila {numero_fila}: se esperaba 1 a {PASOS}."
                )

            valores = []
            for nombre in CARACTERISTICAS_NUMERICAS:
                valor = fila[columnas[nombre]]
                if valor is None:
                    raise ValueError(
                        f"Falta '{nombre}' en la fila {numero_fila} del Excel."
                    )
                valores.append(float(valor))
            etiqueta = int(fila[columnas["buena_zona"]])
            if etiqueta not in (0, 1):
                raise ValueError(
                    f"La etiqueta buena_zona debe ser 0 o 1 (fila {numero_fila})."
                )

            grupo = grupos.setdefault(
                identificador,
                {"zona": zona, "tipo": tipo, "etiqueta": etiqueta, "pasos": {}},
            )
            if (
                grupo["zona"] != zona
                or grupo["tipo"] != tipo
                or grupo["etiqueta"] != etiqueta
            ):
                raise ValueError(
                    f"Los datos del negocio {identificador!r} no son consistentes."
                )
            if paso in grupo["pasos"]:
                raise ValueError(
                    f"El negocio {identificador!r} repite el paso {paso}."
                )
            grupo["pasos"][paso] = valores
    finally:
        libro.close()

    if not grupos:
        raise ValueError("No hay secuencias de negocios para entrenar.")

    secuencias, tipos, etiquetas, zonas = [], [], [], []
    for identificador, grupo in grupos.items():
        if set(grupo["pasos"]) != set(range(1, PASOS + 1)):
            raise ValueError(
                f"El negocio {identificador!r} no tiene exactamente cuatro pasos."
            )
        secuencias.append([grupo["pasos"][paso] for paso in range(1, PASOS + 1)])
        tipos.append(TIPOS_GRUPO.index(grupo["tipo"]))
        etiquetas.append(grupo["etiqueta"])
        zonas.append(str(grupo["zona"]))

    x_numerico = np.asarray(secuencias, dtype=np.float32)
    y = np.asarray(etiquetas, dtype=np.float32)
    grupos_zona = np.asarray(zonas)
    if not np.isfinite(x_numerico).all():
        raise ValueError("El Excel contiene valores numéricos no válidos.")
    if np.unique(y).size != 2:
        raise ValueError("Se necesitan ejemplos de ambas clases (0 y 1) para entrenar.")
    return x_numerico, np.asarray(tipos, dtype=np.int64), y, grupos_zona


def agregar_tipo_one_hot(x_numerico, indices_tipo):
    """Añade el tipo de emprendimiento en cada paso temporal."""
    one_hot = np.eye(len(TIPOS_GRUPO), dtype=np.float32)[indices_tipo]
    one_hot = np.repeat(one_hot[:, np.newaxis, :], PASOS, axis=1)
    return np.concatenate((x_numerico, one_hot), axis=2)


def normalizar_con_entrenamiento(x_numerico, indices, media=None, desviacion=None):
    """Calcula estadísticas solo con los índices de entrenamiento, si se omiten."""
    if media is None or desviacion is None:
        datos_entrenamiento = x_numerico[indices].reshape(-1, len(CARACTERISTICAS_NUMERICAS))
        media = np.mean(datos_entrenamiento, axis=0)
        desviacion = np.std(datos_entrenamiento, axis=0)
        desviacion = np.where(desviacion == 0, 1.0, desviacion)
    normalizado = (x_numerico - media) / desviacion
    return normalizado.astype(np.float32), media, desviacion


def crear_pliegues_por_zona(zonas, numero_pliegues, semilla):
    """Reparte zonas completas entre pliegues sin solapar train y validación."""
    zonas_unicas = np.unique(zonas)
    if len(zonas_unicas) < 2:
        raise ValueError("Se requieren al menos dos zonas para la validación agrupada.")
    cantidad = min(numero_pliegues, len(zonas_unicas))
    generador = np.random.default_rng(semilla)
    zonas_aleatorias = generador.permutation(zonas_unicas)
    pliegues = []
    indices = np.arange(len(zonas))
    for zonas_validacion in np.array_split(zonas_aleatorias, cantidad):
        mascara_validacion = np.isin(zonas, zonas_validacion)
        train = indices[~mascara_validacion]
        validacion = indices[mascara_validacion]
        if not len(train) or not len(validacion):
            raise ValueError("No fue posible construir los pliegues por zona.")
        pliegues.append((train, validacion))
    return pliegues


def pesos_de_clase(y):
    """Devuelve pesos balanceados cuando hay observaciones de ambas clases."""
    clases, cantidades = np.unique(y, return_counts=True)
    if len(clases) < 2 or cantidades[0] == cantidades[1]:
        return None
    total = len(y)
    return {
        int(clase): float(total / (len(clases) * cantidad))
        for clase, cantidad in zip(clases, cantidades)
    }


def construir_modelo(tf, forma_entrada):
    """Crea la arquitectura recurrente solicitada."""
    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=forma_entrada),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def calcular_metricas(y_real, y_predicho):
    """Calcula métricas binarias y una matriz con filas/columnas 0, 1."""
    matriz = np.bincount(
        y_real.astype(np.int64) * 2 + y_predicho.astype(np.int64),
        minlength=4,
    ).reshape(2, 2)
    verdaderos_negativos, falsos_positivos = matriz[0]
    falsos_negativos, verdaderos_positivos = matriz[1]
    total = max(int(np.sum(matriz)), 1)
    precision = verdaderos_positivos / max(verdaderos_positivos + falsos_positivos, 1)
    recall = verdaderos_positivos / max(verdaderos_positivos + falsos_negativos, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    exactitud = (verdaderos_negativos + verdaderos_positivos) / total
    return {
        "exactitud": float(exactitud),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "matriz_confusion": matriz,
    }


def evaluar_validacion_cruzada(tf, x_numerico, tipos, y, zonas):
    """Genera predicciones fuera de pliegue respetando la separación por zona."""
    predicciones = np.full(len(y), np.nan, dtype=np.float32)
    mejores_epocas = []
    pliegues = crear_pliegues_por_zona(zonas, numero_pliegues=5, semilla=SEMILLA)
    for numero, (train, validacion) in enumerate(pliegues, start=1):
        tf.keras.utils.set_random_seed(SEMILLA + numero)
        x_norm, _, _ = normalizar_con_entrenamiento(x_numerico, train)
        x = agregar_tipo_one_hot(x_norm, tipos)
        modelo = construir_modelo(tf, x.shape[1:])
        parada_temprana = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
        )
        historial = modelo.fit(
            x[train],
            y[train],
            validation_data=(x[validacion], y[validacion]),
            epochs=120,
            batch_size=16,
            class_weight=pesos_de_clase(y[train]),
            callbacks=[parada_temprana],
            verbose=0,
        )
        predicciones[validacion] = modelo.predict(x[validacion], verbose=0).ravel()
        mejores_epocas.append(int(np.argmin(historial.history["val_loss"]) + 1))
        print(
            f"Pliegue {numero}/{len(pliegues)}: "
            f"{len(train)} negocios para entrenar, "
            f"{len(validacion)} para validar."
        )

    if not np.isfinite(predicciones).all():
        raise RuntimeError("La validación cruzada no generó todas las predicciones.")
    predicciones_binarias = (predicciones >= 0.5).astype(np.int64)
    return calcular_metricas(y.astype(np.int64), predicciones_binarias), mejores_epocas


def guardar_grafica(historial, ruta):
    """Guarda y muestra las curvas de pérdida y exactitud."""
    import matplotlib.pyplot as plt

    figura, ejes = plt.subplots(1, 2, figsize=(11, 4))
    ejes[0].plot(historial.history["loss"], color="#c0392b", label="Entrenamiento")
    ejes[0].set_title("Pérdida")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Binary cross-entropy")
    ejes[0].legend()

    ejes[1].plot(
        historial.history["accuracy"], color="#2471a3", label="Entrenamiento"
    )
    ejes[1].set_title("Exactitud")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Exactitud")
    ejes[1].legend()

    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.show()
    plt.close(figura)


def entrenar():
    """Ejecuta CV agrupada y entrena el modelo final con todos los negocios."""
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "No se encontró TensorFlow. Instala las dependencias con "
            "'pip install -r requirements.txt'."
        ) from error

    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)

    x_numerico, tipos, y, zonas = cargar_secuencias(RUTA_EXCEL)
    print(
        f"Datos listos: X numérico {x_numerico.shape}; "
        f"y {y.shape}; {len(np.unique(zonas))} zonas."
    )

    metricas, mejores_epocas = evaluar_validacion_cruzada(
        tf, x_numerico, tipos, y, zonas
    )
    print("\nResultados de validación cruzada agrupada por zona:")
    for nombre in ("exactitud", "precision", "recall", "f1"):
        print(f"  {nombre.capitalize()}: {metricas[nombre]:.3f}")
    print("  Matriz de confusión [filas=real, columnas=predicción; orden 0, 1]:")
    print(metricas["matriz_confusion"])

    indices = np.arange(len(y))
    x_norm, media, desviacion = normalizar_con_entrenamiento(
        x_numerico, indices
    )
    x_final = agregar_tipo_one_hot(x_norm, tipos)
    tf.keras.utils.set_random_seed(SEMILLA)
    modelo_final = construir_modelo(tf, x_final.shape[1:])
    parada_temprana = tf.keras.callbacks.EarlyStopping(
        monitor="loss",
        patience=12,
        restore_best_weights=True,
    )
    epocas_finales = max(1, int(np.median(mejores_epocas)))
    historial = modelo_final.fit(
        x_final,
        y,
        epochs=epocas_finales,
        batch_size=16,
        class_weight=pesos_de_clase(y),
        callbacks=[parada_temprana],
        verbose=1,
        shuffle=True,
    )

    modelo_final.save(RUTA_MODELO)
    parametros = {
        "caracteristicas_numericas": list(CARACTERISTICAS_NUMERICAS),
        "categorias_tipo_grupo": list(TIPOS_GRUPO),
        "media": media.tolist(),
        "desviacion": desviacion.tolist(),
        "pasos": PASOS,
    }
    RUTA_NORMALIZACION.write_text(
        json.dumps(parametros, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    guardar_grafica(historial, RUTA_GRAFICA)
    print(f"\nModelo guardado en: {RUTA_MODELO}")
    print(f"Parámetros guardados en: {RUTA_NORMALIZACION}")
    print(f"Gráfica guardada en: {RUTA_GRAFICA}")


if __name__ == "__main__":
    try:
        entrenar()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
