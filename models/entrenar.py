"""Entrena y evalúa una RNN para recomendar zonas de emprendimiento."""

import json
import random
import time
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

PASOS = 4
SEMILLA_PARTICION = 2026
CONFIG = {
    "semilla": 42,
    "unidades": 32,
    "dropout": 0.3,
    "learning_rate": 0.001,
    "batch_size": 16,
    "epochs": 100,
    "patience": 10,
    "tipo_capa": "LSTM",
    "activation": "tanh",
    "recurrent_activation": "sigmoid",
    "normalizar": True,
    "umbral": 0.5,
    "dense_units": 16,
}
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


def construir_modelo(tf, forma_entrada, config=None):
    """Crea la arquitectura recurrente solicitada."""
    config = {**CONFIG, **(config or {})}
    tipo_capa = config["tipo_capa"]
    capas_recurrentes = {
        "SimpleRNN": tf.keras.layers.SimpleRNN,
        "GRU": tf.keras.layers.GRU,
        "LSTM": tf.keras.layers.LSTM,
    }
    if tipo_capa not in capas_recurrentes:
        raise ValueError(f"Tipo de capa recurrente no reconocido: {tipo_capa}")
    argumentos = {
        "units": config["unidades"],
        "activation": config["activation"],
    }
    if tipo_capa != "SimpleRNN":
        argumentos["recurrent_activation"] = config["recurrent_activation"]
    recurrente = capas_recurrentes[tipo_capa](**argumentos)
    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=forma_entrada),
            recurrente,
            tf.keras.layers.Dropout(config["dropout"]),
            tf.keras.layers.Dense(config["dense_units"], activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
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
    pliegues = crear_pliegues_por_zona(
        zonas, numero_pliegues=5, semilla=SEMILLA_PARTICION
    )
    for numero, (train, validacion) in enumerate(pliegues, start=1):
        tf.keras.utils.set_random_seed(CONFIG["semilla"] + numero)
        if CONFIG["normalizar"]:
            x_norm, _, _ = normalizar_con_entrenamiento(x_numerico, train)
        else:
            x_norm = x_numerico
        x = agregar_tipo_one_hot(x_norm, tipos)
        modelo = construir_modelo(tf, x.shape[1:], CONFIG)
        callbacks = []
        if CONFIG["patience"] is not None:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=CONFIG["patience"],
                    restore_best_weights=True,
                )
            )
        historial = modelo.fit(
            x[train],
            y[train],
            validation_data=(x[validacion], y[validacion]),
            epochs=CONFIG["epochs"],
            batch_size=_resolver_batch_size(CONFIG["batch_size"], len(train)),
            class_weight=pesos_de_clase(y[train]),
            callbacks=callbacks,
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


def _resolver_batch_size(valor, cantidad):
    if valor == "full":
        return cantidad
    if not isinstance(valor, int) or valor < 1:
        raise ValueError("batch_size debe ser un entero positivo o 'full'.")
    return valor


def _particion_fija(zonas):
    """Crea una partición 80/20 por zona que no depende de la semilla del modelo."""
    zonas_unicas = np.unique(zonas)
    if len(zonas_unicas) < 2:
        raise ValueError("Se requieren al menos dos zonas para separar los datos.")
    generador = np.random.default_rng(SEMILLA_PARTICION)
    zonas_barajadas = generador.permutation(zonas_unicas)
    cantidad_validacion = max(1, int(round(len(zonas_unicas) * 0.2)))
    zonas_validacion = zonas_barajadas[:cantidad_validacion]
    mascara_validacion = np.isin(zonas, zonas_validacion)
    train = np.flatnonzero(~mascara_validacion)
    validacion = np.flatnonzero(mascara_validacion)
    return train, validacion


def ejecutar_experimento(**cambios):
    """Entrena una configuración y devuelve sus métricas de validación."""
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "No se encontró TensorFlow. Instala las dependencias con "
            "'pip install -r requirements.txt'."
        ) from error

    config = {**CONFIG, **cambios}
    random.seed(config["semilla"])
    np.random.seed(config["semilla"])
    tf.keras.utils.set_random_seed(config["semilla"])
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError) as error:
        print(f"AVISO: determinismo de operaciones no disponible: {error}")
    tf.keras.backend.clear_session()

    x_numerico, tipos, y, zonas = cargar_secuencias(RUTA_EXCEL)
    train, validacion = _particion_fija(zonas)
    if np.unique(y[train]).size < 2 or np.unique(y[validacion]).size < 2:
        raise ValueError(
            "La partición fija debe contener ambas clases en entrenamiento y "
            "validación; revisa las etiquetas agrupadas por zona."
        )

    if config["normalizar"]:
        x_numerico, _, _ = normalizar_con_entrenamiento(x_numerico, train)
    x = agregar_tipo_one_hot(x_numerico, tipos)
    modelo = construir_modelo(tf, x.shape[1:], config)
    callbacks = []
    if config["patience"] is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config["patience"],
                restore_best_weights=True,
            )
        )
    batch_size = _resolver_batch_size(config["batch_size"], len(train))

    inicio = time.perf_counter()
    historial = modelo.fit(
        x[train],
        y[train],
        validation_data=(x[validacion], y[validacion]),
        epochs=config["epochs"],
        batch_size=batch_size,
        class_weight=pesos_de_clase(y[train]),
        callbacks=callbacks,
        verbose=0,
        shuffle=True,
    )
    duracion = time.perf_counter() - inicio
    probabilidades = modelo.predict(x[validacion], verbose=0).ravel()
    metricas = calcular_metricas(
        y[validacion].astype(np.int64),
        (probabilidades >= config["umbral"]).astype(np.int64),
    )
    metricas.update(
        {
            "perdida_final": float(
                modelo.evaluate(x[validacion], y[validacion], verbose=0)[0]
            ),
            "epocas": len(historial.history["loss"]),
            "tiempo_segundos": duracion,
            "historial": historial.history,
            "config": config,
        }
    )
    print(
        "Métricas de validación | "
        "exactitud={exactitud:.4f} | precisión={precision:.4f} | "
        "recall={recall:.4f} | F1={f1:.4f} | "
        "pérdida={perdida_final:.4f} | épocas={epocas} | "
        "tiempo_s={tiempo_segundos:.4f}".format(**metricas)
    )
    return metricas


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

    random.seed(CONFIG["semilla"])
    np.random.seed(CONFIG["semilla"])
    tf.keras.utils.set_random_seed(CONFIG["semilla"])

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
    if CONFIG["normalizar"]:
        x_norm, media, desviacion = normalizar_con_entrenamiento(
            x_numerico, indices
        )
    else:
        x_norm = x_numerico.copy()
        media = np.zeros(x_numerico.shape[-1], dtype=np.float32)
        desviacion = np.ones(x_numerico.shape[-1], dtype=np.float32)
    x_final = agregar_tipo_one_hot(x_norm, tipos)
    tf.keras.utils.set_random_seed(CONFIG["semilla"])
    modelo_final = construir_modelo(tf, x_final.shape[1:], CONFIG)
    callbacks = []
    if CONFIG["patience"] is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=CONFIG["patience"],
                restore_best_weights=True,
            )
        )
    epocas_finales = max(1, int(np.median(mejores_epocas)))
    historial = modelo_final.fit(
        x_final,
        y,
        epochs=epocas_finales,
        batch_size=_resolver_batch_size(CONFIG["batch_size"], len(indices)),
        class_weight=pesos_de_clase(y),
        callbacks=callbacks,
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
