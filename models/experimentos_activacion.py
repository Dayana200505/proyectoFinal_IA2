import time
import numpy as np
import tensorflow as tf
import entrenar as base


EXPERIMENTOS = [
    {"id": "Original", "activation": "tanh", "recurrent_activation": "sigmoid"},
    {"id": "A1", "activation": "relu", "recurrent_activation": "sigmoid"},
    {"id": "A2", "activation": "sigmoid", "recurrent_activation": "sigmoid"},
    {"id": "A3", "activation": "softsign", "recurrent_activation": "sigmoid"},
    {"id": "B1", "activation": "tanh", "recurrent_activation": "hard_sigmoid"},
    {"id": "B2", "activation": "tanh", "recurrent_activation": "tanh"},
]

METRICAS = ("exactitud", "precision", "recall", "f1")


def evaluar_experimento(datos, experimento, pliegues):
    x_numerico, tipos, y, zonas = datos

    config = {
        **base.CONFIG,
        "activation": experimento["activation"],
        "recurrent_activation": experimento["recurrent_activation"],
    }

    predicciones = np.full(len(y), np.nan, dtype=np.float32)
    resultados_pliegues = []
    mejores_epocas = []
    tiempo_total = 0

    print("\n" + "=" * 75)
    print(f"EXPERIMENTO {experimento['id']}")
    print(f"activation: {config['activation']}")
    print(f"recurrent_activation: {config['recurrent_activation']}")
    print("=" * 75)

    for numero, (train, validacion) in enumerate(pliegues, start=1):
        inicio = time.perf_counter()

        tf.keras.utils.set_random_seed(config["semilla"] + numero)

        if config["normalizar"]:
            x_norm, _, _ = base.normalizar_con_entrenamiento(
                x_numerico, train
            )
        else:
            x_norm = x_numerico

        x = base.agregar_tipo_one_hot(x_norm, tipos)

        modelo = base.construir_modelo(tf, x.shape[1:], config)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config["patience"],
                restore_best_weights=True,
            )
        ]

        historial = modelo.fit(
            x[train],
            y[train],
            validation_data=(x[validacion], y[validacion]),
            epochs=config["epochs"],
            batch_size=base._resolver_batch_size(
                config["batch_size"], len(train)
            ),
            class_weight=base.pesos_de_clase(y[train]),
            callbacks=callbacks,
            verbose=0,
        )

        probabilidades = modelo.predict(
            x[validacion], verbose=0
        ).ravel()

        predicciones[validacion] = probabilidades

        predicciones_binarias = (
            probabilidades >= config["umbral"]
        ).astype(np.int64)

        metricas = base.calcular_metricas(
            y[validacion].astype(np.int64),
            predicciones_binarias,
        )

        mejor_epoca = int(
            np.argmin(historial.history["val_loss"]) + 1
        )

        duracion = time.perf_counter() - inicio
        tiempo_total += duracion
        mejores_epocas.append(mejor_epoca)
        resultados_pliegues.append(metricas)

        print(
            f"Pliegue {numero}/5 | "
            f"Accuracy: {metricas['exactitud']:.4f} | "
            f"Precision: {metricas['precision']:.4f} | "
            f"Recall: {metricas['recall']:.4f} | "
            f"F1: {metricas['f1']:.4f} | "
            f"Epocas: {mejor_epoca} | "
            f"Tiempo: {duracion:.1f}s"
        )

        del modelo

    if not np.isfinite(predicciones).all():
        raise RuntimeError("Faltan predicciones fuera de pliegue.")

    predicciones_binarias = (
        predicciones >= config["umbral"]
    ).astype(np.int64)

    globales = base.calcular_metricas(
        y.astype(np.int64),
        predicciones_binarias,
    )

    resumen = {
        "experimento": experimento["id"],
        "activation": config["activation"],
        "recurrent_activation": config["recurrent_activation"],
        "exactitud": globales["exactitud"],
        "precision": globales["precision"],
        "recall": globales["recall"],
        "f1": globales["f1"],
        "epocas_mediana": int(np.median(mejores_epocas)),
        "tiempo": tiempo_total,
        "matriz": globales["matriz_confusion"],
    }

    for nombre in METRICAS:
        valores = [m[nombre] for m in resultados_pliegues]
        resumen[f"{nombre}_media"] = float(np.mean(valores))
        resumen[f"{nombre}_desv"] = float(np.std(valores, ddof=1))

    return resumen


def main():
    print("\nEXPERIMENTOS DE ACTIVACION - LSTM")
    print("Configuracion heredada del proyecto:")
    print(f"Semilla: {base.CONFIG['semilla']}")
    print(f"Semilla de particion: {base.SEMILLA_PARTICION}")
    print(f"Epocas maximas: {base.CONFIG['epochs']}")
    print(f"Paciencia: {base.CONFIG['patience']}")
    print(f"Batch size: {base.CONFIG['batch_size']}")

    datos = base.cargar_secuencias(base.RUTA_EXCEL)
    x_numerico, tipos, y, zonas = datos

    print("\nDatos cargados:")
    print(f"Negocios: {len(y)}")
    print(f"Caracteristicas numericas: {x_numerico.shape}")
    print(f"Tipos: {tipos.shape}")
    print(f"Zonas: {len(np.unique(zonas))}")

    pliegues = base.crear_pliegues_por_zona(
        zonas,
        numero_pliegues=5,
        semilla=base.SEMILLA_PARTICION,
    )

    print(f"\nPliegues: {len(pliegues)}")
    print(f"Entrenamientos previstos: {len(EXPERIMENTOS) * len(pliegues)}")

    resumenes = []
    inicio_total = time.perf_counter()

    for experimento in EXPERIMENTOS:
        resumen = evaluar_experimento(
            datos, experimento, pliegues
        )
        resumenes.append(resumen)

    print("\n" + "=" * 105)
    print("COMPARACION FINAL - PREDICCIONES FUERA DE PLIEGUE")
    print("=" * 105)

    encabezado = (
        f"{'ID':<10} {'Activation':<12} {'Recurrent':<15} "
        f"{'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
    )
    print(encabezado)
    print("-" * 105)

    for r in resumenes:
        print(
            f"{r['experimento']:<10} "
            f"{r['activation']:<12} "
            f"{r['recurrent_activation']:<15} "
            f"{r['exactitud']:>10.4f} "
            f"{r['precision']:>10.4f} "
            f"{r['recall']:>10.4f} "
            f"{r['f1']:>10.4f}"
        )

    print("\nMEDIAS DE LAS METRICAS ENTRE LOS CINCO PLIEGUES")
    print("-" * 75)

    for r in resumenes:
        print(f"\n{r['experimento']} ({r['activation']}, "
              f"{r['recurrent_activation']})")
        for nombre in METRICAS:
            print(
                f"  {nombre}: {r[nombre + '_media']:.4f} "
                f"+/- {r[nombre + '_desv']:.4f}"
            )
        print(f"  Mediana de mejores epocas: {r['epocas_mediana']}")
        print(f"  Tiempo: {r['tiempo']:.1f} segundos")
        print(f"  Matriz de confusion global:\n{r['matriz']}")

    print(
        f"\nTiempo total de los experimentos: "
        f"{(time.perf_counter() - inicio_total) / 60:.2f} minutos"
    )
    print("\nEXPERIMENTOS FINALIZADOS.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
