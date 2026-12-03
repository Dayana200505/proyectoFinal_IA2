"""Ejecuta barridos reproducibles de hiperparámetros sin usar pandas."""

import contextlib
import sys
from pathlib import Path

import numpy as np

from entrenar import CONFIG, ejecutar_experimento


DIRECTORIO_RESULTADOS = Path(__file__).resolve().parent / "resultados"
SEMILLAS_REPETICION = (42, 43, 44, 45, 46)
PRUEBAS = (
    (
        "semillas",
        "Modificación de semilla",
        [
            ("0", {"semilla": 0}),
            ("1", {"semilla": 1}),
            ("42 (recomendada)", {"semilla": 42}),
            ("12345", {"semilla": 12345}),
            ("2147483647", {"semilla": 2147483647}),
        ],
        True,
    ),
    (
        "unidades",
        "Modificación de unidades de la LSTM",
        [(str(v), {"unidades": v}) for v in (32, 64, 16, 128, 8)],
        False,
    ),
    (
        "dropout",
        "Modificación del Dropout",
        [(str(v), {"dropout": v}) for v in (0.3, 0.5, 0.1, 0.7, 0.0)],
        False,
    ),
    (
        "learning_rate",
        "Modificación de la tasa de aprendizaje",
        [(str(v), {"learning_rate": v}) for v in (0.001, 0.01, 0.0001, 0.1, 0.00001)],
        False,
    ),
    (
        "batch_size",
        "Modificación del tamaño de lote",
        [
            ("16 (base)", {"batch_size": 16}),
            ("32", {"batch_size": 32}),
            ("8", {"batch_size": 8}),
            ("todo el conjunto", {"batch_size": "full"}),
            ("4", {"batch_size": 4}),
            ("1", {"batch_size": 1}),
        ],
        False,
    ),
    (
        "epochs",
        "Modificación de épocas y EarlyStopping",
        [
            ("100 (paciencia 10, base)", {"epochs": 100, "patience": 10}),
            ("300 (sin EarlyStopping)", {"epochs": 300, "patience": None}),
            ("20 (paciencia 10)", {"epochs": 20, "patience": 10}),
            ("5 (paciencia 10)", {"epochs": 5, "patience": 10}),
        ],
        False,
    ),
    (
        "tipo_capa",
        "Modificación del tipo de capa recurrente",
        [
            ("LSTM (base)", {"tipo_capa": "LSTM"}),
            ("GRU", {"tipo_capa": "GRU"}),
            ("SimpleRNN", {"tipo_capa": "SimpleRNN"}),
        ],
        False,
    ),
    (
        "normalizar",
        "Normalización de las variables",
        [
            ("con normalización (base)", {"normalizar": True}),
            ("sin normalizar", {"normalizar": False}),
        ],
        False,
    ),
    (
        "activation",
        "Modificación de activation (tanh)",
        [
            (valor, {"activation": valor})
            for valor in ("tanh", "relu", "sigmoid", "linear", "softsign", "elu")
        ],
        False,
    ),
    (
        "recurrent_activation",
        "Modificación de recurrent_activation",
        [
            (valor, {"recurrent_activation": valor})
            for valor in ("sigmoid", "hard_sigmoid", "tanh")
        ],
        False,
    ),
    (
        "umbral",
        "Modificación del umbral de decisión",
        [(str(v), {"umbral": v}) for v in (0.5, 0.7, 0.3)],
        False,
    ),
)


class SalidaDuplicada:
    """Escribe simultáneamente en consola y en el archivo de la prueba."""

    def __init__(self, consola, archivo):
        self.consola = consola
        self.archivo = archivo

    def write(self, texto):
        self.consola.write(texto)
        self.archivo.write(texto)
        return len(texto)

    def flush(self):
        self.consola.flush()
        self.archivo.flush()


def formato_numero(valor):
    return f"{valor:.4f}"


def imprimir_tabla(filas):
    encabezados = (
        "valor",
        "rep",
        "exactitud",
        "precision",
        "recall",
        "F1",
        "perdida",
        "epocas",
        "tiempo_s",
    )
    print(" | ".join(encabezados))
    print("-" * 112)
    for fila in filas:
        print(
            f"{fila['valor']} | {fila['rep']} | "
            f"{formato_numero(fila['exactitud'])} | "
            f"{formato_numero(fila['precision'])} | "
            f"{formato_numero(fila['recall'])} | "
            f"{formato_numero(fila['f1'])} | "
            f"{formato_numero(fila['perdida_final'])} | "
            f"{fila['epocas']} | {formato_numero(fila['tiempo_segundos'])}"
        )


def imprimir_resumen(filas, semilla_es_variable):
    print("\nResumen por valor: media +/- desviación estándar muestral (n).")
    print("valor | exactitud | precision | recall | F1 | perdida | epocas | tiempo_s")
    for valor in dict.fromkeys(fila["valor"] for fila in filas):
        grupo = [fila for fila in filas if fila["valor"] == valor]
        campos = (
            "exactitud",
            "precision",
            "recall",
            "f1",
            "perdida_final",
            "epocas",
            "tiempo_segundos",
        )
        resultados = []
        for campo in campos:
            valores = np.asarray([fila[campo] for fila in grupo], dtype=float)
            desviacion = float(np.std(valores, ddof=1)) if len(valores) > 1 else 0.0
            resultados.append(f"{np.mean(valores):.4f} +/- {desviacion:.4f}")
        print(
            f"{valor} | " + " | ".join(resultados) + f" | n={len(grupo)}"
        )
    if semilla_es_variable:
        print("Variación entre las cinco semillas (media +/- desviación estándar):")
        for campo in (
            "exactitud",
            "precision",
            "recall",
            "f1",
            "perdida_final",
            "epocas",
            "tiempo_segundos",
        ):
            valores_campo = np.asarray([fila[campo] for fila in filas], dtype=float)
            print(
                f"{campo}: {np.mean(valores_campo):.4f} +/- "
                f"{np.std(valores_campo, ddof=1):.4f}"
            )


def dibujar_curvas(ruta, registros):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figura, ejes = plt.subplots(1, 2, figsize=(14, 5))
    for valor in dict.fromkeys(registro["valor"] for registro in registros):
        grupo = [registro for registro in registros if registro["valor"] == valor]
        for eje, clave, nombre in (
            (ejes[0], "loss", "pérdida"),
            (ejes[1], "accuracy", "exactitud"),
        ):
            clave_val = f"val_{clave}"
            longitud = max(
                len(registro["historial"][clave])
                for registro in grupo
            )
            medias = []
            medias_val = []
            for indice in range(longitud):
                valores = [
                    registro["historial"][clave][indice]
                    for registro in grupo
                    if indice < len(registro["historial"][clave])
                ]
                valores_val = [
                    registro["historial"][clave_val][indice]
                    for registro in grupo
                    if indice < len(registro["historial"][clave_val])
                ]
                medias.append(float(np.mean(valores)))
                medias_val.append(float(np.mean(valores_val)))
            epocas = np.arange(1, longitud + 1)
            eje.plot(epocas, medias, label=f"{valor} entrenamiento")
            eje.plot(epocas, medias_val, linestyle="--", label=f"{valor} validación")
            eje.set_title(nombre.capitalize())
            eje.set_xlabel("Época")
            eje.set_ylabel("Binary cross-entropy" if clave == "loss" else "Exactitud")
    for eje in ejes:
        eje.legend(fontsize="small")
        eje.grid(alpha=0.2)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


def ejecutar_prueba(identificador, nombre, valores, es_semilla):
    ruta_salida = DIRECTORIO_RESULTADOS / f"{identificador}.txt"
    ruta_grafica = DIRECTORIO_RESULTADOS / f"{identificador}_curvas.png"
    filas = []
    registros = []
    with ruta_salida.open("w", encoding="utf-8") as archivo:
        salida_original = sys.stdout
        with contextlib.redirect_stdout(SalidaDuplicada(salida_original, archivo)):
            with contextlib.redirect_stderr(
                SalidaDuplicada(sys.stderr, archivo)
            ):
                print(f"Prueba: {nombre}")
                print(f"CONFIG base: {CONFIG}")
                print("Partición: fija por zona; semilla independiente=2026.")
                for valor, cambios in valores:
                    repeticiones = (
                        (cambios["semilla"],) if es_semilla else SEMILLAS_REPETICION
                    )
                    print(f"\nValor probado: {valor}")
                    for numero, semilla in enumerate(repeticiones, start=1):
                        resultado = ejecutar_experimento(
                            **cambios,
                            **({} if es_semilla else {"semilla": semilla}),
                        )
                        fila = {
                            campo: resultado[campo]
                            for campo in (
                                "exactitud",
                                "precision",
                                "recall",
                                "f1",
                                "perdida_final",
                                "epocas",
                                "tiempo_segundos",
                            )
                        }
                        fila.update({"valor": valor, "rep": numero})
                        filas.append(fila)
                        registros.append(
                            {
                                "valor": valor,
                                "historial": resultado["historial"],
                            }
                        )
                        imprimir_tabla([fila])
                print("\nTabla ordenada de repeticiones:")
                imprimir_tabla(filas)
                imprimir_resumen(filas, es_semilla)
                dibujar_curvas(ruta_grafica, registros)
                print(f"\nCurvas guardadas en: {ruta_grafica}")
                print(f"Salida guardada en: {ruta_salida}")
    return filas


def main():
    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)
    print(f"Resultados se guardarán en {DIRECTORIO_RESULTADOS}")
    for identificador, nombre, valores, es_semilla in PRUEBAS:
        ejecutar_prueba(identificador, nombre, valores, es_semilla)


if __name__ == "__main__":
    main()
