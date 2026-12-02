import numpy as np
import tensorflow as tf


def main():
    entrada = np.random.default_rng(42).random((1, 4, 16), dtype=np.float32)

    capa = tf.keras.layers.SimpleRNN(
        units=32,
        name="simple_rnn_demo"
    )

    salida = capa(entrada, training=False)

    print("Demostracion de SIMPLERNN")
    print(f"TensorFlow: {tf.__version__}")
    print(f"Tipo de capa: {capa.__class__.__name__}")
    print(f"Unidades recurrentes: {capa.units}")
    print(f"Funcion de activacion: {capa.activation.__name__}")
    print()
    print(f"Forma de entrada: {entrada.shape}")
    print(f"Forma de salida: {salida.shape}")
    print(f"Cantidad de parametros: {capa.count_params()}")
    print()
    print("Valores de salida:")
    print(salida.numpy())


if __name__ == "__main__":
    main()

