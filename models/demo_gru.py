import numpy as np
import tensorflow as tf

def main():
    entrada = np.random.default_rng(42).random((1, 4, 16), dtype=np.float32)

    capa = tf.keras.layers.GRU(
        units=32,
        name="gru_demo"
    )

    salida = capa(entrada, training=False)

    print("Demostracion de GRU")
    print(f"TensorFlow: {tf.__version__}")
    print(f"Tipo de capa: {capa.__class__.__name__}")
    print(f"Unidades recurrentes: {capa.units}")
    print(f"Funcion de activacion: {capa.activation.__name__}")
    print(f"Activacion de las puertas: {capa.recurrent_activation.__name__}")
    print(f"reset_after: {capa.get_config()['reset_after']}")
    print()
    print(f"Forma de entrada: {entrada.shape}")
    print(f"Forma de salida: {salida.shape}")
    print(f"Cantidad de parametros: {capa.count_params()}")
    print()
    print("Valores de salida:")
    print(salida.numpy())


if __name__ == "__main__":
    main()