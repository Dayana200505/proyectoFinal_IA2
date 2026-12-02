import numpy as np
import tensorflow as tf

def main():
    entrada = np.random.default_rng(42).random((1, 4, 16), dtype=np.float32)

    capas = [
        tf.keras.layers.SimpleRNN(units=32, name="simple_rnn"),
        tf.keras.layers.LSTM(units=32, name="lstm"),
        tf.keras.layers.GRU(units=32, name="gru"),
    ]

    print("Comparacion de SimpleRNN, LSTM y GRU")
    print(f"TensorFlow: {tf.__version__}")
    print(f"Forma de entrada: {entrada.shape}")
    print("Unidades por capa: 32")
    print()

    base = None
    for capa in capas:
        salida = capa(entrada, training=False)
        parametros = capa.count_params()
        if base is None:
            base = parametros
        puertas = getattr(capa, "recurrent_activation", None)
        nombre_puertas = puertas.__name__ if puertas else "no tiene"

        print(f"{capa.__class__.__name__}")
        print(f"Activacion: {capa.activation.__name__}")
        print(f"Activacion de las puertas: {nombre_puertas}")
        print(f"Forma de salida: {salida.shape}")
        print(f"Parametros: {parametros} ({parametros / base:.2f} veces SimpleRNN)")
        print("Forma de los pesos:")
        for peso in capa.weights:
            print(f"  {tuple(peso.shape)}")
        print()

if __name__ == "__main__":
    main()
