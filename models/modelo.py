import keras
from keras import layers

from datos import T, F, TIPOS

N_FEATURES = F + len(TIPOS)   # personas, competidores + one-hot del tipo de negocio


def crear_modelo_basico(T=T, n_features=N_FEATURES):
    """Modelo mínimo con una capa LSTM (para explicar Sequential y compile)."""
    modelo = keras.Sequential([
        layers.Input(shape=(T, n_features)),
        layers.LSTM(32),                          # capa recurrente
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),    # probabilidad de éxito
    ])
    modelo.compile(optimizer="adam",
                   loss="binary_crossentropy",
                   metrics=["accuracy"])
    return modelo


def construir_modelo(tipo_capa="GRU", unidades=32, activacion_oculta="relu",
                     optimizador="adam", T=T, n_features=N_FEATURES):
    """Modelo configurable para comparar SimpleRNN, LSTM y GRU."""
    capas = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}

    modelo = keras.Sequential([
        layers.Input(shape=(T, n_features)),
        capas[tipo_capa](unidades),
        layers.Dense(16, activation=activacion_oculta),
        layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer=optimizador,
                   loss="binary_crossentropy",
                   metrics=["accuracy"])
    return modelo


if __name__ == "__main__":
    crear_modelo_basico().summary()
    print()
    for nombre in ["SimpleRNN", "LSTM", "GRU"]:
        m = construir_modelo(nombre)
        print(f"{nombre:10s} -> parámetros: {m.count_params()}")