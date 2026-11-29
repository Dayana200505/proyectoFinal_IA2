import csv
import os
from collections import defaultdict

import numpy as np
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

TIPOS = ["comida_rapida", "fotocopiadora", "cafeteria", "libreria"]
HORA_INICIO = 7
T = 14   # franjas horarias: 7:00, 8:00, ..., 20:00
F = 2    # personas, competidores


# ------------------------------------------------------------------
# Datos sintéticos (para prototipar mientras se recolectan los reales)
# ------------------------------------------------------------------
def _gauss(h, centro, ancho):
    return np.exp(-((h - centro) / ancho) ** 2)


def _perfil_horario(rng):
    """Forma del flujo durante el día: picos a las 8, 13 y 18 con altura aleatoria."""
    h = np.arange(HORA_INICIO, HORA_INICIO + T)
    a1, a2, a3 = rng.uniform(0, 1, 3)
    return 0.3 + a1 * _gauss(h, 8, 1.2) + a2 * _gauss(h, 13, 1.5) + a3 * _gauss(h, 18, 1.5)


def generar_dataset(n_zonas=60, dias=6, seed=42):
    """
    Cada zona tiene un flujo base y un perfil horario propio.
    Cada (zona, tipo) tiene una etiqueta fija de éxito; los días solo agregan ruido.
    """
    rng = np.random.default_rng(seed)
    umbral = [600, 400, 500, 350]   # personas/hora promedio que necesita cada tipo
    X, tipos, y, zonas = [], [], [], []

    for z in range(n_zonas):
        base = rng.uniform(50, 1500)
        perfil = _perfil_horario(rng)
        flujo_zona = base * perfil

        for tipo in range(len(TIPOS)):
            comp = int(rng.integers(0, 10))
            score = flujo_zona.mean() / umbral[tipo] - 0.08 * comp + rng.normal(0, 0.15)
            etiqueta = 1.0 if score > 1.0 else 0.0

            for _ in range(dias):
                personas = flujo_zona * rng.normal(1, 0.08) + rng.normal(0, 15, T)
                personas = np.clip(personas, 0, None)
                competidores = np.full(T, comp)
                X.append(np.stack([personas, competidores], axis=1))   # (T, F)
                tipos.append(tipo)
                y.append(etiqueta)
                zonas.append(f"zona_{z}")

    return (np.array(X, dtype="float32"), np.array(tipos),
            np.array(y, dtype="float32"), np.array(zonas))


def zonas_ejemplo(seed=0):
    """Secuencias de ejemplo para probar recomendar.py sin datos reales."""
    rng = np.random.default_rng(seed)
    nombres = ["Av. Oquendo", "Calle Sucre", "Av. Aniceto Arce", "Calle Jordán"]
    zonas = {}
    for nombre in nombres:
        flujo = rng.uniform(100, 1500) * _perfil_horario(rng)
        zonas[nombre] = {}
        for tipo in TIPOS:
            comp = np.full(T, int(rng.integers(0, 10)))
            zonas[nombre][tipo] = np.stack([flujo, comp], axis=1).astype("float32")
    return zonas


# ------------------------------------------------------------------
# Datos reales desde CSV (sin pandas)
# ------------------------------------------------------------------
# Formato (una fila por hora):
# zona,tipo,dia,hora,personas,competidores,exito
# Av. Oquendo,cafeteria,lunes,7,120,5,1
def _leer_grupos(ruta):
    grupos = defaultdict(list)
    etiquetas = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            clave = (fila["zona"], fila["tipo"], fila["dia"])
            grupos[clave].append((int(fila["hora"]),
                                  float(fila["personas"]),
                                  float(fila["competidores"])))
            etiquetas[clave] = float(fila["exito"])

    for clave, filas in grupos.items():
        filas.sort()   # ordena por hora
        if len(filas) != T:
            raise ValueError(f"{clave} tiene {len(filas)} horas y se esperaban {T}. "
                             "Completa los conteos que faltan.")
    return grupos, etiquetas


def cargar_csv(ruta="data/zonas.csv"):
    grupos, etiquetas = _leer_grupos(ruta)
    X, tipos, y, zonas = [], [], [], []
    for (zona, tipo, dia), filas in grupos.items():
        X.append([f[1:] for f in filas])           # (T, F)
        tipos.append(TIPOS.index(tipo))
        y.append(etiquetas[(zona, tipo, dia)])
        zonas.append(zona)
    return (np.array(X, dtype="float32"), np.array(tipos),
            np.array(y, dtype="float32"), np.array(zonas))


def cargar_zonas(ruta="data/zonas.csv"):
    """Devuelve {zona: {tipo: secuencia (T, F) promedio de todos los días}}."""
    grupos, _ = _leer_grupos(ruta)
    acumulado = defaultdict(list)
    for (zona, tipo, dia), filas in grupos.items():
        acumulado[(zona, tipo)].append([f[1:] for f in filas])

    zonas = defaultdict(dict)
    for (zona, tipo), secuencias in acumulado.items():
        zonas[zona][tipo] = np.mean(secuencias, axis=0).astype("float32")
    return dict(zonas)


# ------------------------------------------------------------------
# Transformaciones
# ------------------------------------------------------------------
def agregar_tipo(X, tipos_idx):
    """Tipo de negocio en one-hot, repetido en cada franja horaria."""
    one_hot = np.eye(len(TIPOS))[tipos_idx]                          # (n, k)
    one_hot = np.repeat(one_hot[:, None, :], X.shape[1], axis=1)     # (n, T, k)
    return np.concatenate([X, one_hot], axis=-1).astype("float32")   # (n, T, F+k)


def normalizar(scaler, X):
    n = X.shape[0]
    return scaler.transform(X.reshape(-1, F)).reshape(n, T, F)


def dividir_por_zona(zonas, test_size, seed):
    """Una zona completa va a un solo conjunto: nunca se mezclan días de la misma zona."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_a, idx_b = next(gss.split(np.zeros(len(zonas)), groups=zonas))
    return np.sort(idx_a), np.sort(idx_b)


def preparar_datos(usar_csv=False, ruta_csv="data/zonas.csv"):
    if usar_csv:
        X, tipos, y, zonas = cargar_csv(ruta_csv)
    else:
        X, tipos, y, zonas = generar_dataset()

    # 1) Separar zonas de prueba (20%) y luego zonas de validación (20% del resto)
    idx_trval, idx_te = dividir_por_zona(zonas, 0.2, 42)
    i_tr, i_val = dividir_por_zona(zonas[idx_trval], 0.2, 7)
    idx_tr, idx_val = idx_trval[i_tr], idx_trval[i_val]

    # 2) El scaler se ajusta SOLO con entrenamiento
    scaler = MinMaxScaler()
    scaler.fit(X[idx_tr].reshape(-1, F))

    # 3) Normalizar, agregar tipo de negocio y obtener tensores finales
    def armar(idx):
        return agregar_tipo(normalizar(scaler, X[idx]), tipos[idx]), y[idx]

    X_tr, y_tr = armar(idx_tr)
    X_val, y_val = armar(idx_val)
    X_te, y_te = armar(idx_te)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    return X_tr, X_val, X_te, y_tr, y_val, y_te


if __name__ == "__main__":
    X_tr, X_val, X_te, y_tr, y_val, y_te = preparar_datos()
    print("X_train:", X_tr.shape, "| buenas zonas:", int(y_tr.sum()), "de", len(y_tr))
    print("X_val  :", X_val.shape)
    print("X_test :", X_te.shape)