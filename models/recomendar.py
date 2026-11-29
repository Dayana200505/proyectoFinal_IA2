import os

import numpy as np
import joblib
from keras.models import load_model

from datos import TIPOS, T, F, agregar_tipo, cargar_zonas, zonas_ejemplo

modelo = load_model("models/modelo_zonas.keras")
scaler = joblib.load("models/scaler.pkl")

# Si existe tu CSV real, usa esas calles; si no, usa zonas de ejemplo
RUTA_CSV = "data/zonas.csv"
ZONAS = cargar_zonas(RUTA_CSV) if os.path.exists(RUTA_CSV) else zonas_ejemplo()


def probabilidad(zona, tipo_negocio):
    secuencia = ZONAS[zona][tipo_negocio]                     # (T, F)
    secuencia = scaler.transform(secuencia).reshape(1, T, F)
    entrada = agregar_tipo(secuencia, np.array([TIPOS.index(tipo_negocio)]))
    return float(modelo.predict(entrada, verbose=0)[0][0])


def recomendar(zona, tipo_negocio, umbral=0.6, top=3):
    if zona not in ZONAS or tipo_negocio not in ZONAS[zona]:
        return "No hay datos de esa zona y tipo de negocio."

    p = probabilidad(zona, tipo_negocio)
    if p >= umbral:
        return f"✅ {zona} es buena zona para {tipo_negocio} ({p:.0%} de éxito)."

    ranking = sorted(
        ((z, probabilidad(z, tipo_negocio))
         for z in ZONAS if z != zona and tipo_negocio in ZONAS[z]),
        key=lambda x: x[1], reverse=True
    )[:top]

    msg = f"❌ {zona} no es ideal para {tipo_negocio} ({p:.0%}). Zonas sugeridas:\n"
    for z, prob in ranking:
        msg += f"   • {z}: {prob:.0%}\n"
    return msg


if __name__ == "__main__":
    print(recomendar("Av. Oquendo", "cafeteria"))