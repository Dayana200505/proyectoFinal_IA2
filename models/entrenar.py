import matplotlib.pyplot as plt
import keras
from keras.models import load_model
from sklearn.metrics import classification_report

from datos import preparar_datos
from modelo import construir_modelo

keras.utils.set_random_seed(42)   # resultados repetibles

X_tr, X_val, X_te, y_tr, y_val, y_te = preparar_datos()   # usar_csv=True con datos reales

modelo = construir_modelo("GRU")
modelo.summary()

parar_temprano = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=8, restore_best_weights=True
)

historial = modelo.fit(
    X_tr, y_tr,
    epochs=60,
    batch_size=32,
    validation_data=(X_val, y_val),   # zonas de validación que no están en entrenamiento
    callbacks=[parar_temprano],
    verbose=1,
)

# Evaluación con zonas que la red nunca vio
perdida, precision = modelo.evaluate(X_te, y_te, verbose=0)
print(f"\nPérdida: {perdida:.4f} | Precisión: {precision:.4f}")

# Análisis detallado
y_pred = (modelo.predict(X_te, verbose=0) > 0.5).astype(int).ravel()
print(classification_report(y_te, y_pred, target_names=["Mala zona", "Buena zona"]))

# Curvas de aprendizaje
plt.plot(historial.history["loss"], label="Entrenamiento")
plt.plot(historial.history["val_loss"], label="Validación")
plt.xlabel("Época")
plt.ylabel("Pérdida")
plt.legend()
plt.savefig("models/curva_aprendizaje.png")
plt.show()

# Guardar y comprobar que se puede reutilizar sin reentrenar
modelo.save("models/modelo_zonas.keras")
cargado = load_model("models/modelo_zonas.keras")
print("Predicción con el modelo cargado:", cargado.predict(X_te[:1], verbose=0))