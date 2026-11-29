import keras

from datos import preparar_datos
from modelo import construir_modelo

X_tr, X_val, X_te, y_tr, y_val, y_te = preparar_datos()

resultados = []
for tipo in ["SimpleRNN", "LSTM", "GRU"]:
    for act in ["relu", "tanh", "sigmoid"]:
        for opt_nombre in ["Adam", "SGD"]:
            keras.utils.set_random_seed(42)   # misma semilla para comparar justo

            # Optimizador nuevo en cada prueba
            if opt_nombre == "Adam":
                opt = keras.optimizers.Adam(learning_rate=0.001)
            else:
                opt = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)

            m = construir_modelo(tipo, activacion_oculta=act, optimizador=opt)
            m.fit(X_tr, y_tr, epochs=20, batch_size=32,
                  validation_data=(X_val, y_val), verbose=0)
            _, acc = m.evaluate(X_te, y_te, verbose=0)
            resultados.append((tipo, act, opt_nombre, acc))
            print(f"{tipo:10s} {act:8s} {opt_nombre:5s} -> {acc:.4f}")

print("\n=== Ranking (mejor a peor) ===")
print(f"{'Capa':10s} {'Activ.':8s} {'Optim.':6s} {'Precisión':9s}")
for tipo, act, opt, acc in sorted(resultados, key=lambda r: r[3], reverse=True):
    print(f"{tipo:10s} {act:8s} {opt:6s} {acc:9.4f}")