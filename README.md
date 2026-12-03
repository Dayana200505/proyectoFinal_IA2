# Predicción de zonas para emprendimientos cerca de la UMSS

Proyecto de clasificación binaria que usa secuencias de afluencia peatonal y características del entorno, junto con el tipo de emprendimiento, para estimar si una ubicación cercana a la Universidad Mayor de San Simón (Cochabamba, Bolivia) es una buena zona. La implementación usa TensorFlow/Keras, NumPy y `openpyxl`; **no usa pandas**.

> **Estado de los resultados:** el barrido completo no se ejecutó, por lo que faltan las repeticiones y comparaciones solicitadas. Sí se ejecutó una corrida exploratoria de la configuración base para verificar la ruta de entrenamiento. El intérprete de terminal Python 3.13.8 no tiene TensorFlow/Matplotlib; el intérprete seleccionado por Pylance (Python 3.14.3, TensorFlow 2.22.0-rc0, NumPy 2.5.3 y Matplotlib 3.11.2) sí los tiene y solo expone CPU. Ese entorno difiere de los límites de `requirements.txt`; sus métricas se muestran como piloto, no como resultado reproducible ni como selección de hiperparámetros. No se inventan comparaciones ni curvas.

## Índice

- [Estructura y ejecución](#estructura-y-ejecución)
- [Cómo trabajan Keras y TensorFlow con estos datos](#cómo-trabajan-keras-y-tensorflow-con-estos-datos)
- [Metodología de las pruebas](#metodología-de-las-pruebas)
- [Modificación de semilla](#modificación-de-semilla)
- [Modificación de unidades de la LSTM](#modificación-de-unidades-de-la-lstm)
- [Modificación del Dropout](#modificación-del-dropout)
- [Modificación de la tasa de aprendizaje](#modificación-de-la-tasa-de-aprendizaje)
- [Modificación del tamaño de lote](#modificación-del-tamaño-de-lote)
- [Modificación de épocas y EarlyStopping](#modificación-de-épocas-y-earlystopping)
- [Modificación del tipo de capa recurrente](#modificación-del-tipo-de-capa-recurrente)
- [Normalización de las variables](#normalización-de-las-variables)
- [Modificación de activation: tanh](#modificación-de-activation-tanh)
- [Modificación de recurrent_activation](#modificación-de-recurrent_activation)
- [Modificación del umbral de decisión](#modificación-del-umbral-de-decisión)
- [Resumen final](#resumen-final)
- [Conclusiones, limitaciones y recomendaciones](#conclusiones-limitaciones-y-recomendaciones)

## Estructura y ejecución

Los archivos de entrenamiento están en [`models/`](models/):

- [`entrenar.py`](models/entrenar.py): lectura y validación del Excel, creación del modelo y función `ejecutar_experimento(**cambios)`.
- [`pruebas.py`](models/pruebas.py): ejecuta los barridos, imprime las tablas y crea un `.txt` y una gráfica por prueba en `models/resultados/`.
- [`Dataset_RNN_Negocios_UMSS.xlsx`](models/Dataset_RNN_Negocios_UMSS.xlsx): datos de entrada.

Instala las dependencias y ejecuta el script desde la raíz del proyecto:

```powershell
python -m pip install -r requirements.txt
python models\pruebas.py
```

El barrido completo realiza muchos entrenamientos (cinco repeticiones por valor, salvo la prueba de semilla) y puede tardar. Las curvas muestran el promedio por época de las repeticiones completadas para cada valor. Si un entrenamiento produce una excepción, el script la deja visible y se detiene: no sustituye un error por un resultado aparentemente válido.

La configuración base editable está al principio de [`entrenar.py`](models/entrenar.py), en `CONFIG`. La partición por zonas usa aparte la semilla fija `SEMILLA_PARTICION = 2026`.

## Cómo trabajan Keras y TensorFlow con estos datos

El Excel aporta **92 negocios**. Cada negocio se representa por cuatro observaciones temporales. En cada paso hay seis variables numéricas y una codificación one-hot de diez categorías de negocio; por tanto, con todos los campos el tensor es de forma **(negocios, 4 pasos, 16 variables)**.

```text
Excel
  92 negocios × 4 filas temporales
                  │ agrupar por id_negocio
                  ▼
X: (92, 4, 16) ──► LSTM ──► Dropout ──► Dense ──► probabilidad [0, 1]
                   t=1         t=2          t=3          t=4
                   │           │            │            │
                 Mañana     Mediodía       Tarde        Noche
                                                           │
buena_zona (0/1) ──────────────────────────────────────────┘
```

Los cuatro pasos codificados en el dataset son, en ese orden, **Mañana, Mediodía, Tarde y Noche**. La LSTM recibe los pasos secuencialmente y mantiene un estado oculto y un estado de celda. La celda transporta información relevante entre pasos; las compuertas regulan cuánto conservar, incorporar y exponer:

- **Olvido:** decide qué información previa de la celda se conserva.
- **Entrada:** decide qué información candidata se incorpora al estado de celda.
- **Salida:** decide qué parte del estado de celda se refleja en el estado oculto.

En una LSTM estándar, `recurrent_activation='sigmoid'` da valores entre 0 y 1 para las compuertas. `activation='tanh'` crea el estado candidato y transforma el estado de celda al calcular el estado oculto. De forma simplificada:

```text
f_t = sigmoid(...); i_t = sigmoid(...); o_t = sigmoid(...)
g_t = tanh(...)
c_t = f_t * c_(t-1) + i_t * g_t
h_t = o_t * tanh(c_t)
```

La salida densa final usa sigmoid para producir una probabilidad de clase positiva. La pérdida `binary_crossentropy` compara esa probabilidad con la etiqueta `buena_zona` (0 o 1): penaliza más las predicciones seguras que se equivocan. Adam estima actualizaciones de los pesos usando los gradientes y su promedio móvil de primer y segundo momento. La **retropropagación a través del tiempo** (BPTT) propaga el error desde la salida hacia atrás por los cuatro pasos recurrentes y ajusta los pesos compartidos.

Las semillas actúan en distintos puntos: inicialización de pesos, aleatoriedad del orden de los lotes (`shuffle=True`) y máscaras de Dropout. También se fija la aleatoriedad de Python, NumPy y Keras. La **partición de entrenamiento/validación no usa la semilla de cada modelo**: se calcula una sola vez con NumPy, mediante `SEMILLA_PARTICION`, y mantiene todas las filas de cada `zona_id` juntas. Esto evita que el mismo entorno aparezca a la vez en ambos conjuntos.

## Metodología de las pruebas

- Se mide en una partición fija, agrupada por `zona_id`, con 58 negocios para entrenamiento y 34 para validación en la partición comprobada. No se mezclan las filas de una misma zona entre ambos conjuntos.
- Cada prueba cambia solo el parámetro indicado; el resto conserva `CONFIG`. Los barridos normales usan las cinco semillas de repetición **42, 43, 44, 45 y 46**, idénticas entre valores (comparación pareada). La prueba de semilla usa una ejecución por semilla: **0, 1, 42, 12345 y 2147483647**.
- Se reportan exactitud, precisión, recall, F1, pérdida de validación tras restaurar los mejores pesos (si se usa EarlyStopping), épocas realmente entrenadas y segundos de entrenamiento. Las tablas dan media y desviación estándar muestral (`ddof=1`) por valor. Para la prueba de semilla, la variación se resume entre las cinco semillas.
- El criterio para recomendar un valor es el F1 medio de validación, su estabilidad entre repeticiones y el tiempo, no el máximo aislado. La validación no es un conjunto de prueba independiente para una decisión final de despliegue.
- Para `activation` y `recurrent_activation`, además de métricas, se grafican pérdida y exactitud de entrenamiento y validación. Un valor que produzca NaN, una excepción o curvas inestables debe reportarse como tal, no ocultarse.

Corrida exploratoria real, ejecutada una sola vez con la configuración base y partición descrita; **no** equivale a cinco repeticiones y no permite concluir que los valores base sean mejores:

```text
metrics: {'exactitud': 0.6470588235294118, 'precision': 0.6666666666666666, 'recall': 0.6666666666666666, 'f1': 0.6666666666666666, 'perdida_final': 0.5815510749816895, 'epocas': 23, 'tiempo_segundos': 11.74602409999352}
baseline seconds: 26.213
history keys: ['accuracy', 'loss', 'val_accuracy', 'val_loss']
```

En las siguientes secciones, **“Salida” identifica el resultado pendiente del barrido**, no una medición que se haya hecho. No se pegó ninguna comparación inventada. `pruebas.py` guardará la salida auténtica en el `.txt` indicado; tras correrlo se puede copiar ese contenido íntegro en el bloque correspondiente. Las imágenes enlazadas aparecerán al terminar correctamente cada prueba.

### Modificación de semilla

- **Qué se modifica y para qué sirve**
  Cambia la semilla de Python, NumPy y TensorFlow/Keras para observar cuánto depende el entrenamiento de su aleatoriedad. La semilla de partición permanece fija e independiente.

- **Código donde se cambia**

  ```python
  # CONFIG base: semilla = 42
  # Valores probados: 0, 1, 42, 12345 y 2147483647
  ejecutar_experimento(semilla=0)           # nuevo: 0
  ejecutar_experimento(semilla=1)           # nuevo: 1
  ejecutar_experimento(semilla=42)          # recomendado por convención; base
  ejecutar_experimento(semilla=12345)       # nuevo: 12345
  ejecutar_experimento(semilla=2147483647)  # nuevo: extremo alto
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE: no se ejecutaron las cinco semillas de esta comparación.
  Salida real que se debe pegar aquí: contenido de models/resultados/semillas.txt
  La única corrida real disponible es el piloto base 42 mostrado arriba (n=1; no comparar).
  Valores del archivo: 0, 1, 42 (recomendada), 12345, 2147483647.
  El archivo incluirá una fila de métricas por semilla y la variación del F1.
  ```

- **Qué pasa**
  Cada semilla cambia la inicialización de pesos, el barajado de lotes y el Dropout; la partición sigue igual. Ninguna semilla es “mejor” por sí misma. Elegir la que dio el F1 más alto en esta validación sería seleccionar por azar y sobreajustar la decisión al conjunto de validación; es más defendible fijar una semilla convencional y reportar la variación entre semillas.

- **Mejor valor y por qué**
  No se puede determinar una semilla ganadora sin ejecutar las mediciones. **42 es la base convencional, no una semilla con superioridad estadística demostrada**. Conviene conservarla para reproducibilidad y comunicar el promedio y la desviación entre semillas.

  ![Curvas de pérdida y exactitud por semilla](models/resultados/semillas_curvas.png)

### Modificación de unidades de la LSTM

- **Qué se modifica y para qué sirve**
  Cambia el número de unidades recurrentes, es decir, el ancho de los estados oculto y de celda. Más unidades aumentan la capacidad y el costo, pero con pocos datos también pueden facilitar sobreajuste.

- **Código donde se cambia**

  ```python
  # CONFIG base: unidades = 32
  ejecutar_experimento(unidades=32)   # base
  ejecutar_experimento(unidades=64)   # más alto
  ejecutar_experimento(unidades=16)   # más bajo
  ejecutar_experimento(unidades=128)  # extremo alto
  ejecutar_experimento(unidades=8)    # extremo bajo
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/unidades.txt (cinco repeticiones por valor):
  32, 64, 16, 128, 8.
  ```

- **Qué pasa**
  Un estado más ancho puede representar más patrones temporales; también multiplica parámetros y puede hacer el ajuste más lento o variable. La elección se evaluará observando F1 medio y dispersión, además del tiempo, no solo el resultado de una repetición.

- **Mejor valor y por qué**
  **Pendiente de experimento**: 32 es el punto base y no se declara ganador sin la salida real. Un tamaño menor podría ser preferible si ofrece F1 similar con menor variación y costo; uno mayor solo si la mejora se repite y no sugiere sobreajuste.

  ![Curvas de pérdida y exactitud por unidades](models/resultados/unidades_curvas.png)

### Modificación del Dropout

- **Qué se modifica y para qué sirve**
  Cambia la fracción de activaciones que la capa Dropout posterior a la capa recurrente pone a cero durante entrenamiento. Se explora la regularización, manteniendo el Dropout desactivado durante evaluación.

- **Código donde se cambia**

  ```python
  # CONFIG base: dropout = 0.3
  ejecutar_experimento(dropout=0.3)  # base
  ejecutar_experimento(dropout=0.5)  # más alto
  ejecutar_experimento(dropout=0.1)  # más bajo
  ejecutar_experimento(dropout=0.7)  # extremo alto
  ejecutar_experimento(dropout=0.0)  # extremo bajo, sin Dropout
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/dropout.txt (cinco repeticiones por valor):
  0.3, 0.5, 0.1, 0.7, 0.0.
  ```

- **Qué pasa**
  El Dropout introduce ruido regularizador en entrenamiento. Cero no regulariza; una tasa excesiva puede eliminar demasiada señal y dificultar el ajuste. La dispersión permitirá distinguir una diferencia consistente de la variabilidad causada por las máscaras aleatorias.

- **Mejor valor y por qué**
  **Pendiente de experimento**: 0.3 es el valor base, no un ganador medido. Se recomendará el valor cuyo F1 medio y estabilidad sean mejores sin pagar tiempo o pérdida de capacidad innecesarios.

  ![Curvas de pérdida y exactitud por Dropout](models/resultados/dropout_curvas.png)

### Modificación de la tasa de aprendizaje

- **Qué se modifica y para qué sirve**
  Cambia el tamaño de las actualizaciones de Adam sobre los pesos. Tasas grandes pueden avanzar rápido pero oscilar o divergir; tasas pequeñas suelen necesitar más pasos para converger.

- **Código donde se cambia**

  ```python
  # CONFIG base: learning_rate = 0.001
  ejecutar_experimento(learning_rate=0.001)   # base
  ejecutar_experimento(learning_rate=0.01)    # más alto
  ejecutar_experimento(learning_rate=0.0001)  # más bajo
  ejecutar_experimento(learning_rate=0.1)     # extremo alto
  ejecutar_experimento(learning_rate=0.00001) # extremo bajo
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/learning_rate.txt (cinco repeticiones por valor):
  0.001, 0.01, 0.0001, 0.1, 0.00001.
  ```

- **Qué pasa**
  Adam adapta cada actualización con estimaciones de momentos, pero sigue dependiendo de `learning_rate`. En tasas altas se debe revisar especialmente la estabilidad de la pérdida y posibles valores no finitos; en tasas bajas, si el presupuesto de épocas basta para aprender.

- **Mejor valor y por qué**
  **Pendiente de experimento**: 0.001 es el punto base habitual de Adam, no un ganador observado aquí. Se preferirá una tasa que alcance buen F1 de forma estable sin curvas divergentes ni un costo de convergencia innecesario.

  ![Curvas de pérdida y exactitud por tasa de aprendizaje](models/resultados/learning_rate_curvas.png)

### Modificación del tamaño de lote

- **Qué se modifica y para qué sirve**
  Cambia cuántos negocios contribuyen a cada actualización de gradiente. Lotes pequeños actualizan con más frecuencia y más ruido; lotes grandes suavizan la estimación, con distinto uso de memoria y tiempo.

- **Código donde se cambia**

  ```python
  # CONFIG base: batch_size = 16
  ejecutar_experimento(batch_size=16)       # base
  ejecutar_experimento(batch_size=32)       # más alto
  ejecutar_experimento(batch_size=8)        # más bajo
  ejecutar_experimento(batch_size="full")   # todos los negocios de entrenamiento
  ejecutar_experimento(batch_size=4)        # lote pequeño
  ejecutar_experimento(batch_size=1)        # extremo pequeño
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/batch_size.txt (cinco repeticiones por valor):
  16, 32, 8, todo el conjunto de entrenamiento, 4, 1.
  ```

- **Qué pasa**
  Con 58 negocios en entrenamiento, `"full"` se traduce a un lote de 58. Los tamaños pequeños hacen más actualizaciones por época y pueden incrementar el ruido; `"full"` hace una sola actualización por época. El número de épocas no equivale al mismo número de actualizaciones cuando cambia el lote.

- **Mejor valor y por qué**
  **Pendiente de experimento**: 16 es la base, no un resultado ganador. Se compararán F1 y variación junto al tiempo; el tamaño más rápido no necesariamente generaliza mejor.

  ![Curvas de pérdida y exactitud por tamaño de lote](models/resultados/batch_size_curvas.png)

### Modificación de épocas y EarlyStopping

- **Qué se modifica y para qué sirve**
  Compara presupuestos de épocas y el criterio de parada anticipada por `val_loss`, con paciencia de 10 épocas. El caso de 300 épocas desactiva EarlyStopping para observar el entrenamiento prolongado.

- **Código donde se cambia**

  ```python
  # CONFIG base: epochs = 100, patience = 10
  ejecutar_experimento(epochs=100, patience=10)  # base
  ejecutar_experimento(epochs=300, patience=None) # sin EarlyStopping
  ejecutar_experimento(epochs=20, patience=10)
  ejecutar_experimento(epochs=5, patience=10)
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/epochs.txt (cinco repeticiones por valor):
  100/paciencia 10, 300/sin parada anticipada, 20/paciencia 10, 5/paciencia 10.
  La tabla informa las épocas realmente entrenadas.
  ```

- **Qué pasa**
  Los límites de 5 y 20 pueden terminar antes de que el modelo converja. Con 100, EarlyStopping puede detener antes del máximo y restaura los pesos de menor `val_loss`. El caso 300 siempre usa su presupuesto completo salvo error; la validación puede empeorar aunque la pérdida de entrenamiento siga bajando.

- **Mejor valor y por qué**
  **Pendiente de experimento**. La base (100 y paciencia 10) equilibra presupuesto y parada por validación, pero solo se recomienda si las repeticiones muestran rendimiento estable. Más épocas no significan automáticamente mejor generalización.

  ![Curvas de pérdida y exactitud por épocas](models/resultados/epochs_curvas.png)

### Modificación del tipo de capa recurrente

- **Qué se modifica y para qué sirve**
  Compara tres mecanismos recurrentes: SimpleRNN, GRU y LSTM. Se mantienen los mismos datos, partición y parámetros comunes para aislar el tipo de capa.

- **Código donde se cambia**

  ```python
  # CONFIG base: tipo_capa = "LSTM"
  ejecutar_experimento(tipo_capa="LSTM")       # base
  ejecutar_experimento(tipo_capa="GRU")
  ejecutar_experimento(tipo_capa="SimpleRNN")
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/tipo_capa.txt (cinco repeticiones por valor):
  LSTM, GRU, SimpleRNN.
  ```

- **Qué pasa**
  SimpleRNN tiene una transición más sencilla y puede tener más dificultad para retener dependencias; GRU y LSTM incorporan compuertas. La LSTM tiene más estructura y potencialmente más parámetros que una GRU, por lo que también se mide el tiempo y la variabilidad.

- **Mejor valor y por qué**
  **Pendiente de experimento**: LSTM es la base del proyecto, no una ganadora demostrada. GRU puede ser preferible si obtiene métricas comparables con menor costo; SimpleRNN puede bastar si no se necesita la capacidad adicional.

  ![Curvas de pérdida y exactitud por tipo de capa](models/resultados/tipo_capa_curvas.png)

### Normalización de las variables

- **Qué se modifica y para qué sirve**
  Compara normalizar las seis variables numéricas con estadísticas calculadas exclusivamente sobre el conjunto de entrenamiento o dejarlas en sus escalas originales. La codificación one-hot del tipo se conserva en ambos casos.

- **Código donde se cambia**

  ```python
  # CONFIG base: normalizar = True
  ejecutar_experimento(normalizar=True)   # base: normaliza
  ejecutar_experimento(normalizar=False)  # nuevo: escala original
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/normalizar.txt (cinco repeticiones por valor):
  con normalización, sin normalizar.
  ```

- **Qué pasa**
  La normalización centra y escala cada variable numérica usando únicamente los negocios de entrenamiento, evitando filtrar estadísticas de validación. Sin normalizar, las magnitudes de distancias, conteos y porcentajes pueden diferir y afectar las actualizaciones de la red.

- **Mejor valor y por qué**
  **Pendiente de experimento**: normalizar es la base y suele facilitar la optimización cuando las escalas difieren, pero la recomendación para este dataset debe confirmarse con resultados repetidos.

  ![Curvas de pérdida y exactitud por normalización](models/resultados/normalizar_curvas.png)

### Modificación de activation: tanh

- **Qué se modifica y para qué sirve**
  `activation` de la LSTM se aplica al candidato de estado y a la transformación del estado de celda que participa en la salida. Se comparan seis funciones para comprobar estabilidad y capacidad de aprendizaje.

- **Código donde se cambia**

  ```python
  # CONFIG base:
  # LSTM(units, activation="tanh", recurrent_activation="sigmoid")
  ejecutar_experimento(activation="tanh")     # base
  ejecutar_experimento(activation="relu")
  ejecutar_experimento(activation="sigmoid")
  ejecutar_experimento(activation="linear")
  ejecutar_experimento(activation="softsign")
  ejecutar_experimento(activation="elu")
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/activation.txt (cinco repeticiones por valor):
  tanh, relu, sigmoid, linear, softsign, elu.
  Métricas: tabla del archivo. Curvas: models/resultados/activation_curvas.png.
  ```

- **Qué pasa**
  La tangente hiperbólica se define como `tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))` y su rango es **(-1, 1)**. Produce un candidato de memoria acotado y centrado en cero; también comprime el estado de celda al formar la salida. Su derivada es `1 - tanh(x)^2`: permite gradientes útiles cerca de cero, pero se aproxima a cero cuando la entrada satura en magnitud. ReLU no acota la salida positiva; sigmoid restringe a (0,1) y no está centrada en cero; linear no acota; softsign sí acota suavemente; ELU permite valores negativos y positivos.

  Se deben inspeccionar las curvas de entrenamiento y validación, la pérdida final y las épocas. Valores no finitos o una curva inestable se reportarán literalmente en el archivo generado. Algunas combinaciones personalizadas de activaciones pueden impedir que Keras use el kernel fusionado **cuDNN** de GPU, cuando la instalación tiene GPU compatible; esto puede reducir la velocidad respecto a la configuración compatible. No se presupone que una combinación concreta haya usado cuDNN en este entorno.

- **Mejor valor y por qué**
  **Pendiente de resultados ejecutados**. `tanh` es la elección estándar para el candidato y la salida de una LSTM porque conserva señales con signo en un rango acotado, junto con compuertas sigmoid que regulan información entre 0 y 1. Los resultados empíricos y las curvas deben confirmar que es apropiada aquí; no se atribuye una victoria medida.

  ![Curvas de pérdida y exactitud por activation](models/resultados/activation_curvas.png)

### Modificación de recurrent_activation

- **Qué se modifica y para qué sirve**
  Cambia la función que transforma las señales internas de las compuertas. En LSTM afecta las compuertas de olvido, entrada y salida; `activation` del candidato y la salida de celda queda fija en `tanh`.

- **Código donde se cambia**

  ```python
  # CONFIG base:
  # LSTM(units, activation="tanh", recurrent_activation="sigmoid")
  ejecutar_experimento(recurrent_activation="sigmoid")      # base
  ejecutar_experimento(recurrent_activation="hard_sigmoid")
  ejecutar_experimento(recurrent_activation="tanh")
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/recurrent_activation.txt (cinco repeticiones por valor):
  sigmoid, hard_sigmoid, tanh.
  Métricas: tabla del archivo. Curvas: models/resultados/recurrent_activation_curvas.png.
  ```

- **Qué pasa**
  Sigmoid produce compuertas suaves en (0,1), una interpretación directa de cuánto dejar pasar. `hard_sigmoid` aproxima esa compuerta con una función por tramos. `tanh` permite compuertas negativas además de positivas; eso cambia la operación de enmascaramiento habitual y puede modificar la dinámica y los gradientes. Se compararán convergencia, dispersión y valores no finitos. Keras/cuDNN pueden dejar de usar una ruta optimizada si la activación recurrente no cumple los requisitos del kernel; la ejecución concreta debe comprobarse en el entorno GPU.

- **Mejor valor y por qué**
  **Pendiente de resultados ejecutados**. Sigmoid es la opción estándar para compuertas porque expresa retención/flujo entre cero y uno. Una alternativa solo se recomendaría si las repeticiones muestran una mejora estable y no compromete convergencia o tiempo.

  ![Curvas de pérdida y exactitud por recurrent_activation](models/resultados/recurrent_activation_curvas.png)

### Modificación del umbral de decisión

- **Qué se modifica y para qué sirve**
  Cambia el corte que convierte la probabilidad del modelo en clase 0 o 1; no modifica el entrenamiento ni sus pesos. Permite observar el compromiso entre falsos positivos y falsos negativos en validación.

- **Código donde se cambia**

  ```python
  # CONFIG base: umbral = 0.5
  ejecutar_experimento(umbral=0.5)  # base
  ejecutar_experimento(umbral=0.7)  # más alto
  ejecutar_experimento(umbral=0.3)  # más bajo
  ```

- **Salida**

  ```text
  BARRIDO COMPLETO PENDIENTE; no se han medido comparaciones para estos valores.
  Pegar la salida real de models/resultados/umbral.txt (cinco repeticiones por valor):
  0.5, 0.7, 0.3.
  ```

- **Qué pasa**
  Un umbral mayor exige más confianza para predecir la clase positiva y normalmente reduce positivos predichos; uno menor los aumenta. Por ello, precision y recall pueden moverse en sentidos distintos. Como el umbral no cambia la probabilidad ni la pérdida, esta prueba informa métricas clasificadas con diferentes cortes sobre los modelos repetidos.

- **Mejor valor y por qué**
  **Pendiente de experimento**. Se elegirá según el F1 medio, su dispersión y el costo real de los errores. Si el negocio prefiere evitar falsos negativos o falsos positivos, la decisión puede diferir del umbral con F1 más alto.

  ![Curvas de pérdida y exactitud por umbral](models/resultados/umbral_curvas.png)

## Resumen final

No hay todavía resultados de los barridos completos, así que los ganadores quedan deliberadamente sin determinar. Los valores base siguientes son la configuración inicial para reproducir los experimentos, **no recomendaciones probadas**.

| Prueba | Valor base | Mejor valor experimental |
|---|---:|---|
| Semilla | 42 | No determinado; reportar variación entre 0, 1, 42, 12345 y 2147483647 |
| Unidades LSTM | 32 | Pendiente |
| Dropout | 0.3 | Pendiente |
| Tasa de aprendizaje | 0.001 | Pendiente |
| Tamaño de lote | 16 | Pendiente |
| Épocas / EarlyStopping | 100 / paciencia 10 | Pendiente |
| Tipo de capa | LSTM | Pendiente |
| Normalización | Sí | Pendiente |
| `activation` | `tanh` | Pendiente |
| `recurrent_activation` | `sigmoid` | Pendiente |
| Umbral | 0.5 | Pendiente |

Al completar el barrido, actualizar esta tabla usando las medias y desviaciones estándar de los archivos `models/resultados/*.txt`; no elegir por la mejor ejecución individual.

## Conclusiones, limitaciones y recomendaciones

- El conjunto es pequeño: **92 negocios** agrupados en 14 zonas; la validación fija contiene 34 negocios. Una sola partición puede hacer que las métricas dependan de qué zonas quedaron fuera.
- La mayoría de los campos son estimados y la etiqueta `buena_zona` deriva de ventas y años de operación. Por tanto, el modelo reproduce esa regla/etiqueta, no una medición independiente de éxito futuro. Puede aprender sesgos o errores de las estimaciones y de la definición de “buena zona”.
- Los resultados de esta validación no demuestran causalidad, rentabilidad ni capacidad de generalizar a otros barrios o periodos. No deben interpretarse como garantía comercial.
- Para una evaluación más robusta, recopilar más negocios y medidas observadas, documentar la creación de la etiqueta, y reservar una evaluación independiente por zona (o validación cruzada agrupada) antes de elegir el modelo final. Ajustar el umbral solo con validación y medir una vez en datos no usados para selección.
- Al ejecutar, conservar todos los archivos de salida, informar media y desviación estándar y explicar fallos o NaN explícitamente. No declarar un ganador si las diferencias son pequeñas frente a la variación entre repeticiones.
