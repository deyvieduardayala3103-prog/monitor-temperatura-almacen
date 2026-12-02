"""
entrenar.py - Monitor de temperatura del almacén (SENATI PIAD-530)
Autor: Deyvi Eduard Ayala Soto

1. Genera lecturas simuladas de temperatura (°C).
2. Etiqueta: 0 = NORMAL (< 25,0 °C), 1 = ALERTA (>= 25,0 °C).
3. Separa entrenamiento (80 %) y evaluación (20 %).
4. Entrena un clasificador pequeño con Keras.
5. Lo convierte a TensorFlow Lite y guarda modelo.tflite.
"""
import os

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except Exception as error:          # DLL bloqueada, numpy incompatible, etc.
    raise SystemExit(
        "\nNo se pudo cargar TensorFlow en esta PC:\n  " + str(error) +
        "\n\nWindows bloquea TensorFlow o sus librerías no son compatibles en esta PC.\nEntrene el modelo en Google Colab con "
        "entrenar_en_colab.ipynb y copie modelo.tflite a esta carpeta.\n"
        "monitor.py funciona igual con el intérprete TFLite en NumPy.")

UMBRAL = 25.0          # regla del ejercicio
CENTRO = 25.0          # para normalizar la entrada
ESCALA = 5.0
SEMILLA = 42

np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)

# ---------------- 1. Lecturas simuladas ----------------
# 1500 lecturas en todo el rango del almacén y 500 cerca del umbral,
# para que el modelo aprenda bien la frontera de 25,0 °C.
generales = np.random.uniform(15.0, 35.0, 1500)
cercanas = np.random.uniform(24.0, 26.0, 500)
temperaturas = np.round(np.concatenate([generales, cercanas]), 1)

# ---------------- 2. Etiquetas ----------------
etiquetas = (temperaturas >= UMBRAL).astype(np.float32)

datos = pd.DataFrame({"temperatura": temperaturas, "etiqueta": etiquetas})
datos.to_csv("lecturas_simuladas.csv", index=False)
print(f"Lecturas generadas: {len(datos)}  |  NORMAL: {int((etiquetas == 0).sum())}"
      f"  |  ALERTA: {int((etiquetas == 1).sum())}")

# ---------------- 3. Entrenamiento / evaluación ----------------
indices = np.random.permutation(len(datos))
corte = int(len(datos) * 0.8)
ent, eva = indices[:corte], indices[corte:]

x = ((temperaturas - CENTRO) / ESCALA).astype(np.float32).reshape(-1, 1)
x_ent, y_ent = x[ent], etiquetas[ent]
x_eva, y_eva = x[eva], etiquetas[eva]

# ---------------- 4. Clasificador ----------------
modelo = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),   # puntaje 0..1
])
modelo.compile(optimizer=tf.keras.optimizers.Adam(0.01),
               loss="binary_crossentropy", metrics=["accuracy"])
modelo.fit(x_ent, y_ent, epochs=150, batch_size=32, verbose=0)

perdida, exactitud = modelo.evaluate(x_eva, y_eva, verbose=0)
print(f"Evaluación -> pérdida: {perdida:.4f}  |  exactitud: {exactitud * 100:.2f} %")

# ---------------- 5. Conversión a TensorFlow Lite ----------------
convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
modelo_tflite = convertidor.convert()
with open("modelo.tflite", "wb") as f:
    f.write(modelo_tflite)

print(f"modelo.tflite guardado  |  tamaño: {os.path.getsize('modelo.tflite')} bytes")
