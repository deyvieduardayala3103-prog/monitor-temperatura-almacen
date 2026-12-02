# Monitor de temperatura del almacén

**SENATI · PIAD-530 Seminario de Complementación Práctica II · HT-04**
Autor: **Deyvi Eduard Ayala Soto** · Ingeniería de Software con IA · Huánuco

Monitor en Python que muestra la temperatura de las zonas **Recepción**, **Almacenamiento** y **Despacho** de un almacén. Usa un modelo de **TensorFlow Lite** para decidir si la lectura es **NORMAL** o **ALERTA** y dibuja un panel con **OpenCV**. La regla de referencia es: **ALERTA desde 25,0 °C**.

![Dashboard](evidencias/dashboard_final.png)

## Archivos

| Archivo | Descripción |
|---|---|
| `entrenar.py` | Genera 2000 lecturas simuladas, entrena un clasificador (Dense 8 → Dense 1) y lo convierte a `modelo.tflite` |
| `monitor.py` | Carga `modelo.tflite`, obtiene el puntaje y dibuja el panel OpenCV (puntaje ≥ 0,5 → ALERTA) |
| `modelo.tflite` | Modelo convertido (1820 bytes, 25 parámetros) |
| `entrenar_en_colab.ipynb` | Cuaderno para entrenar en Google Colab si la PC bloquea TensorFlow |
| `historial_monitor.csv` | Historial generado por el monitor |
| `Lecturas_del_almacen.csv` | Historial exportado desde el tablero web de la clase |
| `evidencias/` | Imágenes del panel guardadas por `monitor.py` |

## Instalación (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Se usan **opencv-python 4.10** y **numpy 1.26**, porque en la PC del instituto Windows bloquea las DLL de OpenCV 5.1 y de TensorFlow. Si TensorFlow no carga, `monitor.py` usa automáticamente un **intérprete TFLite escrito en NumPy** que lee el mismo `modelo.tflite`.

## Uso

```powershell
.\.venv\Scripts\python.exe monitor.py --basico            # primer diseño (lectura fija)
.\.venv\Scripts\python.exe monitor.py --regla --pruebas   # segundo diseño con la regla 25,0 °C
.\.venv\Scripts\python.exe monitor.py --pruebas           # 5 lecturas con el modelo TFLite
.\.venv\Scripts\python.exe monitor.py --demo              # dashboard con las tres zonas
.\.venv\Scripts\python.exe monitor.py                     # modo interactivo
```

**Teclas:** `R / A / D` o `TAB` elegir zona · escribir la temperatura · `ENTER` registrar · `N` nueva lectura · `ESPACIO` siguiente prueba · `Q / ESC` salir.

## Resultados

| Temperatura | Esperado | Puntaje | Mostrado |
|---|---|---|---|
| 23,0 °C | NORMAL | 0,0000 | NORMAL |
| 24,9 °C | NORMAL | 0,0041 | NORMAL |
| 25,0 °C | ALERTA | 0,9957 | ALERTA |
| 25,1 °C | ALERTA | 1,0000 | ALERTA |
| 25,3 °C | ALERTA | 1,0000 | ALERTA |

Las cinco lecturas coinciden con la regla de 25,0 °C.
