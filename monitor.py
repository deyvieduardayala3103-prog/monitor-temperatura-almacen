"""
monitor.py - Monitor de temperatura del almacén (SENATI PIAD-530)
Autor: Deyvi Eduard Ayala Soto

Carga modelo.tflite con el intérprete de TensorFlow Lite, recibe la zona y
la temperatura simulada, obtiene el puntaje y dibuja el panel con OpenCV.
  puntaje >= 0,5  -> ALERTA (rojo)
  puntaje <  0,5  -> NORMAL (verde)

Uso:
  python monitor.py                 modo interactivo: la lectura se ingresa en la ventana
                                    (R/A/D zona, temperatura, ENTER; N nueva, Q/ESC salir)
  python monitor.py --basico        primer diseño: panel con una lectura fija
  python monitor.py --regla         estados con la regla de 25,0 °C (sin modelo)
  python monitor.py --pruebas       ejecuta las cinco lecturas de la actividad
  python monitor.py --demo          dashboard con lecturas en las tres zonas
  python monitor.py --pruebas --sin-ventana   igual, solo guarda las imágenes
"""
import argparse
import time
import csv
import os
from datetime import datetime

import cv2
import numpy as np

UMBRAL = 25.0
CENTRO, ESCALA = 25.0, 5.0            # misma normalización que entrenar.py
ZONAS = ["Recepcion", "Almacenamiento", "Despacho"]
CORTO = {"Recepcion": "Recepcion", "Almacenamiento": "Almacen", "Despacho": "Despacho"}
PRUEBAS = [23.0, 24.9, 25.0, 25.1, 25.3]

ANCHO, ALTO = 760, 460
FONDO = (54, 41, 15)                  # azul oscuro (BGR), como el tablero web
BLANCO = (255, 255, 255)
GRIS = (190, 190, 190)
FUENTE = cv2.FONT_HERSHEY_SIMPLEX

# paleta del dashboard (BGR)
BG1, BG2 = (32, 18, 11), (52, 30, 20)
CARD, BORDE = (56, 34, 24), (84, 58, 42)
PISTA, PISTA2 = (78, 56, 42), (120, 98, 84)
TXT, MUTED = (248, 246, 244), (170, 152, 140)
CIAN, AMBAR = (238, 211, 34), (11, 158, 245)
VERDE, ROJO = (94, 197, 34), (68, 68, 239)


def mezclar(c1, c2, f):
    return tuple(int(a * (1 - f) + b * f) for a, b in zip(c1, c2))


# ---------------------------------------------------------------- modelo
class InterpreteNumpy:
    """Intérprete TFLite mínimo en Python puro (NumPy + paquete 'tflite').
    Se usa cuando Windows bloquea las DLL de TensorFlow. Lee modelo.tflite y
    ejecuta sus operaciones FULLY_CONNECTED y LOGISTIC, con la misma API
    que tf.lite.Interpreter (set_tensor, invoke, get_tensor)."""

    def __init__(self, model_path):
        import tflite
        buf = open(model_path, "rb").read()
        self.m = tflite.Model.GetRootAsModel(buf, 0)
        self.g = self.m.Subgraphs(0)
        self.tf = tflite
        self.valores = {}

    def allocate_tensors(self):
        for i in range(self.g.TensorsLength()):          # carga pesos y sesgos
            t = self.g.Tensors(i)
            datos = self.m.Buffers(t.Buffer()).DataAsNumpy()
            if not isinstance(datos, int) and len(datos):
                self.valores[i] = np.frombuffer(datos.tobytes(), np.float32).reshape(t.ShapeAsNumpy())

    def get_input_details(self):
        return [{"index": int(self.g.Inputs(0))}]

    def get_output_details(self):
        return [{"index": int(self.g.Outputs(0))}]

    def set_tensor(self, indice, valor):
        self.valores[indice] = np.asarray(valor, np.float32)

    def invoke(self):
        B = self.tf.BuiltinOperator
        for k in range(self.g.OperatorsLength()):
            op = self.g.Operators(k)
            c = self.m.OperatorCodes(op.OpcodeIndex())
            codigo = max(c.BuiltinCode(), c.DeprecatedBuiltinCode())
            ent = [op.Inputs(j) for j in range(op.InputsLength())]
            sal = op.Outputs(0)
            if codigo == B.FULLY_CONNECTED:
                x, w = self.valores[ent[0]], self.valores[ent[1]]
                y = x.reshape(-1, w.shape[1]) @ w.T                 # capa densa
                if len(ent) > 2 and ent[2] >= 0:
                    y = y + self.valores[ent[2]]                    # sesgo
                opc = self.tf.FullyConnectedOptions()
                tabla = op.BuiltinOptions()
                opc.Init(tabla.Bytes, tabla.Pos)
                if opc.FusedActivationFunction() == self.tf.ActivationFunctionType.RELU:
                    y = np.maximum(y, 0)
                self.valores[sal] = y.astype(np.float32)
            elif codigo == B.LOGISTIC:
                self.valores[sal] = 1 / (1 + np.exp(-np.clip(self.valores[ent[0]], -60, 60)))
            elif codigo == B.RELU:
                self.valores[sal] = np.maximum(self.valores[ent[0]], 0)
            elif codigo == B.RESHAPE:
                self.valores[sal] = self.valores[ent[0]]
            else:
                raise NotImplementedError(f"Operación TFLite no soportada: {codigo}")

    def get_tensor(self, indice):
        return self.valores[indice]


MOTOR = "TFLite"


def cargar_interprete(ruta="modelo.tflite"):
    """Carga el modelo TFLite y reserva la memoria de sus tensores.
    Orden: LiteRT -> TensorFlow -> intérprete NumPy (sin DLL)."""
    global MOTOR
    if not os.path.exists(ruta):
        raise SystemExit("No existe modelo.tflite. Ejecute primero entrenar.py (o use el de Colab).")
    try:
        from ai_edge_litert.interpreter import Interpreter   # runtime ligero (opcional)
        MOTOR = "LiteRT"
    except Exception:
        try:
            import tensorflow as tf                          # puede fallar si Windows bloquea la DLL
            Interpreter = tf.lite.Interpreter
            MOTOR = "TF Lite"
        except Exception:                                # DLL bloqueada, numpy incompatible, etc.
            print("Aviso: TensorFlow no se pudo cargar; se usa el intérprete TFLite en NumPy.")
            Interpreter = InterpreteNumpy
            MOTOR = "TFLite NumPy"
    interprete = Interpreter(model_path=ruta)
    interprete.allocate_tensors()
    return interprete


def predecir(interprete, temperatura):
    """Devuelve el puntaje (0..1) que da el modelo para una temperatura."""
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    x = np.array([[(temperatura - CENTRO) / ESCALA]], dtype=np.float32)  # normaliza
    interprete.set_tensor(entrada["index"], x)      # coloca el dato de entrada
    interprete.invoke()                             # ejecuta la inferencia
    return float(interprete.get_tensor(salida["index"])[0][0])


def estado_por_puntaje(puntaje):
    return "ALERTA" if puntaje >= 0.5 else "NORMAL"


def estado_por_regla(temperatura):
    return "ALERTA" if temperatura >= UMBRAL else "NORMAL"


# ---------------------------------------------------------------- dibujo
def texto(img, txt, pos, escala=0.6, color=BLANCO, grosor=1):
    cv2.putText(img, txt, pos, FUENTE, escala, color, grosor, cv2.LINE_AA)


def grados(img, txt, pos, escala, color, grosor):
    """Escribe 'xx.x' seguido del símbolo ° (dibujado como círculo) y 'C'."""
    texto(img, txt, pos, escala, color, grosor)
    (w, h), _ = cv2.getTextSize(txt, FUENTE, escala, grosor)
    r = max(3, int(escala * 4))
    cx, cy = pos[0] + w + r + 3, pos[1] - h + r
    cv2.circle(img, (cx, cy), r, color, max(1, grosor // 2), cv2.LINE_AA)
    texto(img, "C", (cx + r + 4, pos[1]), escala, color, grosor)


def panel_basico(zona, temperatura):
    """PRIMER DISEÑO: título + zona + temperatura."""
    img = np.full((ALTO, ANCHO, 3), FONDO, dtype=np.uint8)     # lienzo 760 x 460
    texto(img, "Monitor de temperatura del almacen", (30, 60), 0.95, BLANCO, 2)
    cv2.line(img, (30, 80), (ANCHO - 30, 80), GRIS, 1)
    texto(img, f"Zona: {zona}", (30, 140), 0.8, GRIS, 2)
    grados(img, f"{temperatura:.1f}", (30, 260), 3.0, BLANCO, 6)
    texto(img, "Q / ESC: cerrar   (haga clic en la ventana antes de presionar)",
          (30, ALTO - 25), 0.5, GRIS, 1)
    return img


def panel_completo(zona, temperatura, estado, puntaje, historial, modo, ms=None,
                   ayuda="[N] nueva lectura   [Q / ESC] salir"):
    """SEGUNDO DISEÑO: dashboard oscuro con gauge, zonas, tendencia,
    historial y puntaje del modelo. Se dibuja al doble de resolución y se
    reduce con INTER_AREA para que los bordes queden suaves."""
    S = 2                                             # superesmuestreo
    W, H = 1280, 720
    img = np.zeros((H * S, W * S, 3), dtype=np.uint8)

    # fondo con degradado vertical
    for y in range(H * S):
        a = y / (H * S)
        img[y, :] = [int(BG1[i] * (1 - a) + BG2[i] * a) for i in range(3)]

    def s(v):
        return int(round(v * S))

    def txt(t, x, y, tam, color=TXT, grosor=1, fuente=cv2.FONT_HERSHEY_DUPLEX, centro=False, der=False):
        (w, _), _ = cv2.getTextSize(t, fuente, tam * S, grosor * S)
        px = s(x) - w // 2 if centro else (s(x) - w if der else s(x))
        cv2.putText(img, t, (px, s(y)), fuente, tam * S, color, grosor * S, cv2.LINE_AA)
        return w / S

    def caja(x1, y1, x2, y2, r, color, borde=None):
        x1, y1, x2, y2, r = s(x1), s(y1), s(x2), s(y2), s(r)
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        if borde is not None:
            for (p1, p2) in (((x1 + r, y1), (x2 - r, y1)), ((x1 + r, y2), (x2 - r, y2)),
                             ((x1, y1 + r), (x1, y2 - r)), ((x2, y1 + r), (x2, y2 - r))):
                cv2.line(img, p1, p2, borde, S, cv2.LINE_AA)
            for (cx, cy, ang) in ((x1 + r, y1 + r, 180), (x2 - r, y1 + r, 270),
                                  (x2 - r, y2 - r, 0), (x1 + r, y2 - r, 90)):
                cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, borde, S, cv2.LINE_AA)

    def tarjeta(x1, y1, x2, y2, titulo=None):
        caja(x1, y1, x2, y2, 16, CARD, BORDE)
        if titulo:
            txt(titulo, x1 + 22, y1 + 34, 0.5, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)

    def pastilla(t, x, y, color, tam=0.48):
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, tam * S, S)
        ancho = w / S + 26
        tenue = tuple(int(c * 0.28 + CARD[i] * 0.72) for i, c in enumerate(color))
        caja(x, y - 18, x + ancho, y + 8, 13, tenue)
        cv2.circle(img, (s(x + 11), s(y - 5)), s(4), color, -1, cv2.LINE_AA)
        txt(t, x + 19, y, tam, color, 1)
        return ancho

    def grados(t, x, y, tam, color, grosor, centro=False):
        fuente = cv2.FONT_HERSHEY_DUPLEX
        (w, h), _ = cv2.getTextSize(t, fuente, tam * S, grosor * S)
        (wc, _), _ = cv2.getTextSize("C", fuente, tam * 0.55 * S, grosor * S)
        r = int(h * 0.13)
        total = w + r * 2 + s(6) + wc
        px = s(x) - total // 2 if centro else s(x)
        cv2.putText(img, t, (px, s(y)), fuente, tam * S, color, grosor * S, cv2.LINE_AA)
        cx = px + w + s(4) + r
        cv2.circle(img, (cx, s(y) - h + r), r, color, max(S, grosor * S // 2), cv2.LINE_AA)
        cv2.putText(img, "C", (cx + r + s(3), s(y) - h + int(h * 0.55)), fuente,
                    tam * 0.55 * S, color, grosor * S, cv2.LINE_AA)

    color_estado = ROJO if estado == "ALERTA" else VERDE

    # ------------------------------------------------ encabezado
    cx0, cy0 = 52, 50                                  # logotipo hexagonal
    hexa = np.array([[s(cx0 + 20 * np.cos(np.radians(60 * k + 30))),
                      s(cy0 + 20 * np.sin(np.radians(60 * k + 30)))] for k in range(6)], np.int32)
    cv2.fillPoly(img, [hexa], CIAN, cv2.LINE_AA)
    cv2.line(img, (s(cx0), s(cy0 - 10)), (s(cx0), s(cy0 + 4)), BG1, s(4), cv2.LINE_AA)
    cv2.circle(img, (s(cx0), s(cy0 + 8)), s(5), BG1, -1, cv2.LINE_AA)
    txt("MONITOR DE TEMPERATURA DEL ALMACEN", 86, 46, 0.78, TXT, 1)
    txt("SENATI  PIAD-530   |   Edge AI con TensorFlow Lite   |   Alerta desde 25.0 C",
        86, 72, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
    ahora = datetime.now()
    txt(ahora.strftime("%H:%M:%S"), 1228, 48, 0.9, TXT, 1, der=True)
    txt(ahora.strftime("%d/%m/%Y"), 1228, 72, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, der=True)
    (wm, _), _ = cv2.getTextSize(modo.upper(), cv2.FONT_HERSHEY_DUPLEX, 0.48 * S, S)
    pastilla("EN VIVO", 990, 55, VERDE)
    pastilla(modo.upper(), 990 - 16 - (wm / S + 26), 55, CIAN)
    cv2.line(img, (s(32), s(96)), (s(W - 32), s(96)), BORDE, S, cv2.LINE_AA)

    # ------------------------------------------------ gauge principal
    tarjeta(32, 116, 432, 688, f"ZONA ACTIVA  /  {zona.upper()}")
    gx, gy, gr = 232, 350, 150
    T_MIN, T_MAX = 15.0, 35.0

    def ang(t):
        t = min(max(t, T_MIN), T_MAX)
        return 135 + (t - T_MIN) / (T_MAX - T_MIN) * 270

    # resplandor de estado
    capa = np.zeros_like(img)
    cv2.circle(capa, (s(gx), s(gy)), s(gr - 30), color_estado, -1, cv2.LINE_AA)
    capa = cv2.GaussianBlur(capa, (0, 0), s(38))
    img[:] = cv2.add(img, (capa * 0.35).astype(np.uint8))

    cv2.ellipse(img, (s(gx), s(gy)), (s(gr), s(gr)), 0, 135, 405, PISTA, s(16), cv2.LINE_AA)
    fin = ang(temperatura)
    paso = 1.5
    a = 135.0
    while a < fin:
        f = (a - 135) / 270
        if f < 0.5:
            c = mezclar(VERDE, AMBAR, f / 0.5)
        else:
            c = mezclar(AMBAR, ROJO, (f - 0.5) / 0.5)
        cv2.ellipse(img, (s(gx), s(gy)), (s(gr), s(gr)), 0, a, min(a + paso + 0.6, fin), c, s(16), cv2.LINE_AA)
        a += paso
    # marcas de escala y umbral
    for t in range(15, 36, 5):
        rad = np.radians(ang(t))
        p1 = (s(gx + (gr - 22) * np.cos(rad)), s(gy + (gr - 22) * np.sin(rad)))
        p2 = (s(gx + (gr - 30) * np.cos(rad)), s(gy + (gr - 30) * np.sin(rad)))
        cv2.line(img, p1, p2, MUTED, S, cv2.LINE_AA)
        lx, ly = gx + (gr - 46) * np.cos(rad), gy + (gr - 46) * np.sin(rad) + 5
        txt(str(t), lx, ly, 0.38, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, centro=True)
    rad = np.radians(ang(UMBRAL))
    cv2.line(img, (s(gx + (gr - 12) * np.cos(rad)), s(gy + (gr - 12) * np.sin(rad))),
             (s(gx + (gr + 14) * np.cos(rad)), s(gy + (gr + 14) * np.sin(rad))), ROJO, s(3), cv2.LINE_AA)
    # punto indicador
    rad = np.radians(fin)
    px, py = gx + gr * np.cos(rad), gy + gr * np.sin(rad)
    cv2.circle(img, (s(px), s(py)), s(12), TXT, -1, cv2.LINE_AA)
    cv2.circle(img, (s(px), s(py)), s(6), color_estado, -1, cv2.LINE_AA)

    grados(f"{temperatura:.1f}", gx, gy + 18, 1.9, TXT, 2, centro=True)
    txt("temperatura actual", gx, gy + 48, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, centro=True)
    # insignia de estado
    caja(gx - 100, 540, gx + 100, 596, 28, color_estado)
    txt(estado, gx, 579, 1.0, TXT, 2, centro=True)
    dif = temperatura - UMBRAL
    txt(f"{dif:+.1f} C respecto al umbral", gx, 626, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, centro=True)

    # ------------------------------------------------ tarjetas por zona
    ultimas = {}
    for h_, z, t, e in historial:
        ultimas[z] = (t, e)
    zx = 452
    zw = (1248 - zx - 2 * 16) / 3
    for i, z in enumerate(ZONAS):
        x1 = zx + i * (zw + 16)
        activa = z == zona
        caja(x1, 116, x1 + zw, 214, 16, CARD, CIAN if activa else BORDE)
        txt(z.upper(), x1 + 20, 146, 0.48, CIAN if activa else MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        if z in ultimas:
            t, e = ultimas[z]
            c = ROJO if e == "ALERTA" else VERDE
            grados(f"{t:.1f}", x1 + 20, 194, 1.05, TXT, 1)
            pastilla(e, x1 + zw - 112, 188, c, 0.45)
            caja(x1 + 20, 204, x1 + zw - 20, 208, 2, c)
        else:
            txt("--", x1 + 20, 192, 1.0, MUTED, 1)
            txt("Sin lecturas", x1 + zw - 20, 188, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, der=True)

    # ------------------------------------------------ tendencia de la zona
    tarjeta(452, 230, 1248, 430, f"TENDENCIA  /  ULTIMAS 20 LECTURAS DE {zona.upper()}")
    serie = [t for _, z, t, _ in historial if z == zona][-20:]
    ax1, ay1, ax2, ay2 = 510, 290, 1222, 408
    vmin = float(np.floor(min(serie + [UMBRAL]) - 0.5))
    vmax = float(np.ceil(max(serie + [UMBRAL]) + 0.5))

    def ypos(v):
        return ay2 - (v - vmin) / (vmax - vmin) * (ay2 - ay1)

    for k in range(5):                                   # rejilla
        v = vmin + k * (vmax - vmin) / 4
        y = ypos(v)
        cv2.line(img, (s(ax1), s(y)), (s(ax2), s(y)), PISTA, S, cv2.LINE_AA)
        txt(f"{v:.1f}", ax1 - 14, y + 5, 0.38, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, der=True)
    yu = ypos(UMBRAL)                                    # umbral discontinuo
    x = ax1
    while x < ax2:
        cv2.line(img, (s(x), s(yu)), (s(min(x + 10, ax2)), s(yu)), ROJO, s(2), cv2.LINE_AA)
        x += 18
    txt("UMBRAL 25.0 C", 1222, 262, 0.42, ROJO, 1, cv2.FONT_HERSHEY_SIMPLEX, der=True)
    cv2.line(img, (s(1088), s(258)), (s(1106), s(258)), ROJO, s(2), cv2.LINE_AA)
    if serie:
        n = len(serie)
        xs = [ax1 + (k / max(n - 1, 1)) * (ax2 - ax1) if n > 1 else (ax1 + ax2) / 2 for k in range(n)]
        pts = np.array([[s(xx), s(ypos(v))] for xx, v in zip(xs, serie)], np.int32)
        if n > 1:
            area = np.vstack([pts, [[pts[-1][0], s(ay2)], [pts[0][0], s(ay2)]]])
            capa = img.copy()
            cv2.fillPoly(capa, [area], CIAN, cv2.LINE_AA)
            img[:] = cv2.addWeighted(capa, 0.16, img, 0.84, 0)
            cv2.polylines(img, [pts], False, CIAN, s(3), cv2.LINE_AA)
        for (px, py), v in zip(pts, serie):
            c = ROJO if v >= UMBRAL else VERDE
            cv2.circle(img, (int(px), int(py)), s(7), CARD, -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), s(5), c, -1, cv2.LINE_AA)

    # ------------------------------------------------ historial
    tarjeta(452, 446, 852, 688, "HISTORIAL RECIENTE")
    filas = historial[-5:][::-1]
    if not filas:
        txt("Todavia no hay lecturas.", 474, 500, 0.5, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
    for k, (h_, z, t, e) in enumerate(filas):
        y = 508 + k * 36
        if k:
            cv2.line(img, (s(474), s(y - 20)), (s(830), s(y - 20)), PISTA, S, cv2.LINE_AA)
        txt(h_, 474, y + 6, 0.42, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        txt(CORTO[z], 548, y + 6, 0.46, TXT, 1, cv2.FONT_HERSHEY_SIMPLEX)
        txt(f"{t:.1f} C", 712, y + 6, 0.48, TXT, 1, der=True)
        pastilla(e, 730, y + 8, ROJO if e == "ALERTA" else VERDE, 0.42)

    # ------------------------------------------------ inteligencia del modelo
    tarjeta(868, 446, 1248, 688, "INFERENCIA TENSORFLOW LITE")
    if puntaje is None:
        txt("Modo regla: estado por umbral", 890, 500, 0.5, TXT, 1, cv2.FONT_HERSHEY_SIMPLEX)
        txt("ALERTA si temperatura >= 25.0 C", 890, 530, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
    else:
        txt(f"{puntaje:.4f}", 890, 524, 1.3, TXT, 2)
        txt("puntaje (probabilidad de ALERTA)", 890, 550, 0.42, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        bx1, bx2, by = 890, 1226, 572
        caja(bx1, by, bx2, by + 12, 6, PISTA)
        if puntaje > 0.002:
            caja(bx1, by, bx1 + max(12, (bx2 - bx1) * puntaje), by + 12, 6, color_estado)
        xm = bx1 + (bx2 - bx1) * 0.5
        cv2.line(img, (s(xm), s(by - 8)), (s(xm), s(by + 20)), TXT, s(2), cv2.LINE_AA)
        txt("0", bx1, by + 34, 0.38, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
        txt("0.5", xm, by + 34, 0.38, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, centro=True)
        txt("1", bx2, by + 34, 0.38, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX, der=True)
    regla = estado_por_regla(temperatura)
    coincide = regla == estado
    txt("Regla 25.0 C:", 890, 640, 0.45, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)
    pastilla(regla, 1000, 645, ROJO if regla == "ALERTA" else VERDE, 0.42)
    txt("COINCIDE" if coincide else "DIFIERE", 1226, 640, 0.45, VERDE if coincide else AMBAR, 1, der=True)
    pie = f"modelo.tflite  {os.path.getsize('modelo.tflite') if os.path.exists('modelo.tflite') else 0} B"
    if ms is not None:
        pie += f"   |   {ms:.2f} ms"
    txt(pie, 890, 672, 0.4, MUTED, 1, cv2.FONT_HERSHEY_SIMPLEX)

    # ------------------------------------------------ pie
    cv2.line(img, (s(54), s(646)), (s(410), s(646)), PISTA, S, cv2.LINE_AA)
    txt(ayuda, gx, 672, 0.42, PISTA2, 1,
        cv2.FONT_HERSHEY_SIMPLEX, centro=True)

    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- entradas
# ---------------------------------------------------------------- ventana y teclado
VENTANA = "Monitor de temperatura"
ESC, ENTER, RETROCESO, ESPACIO = 27, 13, 8, 32


def mostrar(img):
    """Muestra la imagen y trae la ventana al frente para que reciba el teclado."""
    nueva = not ventana_abierta()
    cv2.imshow(VENTANA, img)
    if nueva:
        try:
            cv2.setWindowProperty(VENTANA, cv2.WND_PROP_TOPMOST, 1)
            cv2.waitKey(1)
            cv2.setWindowProperty(VENTANA, cv2.WND_PROP_TOPMOST, 0)
        except cv2.error:
            pass


def ventana_abierta():
    try:
        return cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def leer_tecla():
    """Espera una tecla sin congelar la ventana.
    - Acepta mayúsculas y minúsculas (Bloq Mayús no afecta).
    - Si el usuario cierra la ventana con la X, devuelve ESC."""
    while True:
        k = cv2.waitKey(30)
        if k != -1:
            k &= 0xFF
            if k == 10:                      # Enter en algunos sistemas
                k = ENTER
            if 65 <= k <= 90:                # Q -> q, N -> n
                k += 32
            return k
        if not ventana_abierta():
            return ESC


def es_salir(k):
    return k in (ord("q"), ESC)


def esperar_salida():
    while not es_salir(leer_tecla()):
        pass


def cerrar():
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error:
        pass


def fondo_vacio():
    """Pantalla inicial antes de la primera lectura."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in range(720):
        a = y / 720
        img[y, :] = [int(BG1[i] * (1 - a) + BG2[i] * a) for i in range(3)]
    cv2.putText(img, "MONITOR DE TEMPERATURA DEL ALMACEN", (86, 46),
                cv2.FONT_HERSHEY_DUPLEX, 0.78, TXT, 1, cv2.LINE_AA)
    cv2.putText(img, "Registre la primera lectura", (86, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    return img


def formulario(base, zona_i, valor, mensaje=""):
    """Dibuja sobre el panel un cuadro para ingresar la lectura."""
    img = (base * 0.35).astype(np.uint8)                      # oscurece el fondo
    x1, y1, x2, y2 = 340, 150, 940, 570
    cv2.rectangle(img, (x1, y1), (x2, y2), CARD, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), CIAN, 2)
    f, fs = cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "NUEVA LECTURA", (x1 + 30, y1 + 50), f, 0.9, TXT, 1, cv2.LINE_AA)

    cv2.putText(img, "ZONA  (teclas R, A, D  o  TAB)", (x1 + 30, y1 + 100), fs, 0.5, MUTED, 1, cv2.LINE_AA)
    for i, z in enumerate(ZONAS):
        bx = x1 + 30 + i * 185
        activa = i == zona_i
        cv2.rectangle(img, (bx, y1 + 115), (bx + 170, y1 + 160), CIAN if activa else PISTA, -1 if activa else 2)
        cv2.putText(img, f"{z[0]}  {z}", (bx + 12, y1 + 145), fs, 0.5,
                    BG1 if activa else TXT, 1, cv2.LINE_AA)

    cv2.putText(img, "TEMPERATURA (C)  -  puede usar coma o punto", (x1 + 30, y1 + 205), fs, 0.5,
                MUTED, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x1 + 30, y1 + 220), (x2 - 30, y1 + 290), BG1, -1)
    cv2.rectangle(img, (x1 + 30, y1 + 220), (x2 - 30, y1 + 290), ROJO if mensaje else BORDE, 2)
    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    cv2.putText(img, (valor or "") + cursor, (x1 + 48, y1 + 270), f, 1.3, TXT, 2, cv2.LINE_AA)
    if mensaje:
        cv2.putText(img, mensaje, (x1 + 30, y1 + 320), fs, 0.55, ROJO, 1, cv2.LINE_AA)

    cv2.putText(img, "[ENTER] registrar    [RETROCESO] borrar    [ESC] cancelar",
                (x1 + 30, y2 - 30), fs, 0.5, PISTA2, 1, cv2.LINE_AA)
    return img


def pedir_lectura(base, zona_i=1):
    """Pide zona y temperatura DENTRO de la ventana (no usa la terminal,
    así la ventana nunca se congela). Devuelve (zona, t) o None si se cancela."""
    valor, mensaje = "", ""
    while True:
        mostrar(formulario(base, zona_i, valor, mensaje))
        k = cv2.waitKey(30)
        if k == -1:
            if not ventana_abierta():
                return None
            continue                                  # redibuja (cursor parpadeante)
        k &= 0xFF
        ch = chr(k) if 32 <= k < 127 else ""
        if k == ESC or ch in ("q", "Q"):
            return None
        if ch.lower() in ("r", "a", "d"):
            zona_i = "rad".index(ch.lower())          # R Recepcion, A Almacenamiento, D Despacho
        elif k == 9:
            zona_i = (zona_i + 1) % 3                 # TAB: siguiente zona
        elif ch.isdigit() or (ch in (".", ",") and "." not in valor) or (ch == "-" and not valor):
            if len(valor) < 6:
                valor += "." if ch == "," else ch
            mensaje = ""
        elif k == RETROCESO:
            valor = valor[:-1]
        elif k in (ENTER, 10):
            if not valor:
                mensaje = "Ingrese la temperatura antes de registrar."
                continue
            try:
                t = float(valor)
            except ValueError:
                mensaje = "Valor no valido. Ejemplo: 24,9"
                continue
            if not -40 <= t <= 80:
                mensaje = "Fuera de rango (-40 a 80 C)."
                continue
            return ZONAS[zona_i], t


def guardar_historial(historial, ruta="historial_monitor.csv"):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hora", "zona", "temperatura_c", "estado"])
        w.writerows(historial)


# ---------------------------------------------------------------- programa
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basico", action="store_true")
    ap.add_argument("--regla", action="store_true")
    ap.add_argument("--pruebas", action="store_true")
    ap.add_argument("--zona", default="Almacenamiento")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    a = ap.parse_args()
    os.makedirs("evidencias", exist_ok=True)
    if a.zona not in ZONAS:
        raise SystemExit(f"Zona no valida. Use: {', '.join(ZONAS)}")
    if not a.sin_ventana:
        print("Haga clic sobre la ventana del panel antes de presionar las teclas.")

    if a.basico:                                   # primer diseño, lectura fija
        img = panel_basico("Almacenamiento", 24.9)
        cv2.imwrite("evidencias/01_panel_basico.png", img)
        if not a.sin_ventana:
            mostrar(img)
            esperar_salida()
            cerrar()
        return

    interprete = None if a.regla else cargar_interprete()
    modo = "Regla 25.0 C" if a.regla else f"Modelo {MOTOR}"
    historial = []
    medida = {"ms": None}

    def procesar(zona, t):
        if interprete is None:
            puntaje, estado = None, estado_por_regla(t)
        else:
            t0 = time.perf_counter()
            puntaje = predecir(interprete, t)
            medida["ms"] = (time.perf_counter() - t0) * 1000   # tiempo de inferencia
            estado = estado_por_puntaje(puntaje)
        historial.append((datetime.now().strftime("%H:%M:%S"), zona, t, estado))
        return puntaje, estado

    try:
        if a.demo:                                 # lecturas en las tres zonas
            datos = {"Recepcion": [22.8, 23.4, 24.1, 24.6, 25.2],
                     "Despacho": [21.5, 22.0, 22.7, 23.1, 23.6],
                     "Almacenamiento": PRUEBAS}
            for z, serie in datos.items():
                for t in serie:
                    puntaje, estado = procesar(z, t)
            img = panel_completo(z, t, estado, puntaje, historial, modo, medida["ms"],
                                 "[Q / ESC] salir")
            cv2.imwrite("evidencias/dashboard_final.png", img)
            if not a.sin_ventana:
                mostrar(img)
                esperar_salida()
            return

        if a.pruebas:
            print(f"{'Temp':>6} | {'Esperado':8} | {'Puntaje':>8} | Mostrado")
            for n, t in enumerate(PRUEBAS, 1):
                puntaje, estado = procesar(a.zona, t)
                p = f"{puntaje:.4f}" if puntaje is not None else "-"
                print(f"{t:6.1f} | {estado_por_regla(t):8} | {p:>8} | {estado}")
                ultima = n == len(PRUEBAS)
                ayuda = "[Q / ESC] salir" if ultima else \
                    f"[ESPACIO] siguiente ({n}/{len(PRUEBAS)})   [Q / ESC] salir"
                img = panel_completo(a.zona, t, estado, puntaje, historial, modo, medida["ms"], ayuda)
                cv2.imwrite(f"evidencias/{'regla' if a.regla else 'modelo'}_{str(t).replace('.', '_')}.png", img)
                if not a.sin_ventana:
                    mostrar(img)
                    if ultima:
                        esperar_salida()
                    else:
                        k = leer_tecla()
                        while not (es_salir(k) or k in (ESPACIO, ENTER, ord("n"))):
                            k = leer_tecla()
                        if es_salir(k):
                            break
            return

        # modo interactivo: todo se maneja desde la ventana
        if a.sin_ventana:
            raise SystemExit("El modo interactivo necesita la ventana.")
        print("Ventana: R/A/D o TAB zona, escriba la temperatura, ENTER registrar.")
        print("Luego: N nueva lectura, Q o ESC salir.")
        img = fondo_vacio()
        while True:
            lectura = pedir_lectura(img, ZONAS.index(a.zona))
            if lectura is None:                    # cancelado
                if not historial:
                    break
            else:
                zona, t = lectura
                a.zona = zona
                puntaje, estado = procesar(zona, t)
                img = panel_completo(zona, t, estado, puntaje, historial, modo, medida["ms"])
                print(f"  {historial[-1][0]}  {zona:<14} {t:5.1f} C  {estado}")
            mostrar(img)
            k = leer_tecla()
            while not (es_salir(k) or k == ord("n")):
                k = leer_tecla()
            if es_salir(k):
                break
    finally:
        if historial:
            guardar_historial(historial)
            print(f"Historial guardado en historial_monitor.csv ({len(historial)} lecturas)")
        if not a.sin_ventana:
            cerrar()


if __name__ == "__main__":
    main()
