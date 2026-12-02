import base64
import copy
import json
import math
import os
import shutil
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# =====================================================================
# RUTAS Y PARÁMETROS POR DEFECTO (fuente única compartida con modulo3.py)
# =====================================================================
DIRECTORIO_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RUTA_CALIBRACION_JSON = os.path.join(DIRECTORIO_SCRIPTS, "calibracion_modulo3.json")
RUTA_BACKUP_JSON = os.path.join(DIRECTORIO_SCRIPTS, "calibracion_modulo3.bak.json")
RUTA_CAPTURA_CALIBRACION = os.path.join(DIRECTORIO_SCRIPTS, "calibracion_escena.jpg")
DIR_VISOR_COMPONENT = os.path.join(DIRECTORIO_SCRIPTS, "visor_calibracion")

UMBRAL_ERROR_ALERTA_MM = 5.0

# Rango radial orientativo de trabajo (min_mm, max_mm) respecto al centro de la base
RADIOS_TRABAJO_MM = {
    "Niryo": (150.0, 440.0),
    "Dobot": (110.0, 315.0),
}

# Calibración base validada (respaldo si aún no existe calibracion_modulo3.json)
CALIBRACION_DEFECTO: Dict[str, Any] = {
    "version": "1.0",
    "actualizado_en": None,
    "resolucion_calibracion": None,  # [ancho, alto] o None
    "rotacion_grados": 0,
    "desfases_robot": {
        "Niryo": [145.0, 20.0],
        "Dobot": [80.0, 0.0],
    },
    "puntos": [
        {"referencia": "Centro frontal", "u": 786.0, "v": 234.0, "x_frente": 0.0,   "y_frente": 0.0},
        {"referencia": "Punto 1",        "u": 245.0, "v": 366.0, "x_frente": 53.0,  "y_frente": -215.0},
        {"referencia": "Punto 2",        "u": 511.0, "v": 726.0, "x_frente": 196.0, "y_frente": -110.0},
        {"referencia": "Punto 3",        "u": 831.0, "v": 282.0, "x_frente": 20.0,  "y_frente": 18.0},
        {"referencia": "Punto 4",        "u": 1172.0,"v": 621.0, "x_frente": 155.0, "y_frente": 155.0},
        {"referencia": "Punto 5",        "u": 586.0, "v": 432.0, "x_frente": 80.0,  "y_frente": -80.0},
        {"referencia": "Punto 6",        "u": 788.0, "v": 634.0, "x_frente": 160.0, "y_frente": 0.0},
        {"referencia": "Punto 7",        "u": 985.0, "v": 441.0, "x_frente": 80.0,  "y_frente": 80.0},
        {"referencia": "Punto 8",        "u": 1135.0,"v": 365.0, "x_frente": 50.0,  "y_frente": 140.0},
    ],
}


# =====================================================================
# VALIDACIÓN Y NORMALIZACIÓN DE DATOS
# =====================================================================
def _a_float_finito(valor: Any, nombre_campo: str) -> float:
    try:
        num = float(valor)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Valor inválido en '{nombre_campo}': {valor!r}") from e
    if not math.isfinite(num):
        raise ValueError(f"Valor no finito en '{nombre_campo}': {valor!r}")
    return num


def normalizar_puntos(puntos_crudos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Valida y normaliza la lista de puntos de calibración."""
    if not isinstance(puntos_crudos, list):
        raise ValueError("La lista de puntos de calibración debe ser una lista.")

    puntos: List[Dict[str, Any]] = []
    for idx, p in enumerate(puntos_crudos):
        if not isinstance(p, dict):
            continue
        if all(p.get(k) in (None, "") for k in ("u", "v", "x_frente", "y_frente")):
            continue
        u = _a_float_finito(p.get("u"), f"Fila {idx} U")
        v = _a_float_finito(p.get("v"), f"Fila {idx} V")
        xf = _a_float_finito(p.get("x_frente"), f"Fila {idx} X_frente")
        yf = _a_float_finito(p.get("y_frente"), f"Fila {idx} Y_frente")
        ref = str(p.get("referencia") or ("Centro frontal" if idx == 0 else f"Punto {idx}")).strip()
        puntos.append({
            "referencia": ref,
            "u": round(u, 2),
            "v": round(v, 2),
            "x_frente": round(xf, 2),
            "y_frente": round(yf, 2),
        })
    return puntos


def normalizar_desfases(desfases_crudos: Optional[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Garantiza desfases numéricos independientes para Niryo y Dobot."""
    base = copy.deepcopy(CALIBRACION_DEFECTO["desfases_robot"])
    if isinstance(desfases_crudos, dict):
        for robot, par in desfases_crudos.items():
            if isinstance(par, (list, tuple)) and len(par) == 2:
                dx = _a_float_finito(par[0], f"DESFASE_X ({robot})")
                dy = _a_float_finito(par[1], f"DESFASE_Y ({robot})")
                base[str(robot)] = [round(dx, 2), round(dy, 2)]
    return base


def normalizar_resolucion(res: Any) -> Optional[List[int]]:
    if res is None:
        return None
    if isinstance(res, (list, tuple)) and len(res) == 2:
        w, h = int(round(float(res[0]))), int(round(float(res[1])))
        if w > 0 and h > 0:
            return [w, h]
    raise ValueError(f"Resolución de calibración inválida: {res!r}")


# =====================================================================
# CÁLCULO DE HOMOGRAFÍA, DIAGNÓSTICO Y PRUEBAS
# =====================================================================
def calcular_homografia_y_diagnostico(
    puntos: List[Dict[str, Any]],
    umbral_alerta_mm: float = UMBRAL_ERROR_ALERTA_MM,
) -> Dict[str, Any]:
    """
    Calcula la matriz de homografía planar H (píxeles [u, v] -> mm respecto al frente [0, 0])
    y evalúa el error de reproyección individual, RMS y máximo en milímetros.
    Este error evalúa únicamente la geometría cámara-mesa (es independiente de los desfases por robot).
    """
    pts = normalizar_puntos(puntos)
    if len(pts) < 4:
        return {
            "ok": False,
            "error_msg": f"Se necesitan al menos 4 puntos válidos para calcular la homografía (actualmente: {len(pts)}).",
            "H": None,
            "H_inv": None,
            "puntos_imagen": np.empty((0, 2), dtype="float32"),
            "puntos_reales_frente": np.empty((0, 2), dtype="float32"),
            "detalle_puntos": [],
            "error_rms_mm": None,
            "error_max_mm": None,
            "puntos_con_alerta": [],
        }

    pts_img = np.array([[p["u"], p["v"]] for p in pts], dtype="float32")
    pts_real = np.array([[p["x_frente"], p["y_frente"]] for p in pts], dtype="float32")

    H, estado = cv2.findHomography(pts_img, pts_real, method=0)
    if H is None or not np.all(np.isfinite(H)):
        return {
            "ok": False,
            "error_msg": "No se pudo calcular la matriz de homografía (verifica que los puntos no sean colineales ni repetidos).",
            "H": None,
            "H_inv": None,
            "puntos_imagen": pts_img,
            "puntos_reales_frente": pts_real,
            "detalle_puntos": [],
            "error_rms_mm": None,
            "error_max_mm": None,
            "puntos_con_alerta": [],
        }

    det = float(np.linalg.det(H))
    if abs(det) < 1e-12:
        return {
            "ok": False,
            "error_msg": "La matriz de homografía resultante es singular (determinante ~0). Revisa puntos duplicados o alineados.",
            "H": None,
            "H_inv": None,
            "puntos_imagen": pts_img,
            "puntos_reales_frente": pts_real,
            "detalle_puntos": [],
            "error_rms_mm": None,
            "error_max_mm": None,
            "puntos_con_alerta": [],
        }

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = None

    reproy = cv2.perspectiveTransform(pts_img.reshape(-1, 1, 2), H).reshape(-1, 2)
    detalle = []
    errores_cuad = []
    alertas = []

    for i, p in enumerate(pts):
        x_calc, y_calc = float(reproy[i][0]), float(reproy[i][1])
        err = float(math.hypot(p["x_frente"] - x_calc, p["y_frente"] - y_calc))
        en_alerta = err > umbral_alerta_mm
        if en_alerta:
            alertas.append(i)
        errores_cuad.append(err * err)
        detalle.append({
            "nro": i,
            "referencia": p["referencia"],
            "u": p["u"],
            "v": p["v"],
            "x_medido": p["x_frente"],
            "y_medido": p["y_frente"],
            "x_calc": round(x_calc, 2),
            "y_calc": round(y_calc, 2),
            "error_mm": round(err, 2),
            "alerta": en_alerta,
        })

    rms = math.sqrt(sum(errores_cuad) / len(errores_cuad))
    err_max = max(d["error_mm"] for d in detalle)

    return {
        "ok": True,
        "error_msg": "",
        "H": H,
        "H_inv": H_inv,
        "estado": estado,
        "puntos_imagen": pts_img,
        "puntos_reales_frente": pts_real,
        "detalle_puntos": detalle,
        "error_rms_mm": round(rms, 2),
        "error_max_mm": round(err_max, 2),
        "puntos_con_alerta": alertas,
    }


def calcular_ejes_proyectados(
    diagnostico: Optional[Dict[str, Any]],
    ancho_img: int,
    alto_img: int,
    largo_mm: float = 100.0,
) -> Optional[Dict[str, List[float]]]:
    """Proyecta el origen frontal [0, 0] y los ejes +X y +Y (largo_mm) a píxeles usando H^-1."""
    if not diagnostico or not diagnostico.get("ok") or diagnostico.get("H_inv") is None:
        return None
    H_inv = diagnostico["H_inv"]
    ejes_mm = np.array([[[0.0, 0.0]], [[largo_mm, 0.0]], [[0.0, largo_mm]]], dtype="float32")
    try:
        ejes_px = cv2.perspectiveTransform(ejes_mm, H_inv).reshape(-1, 2)
    except Exception:
        return None
    if not np.all(np.isfinite(ejes_px)):
        return None
    lim = max(ancho_img, alto_img) * 3.0
    if not all(-lim <= float(pt[0]) <= lim and -lim <= float(pt[1]) <= lim for pt in ejes_px):
        return None
    return {
        "origen": [round(float(ejes_px[0][0]), 2), round(float(ejes_px[0][1]), 2)],
        "eje_x": [round(float(ejes_px[1][0]), 2), round(float(ejes_px[1][1]), 2)],
        "eje_y": [round(float(ejes_px[2][0]), 2), round(float(ejes_px[2][1]), 2)],
    }


def evaluar_pixel(
    H: np.ndarray,
    u: float,
    v: float,
    desfases_robot: Dict[str, List[float]],
) -> Dict[str, Any]:
    """
    Transforma un píxel [u, v] a coordenadas respecto al frente [0, 0] y a coordenadas
    finales independientes para cada robot configurado (Niryo y Dobot).
    """
    pixel = np.array([[[float(u), float(v)]]], dtype="float32")
    res = cv2.perspectiveTransform(pixel, H)[0][0]
    x_frente, y_frente = float(res[0]), float(res[1])

    robots: Dict[str, Dict[str, Any]] = {}
    for nombre, (dx, dy) in desfases_robot.items():
        xr = x_frente + float(dx)
        yr = y_frente + float(dy)
        radio = math.hypot(xr, yr)
        r_min, r_max = RADIOS_TRABAJO_MM.get(nombre, (0.0, 9999.0))
        if radio < r_min:
            estado_alcance = f"Muy cerca de la base (radio {radio:.1f} mm < {r_min:.0f} mm)"
            en_rango = False
        elif radio > r_max:
            estado_alcance = f"Posiblemente fuera de alcance (radio {radio:.1f} mm > {r_max:.0f} mm)"
            en_rango = False
        else:
            estado_alcance = f"Dentro de radio orientativo ({r_min:.0f}-{r_max:.0f} mm)"
            en_rango = True

        robots[nombre] = {
            "x_mm": round(xr, 2),
            "y_mm": round(yr, 2),
            "desfase": [round(float(dx), 2), round(float(dy), 2)],
            "radio_mm": round(radio, 2),
            "en_rango": en_rango,
            "estado_alcance": estado_alcance,
        }

    return {
        "u": round(float(u), 2),
        "v": round(float(v), 2),
        "x_frente_mm": round(x_frente, 2),
        "y_frente_mm": round(y_frente, 2),
        "robots": robots,
    }


# =====================================================================
# PERSISTENCIA Y RESPALDO (calibracion_modulo3.json)
# =====================================================================
def cargar_datos_calibracion(ruta: str = RUTA_CALIBRACION_JSON) -> Dict[str, Any]:
    """
    Carga la calibración desde calibracion_modulo3.json.
    Si el archivo no existe todavía, devuelve CALIBRACION_DEFECTO.
    """
    if not os.path.isfile(ruta):
        datos = copy.deepcopy(CALIBRACION_DEFECTO)
        datos["origen_archivo"] = "defecto_integrado"
        return datos

    with open(ruta, "r", encoding="utf-8") as f:
        crudo = json.load(f)

    puntos = normalizar_puntos(crudo.get("puntos", []))
    if len(puntos) < 4:
        raise ValueError(f"El archivo '{ruta}' tiene menos de 4 puntos de calibración válidos.")

    return {
        "version": str(crudo.get("version", "1.0")),
        "actualizado_en": crudo.get("actualizado_en"),
        "resolucion_calibracion": normalizar_resolucion(crudo.get("resolucion_calibracion")),
        "rotacion_grados": int(crudo.get("rotacion_grados", 0)),
        "desfases_robot": normalizar_desfases(crudo.get("desfases_robot")),
        "puntos": puntos,
        "origen_archivo": os.path.basename(ruta),
    }


def guardar_datos_calibracion(
    puntos: List[Dict[str, Any]],
    desfases_robot: Dict[str, List[float]],
    resolucion_calibracion: Optional[List[int]] = None,
    rotacion_grados: int = 0,
    ruta: str = RUTA_CALIBRACION_JSON,
    ruta_backup: str = RUTA_BACKUP_JSON,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Valida la homografía, crea respaldo automático del archivo anterior y guarda
    de forma atómica la nueva calibración en JSON. Devuelve (datos_guardados, diagnostico).
    """
    pts = normalizar_puntos(puntos)
    desfases = normalizar_desfases(desfases_robot)
    res_cal = normalizar_resolucion(resolucion_calibracion)

    diag = calcular_homografia_y_diagnostico(pts)
    if not diag["ok"]:
        raise ValueError(diag["error_msg"])

    datos = {
        "version": "1.0",
        "actualizado_en": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "resolucion_calibracion": res_cal,
        "rotacion_grados": int(rotacion_grados),
        "desfases_robot": desfases,
        "puntos": pts,
    }

    carpeta = os.path.dirname(os.path.abspath(ruta))
    os.makedirs(carpeta, exist_ok=True)

    if os.path.isfile(ruta):
        shutil.copy2(ruta, ruta_backup)

    fd, ruta_tmp = tempfile.mkstemp(prefix=".cal_tmp_", suffix=".json", dir=carpeta)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2, ensure_ascii=False)
        os.replace(ruta_tmp, ruta)
    except Exception:
        if os.path.exists(ruta_tmp):
            os.remove(ruta_tmp)
        raise

    datos["origen_archivo"] = os.path.basename(ruta)
    return datos, diag


def existe_respaldo(ruta_backup: str = RUTA_BACKUP_JSON) -> bool:
    return os.path.isfile(ruta_backup)


def restaurar_respaldo(
    ruta: str = RUTA_CALIBRACION_JSON,
    ruta_backup: str = RUTA_BACKUP_JSON,
) -> Dict[str, Any]:
    if not os.path.isfile(ruta_backup):
        raise FileNotFoundError("No existe un archivo de respaldo previo para restaurar.")
    datos = cargar_datos_calibracion(ruta_backup)
    diag = calcular_homografia_y_diagnostico(datos["puntos"])
    if not diag["ok"]:
        raise ValueError(f"El respaldo no contiene una homografía válida: {diag['error_msg']}")
    shutil.copy2(ruta_backup, ruta)
    datos["origen_archivo"] = os.path.basename(ruta)
    return datos


# =====================================================================
# UTILIDADES DE IMAGEN Y CODIFICACIÓN PARA EL VISOR CANVAS
# =====================================================================
def rotar_imagen_rgb(img_rgb: np.ndarray, angulo: int) -> np.ndarray:
    """Rota una imagen RGB en múltiplos de 90° sin pérdida de calidad."""
    angulo = int(angulo) % 360
    if angulo == 0:
        return img_rgb
    if angulo == 90:
        return cv2.rotate(img_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angulo == 180:
        return cv2.rotate(img_rgb, cv2.ROTATE_180)
    if angulo == 270:
        return cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE)
    return img_rgb


def imagen_rgb_a_data_uri(img_rgb: np.ndarray, calidad_jpg: int = 95) -> str:
    """Codifica una imagen RGB nativa a Data URI JPEG sin alterar sus dimensiones."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(calidad_jpg)])
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen para el visor interactivo.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def capturar_fotograma_calibracion(
    fuente: Any,
    ruta_salida: str = RUTA_CAPTURA_CALIBRACION,
) -> Tuple[Optional[np.ndarray], str]:
    """
    Captura un fotograma en su resolución nativa desde una webcam USB (índice int)
    o una cámara IP (URL str). Devuelve (img_rgb, mensaje_error).
    """
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        return None, f"No se pudo abrir la fuente de cámara ({fuente}). Verifica conexión o índice."

    try:
        for _ in range(10):
            cap.read()
        ret, frame_bgr = cap.read()
    finally:
        cap.release()

    if not ret or frame_bgr is None:
        return None, "La cámara se abrió, pero no devolvió un fotograma válido."

    cv2.imwrite(ruta_salida, frame_bgr)
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb, ""


def _texto_con_fondo(img: np.ndarray, texto: str, pos: Tuple[int, int],
                     color_txt: Tuple[int, int, int], escala: float, grosor: int) -> None:
    h, w = img.shape[:2]
    (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    x, y = pos
    if x + tw + 6 > w:
        x = max(4, x - tw - 16)
    if y - th - 4 < 0:
        y = th + 6
    if y + base + 4 > h:
        y = h - base - 4
    cv2.rectangle(img, (x - 3, y - th - 3), (x + tw + 3, y + base + 3), (17, 24, 39), -1)
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color_txt, grosor, cv2.LINE_AA)


def dibujar_escena_calibracion(
    img_rgb: np.ndarray,
    puntos: List[Dict[str, Any]],
    diagnostico: Optional[Dict[str, Any]] = None,
    punto_prueba_uv: Optional[Tuple[float, float]] = None,
    mostrar_ejes: bool = True,
    fila_activa: Optional[int] = None,
) -> np.ndarray:
    """Respaldo estático en OpenCV (por si se requiere exportar o renderizar sin Canvas)."""
    img = img_rgb.copy()
    h, w = img.shape[:2]
    esc = max(max(w, h) / 1280.0, 0.55)
    radio = max(int(8 * esc), 5)
    grosor = max(int(2 * esc), 1)
    fuente = max(0.52 * esc, 0.45)

    C_NORMAL = (0, 114, 178)
    C_ACTIVO = (0, 158, 115)
    C_ALERTA = (213, 94, 0)
    C_PRUEBA = (204, 121, 167)
    C_EJE_X = (213, 94, 0)
    C_EJE_Y = (0, 158, 115)

    if mostrar_ejes:
        ejes = calcular_ejes_proyectados(diagnostico, w, h)
        if ejes:
            o = (int(round(ejes["origen"][0])), int(round(ejes["origen"][1])))
            px_x = (int(round(ejes["eje_x"][0])), int(round(ejes["eje_x"][1])))
            px_y = (int(round(ejes["eje_y"][0])), int(round(ejes["eje_y"][1])))
            cv2.arrowedLine(img, o, px_x, (255, 255, 255), grosor + 3, cv2.LINE_AA, tipLength=0.14)
            cv2.arrowedLine(img, o, px_x, C_EJE_X, grosor + 1, cv2.LINE_AA, tipLength=0.14)
            _texto_con_fondo(img, "+X (100mm)", (px_x[0] + 6, px_x[1] - 6), (255, 220, 190), fuente, grosor)
            cv2.arrowedLine(img, o, px_y, (255, 255, 255), grosor + 3, cv2.LINE_AA, tipLength=0.14)
            cv2.arrowedLine(img, o, px_y, C_EJE_Y, grosor + 1, cv2.LINE_AA, tipLength=0.14)
            _texto_con_fondo(img, "+Y (100mm)", (px_y[0] + 6, px_y[1] - 6), (190, 255, 230), fuente, grosor)

    alertas_set = set(diagnostico.get("puntos_con_alerta", [])) if diagnostico else set()

    for idx, p in enumerate(puntos):
        try:
            u = int(round(float(p["u"])))
            v = int(round(float(p["v"])))
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= u < w and 0 <= v < h):
            continue
        es_alerta = idx in alertas_set
        es_activo = fila_activa is not None and idx == fila_activa
        if es_alerta:
            r2 = radio + 3
            rombo_borde = np.array([[u, v - r2 - 2], [u + r2 + 2, v], [u, v + r2 + 2], [u - r2 - 2, v]], np.int32)
            rombo_int = np.array([[u, v - r2], [u + r2, v], [u, v + r2], [u - r2, v]], np.int32)
            cv2.fillPoly(img, [rombo_borde], (255, 255, 255))
            cv2.fillPoly(img, [rombo_int], C_ALERTA)
        else:
            color = C_ACTIVO if es_activo else C_NORMAL
            if es_activo:
                cv2.circle(img, (u, v), radio + 7, C_ACTIVO, grosor + 1, cv2.LINE_AA)
            cv2.circle(img, (u, v), radio + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (u, v), radio, color, -1, cv2.LINE_AA)
        etiqueta = f"{idx}: [{u},{v}]" + (" !" if es_alerta else "")
        _texto_con_fondo(img, etiqueta, (u + radio + 6, v - 6), (255, 255, 255), fuente, grosor)

    if punto_prueba_uv is not None:
        pu, pv = int(round(punto_prueba_uv[0])), int(round(punto_prueba_uv[1]))
        if 0 <= pu < w and 0 <= pv < h:
            brazo = max(int(16 * esc), 10)
            cv2.line(img, (pu - brazo, pv), (pu + brazo, pv), (255, 255, 255), grosor + 2, cv2.LINE_AA)
            cv2.line(img, (pu, pv - brazo), (pu, pv + brazo), (255, 255, 255), grosor + 2, cv2.LINE_AA)
            cv2.line(img, (pu - brazo, pv), (pu + brazo, pv), C_PRUEBA, grosor, cv2.LINE_AA)
            cv2.line(img, (pu, pv - brazo), (pu, pv + brazo), C_PRUEBA, grosor, cv2.LINE_AA)
            cv2.rectangle(img, (pu - radio, pv - radio), (pu + radio, pv + radio), (255, 255, 255), grosor + 1)
            cv2.rectangle(img, (pu - radio, pv - radio), (pu + radio, pv + radio), C_PRUEBA, grosor)
            _texto_con_fondo(img, f"PRUEBA [{pu},{pv}]", (pu + brazo + 4, pv + radio + 10), (255, 230, 245), fuente, grosor)

    return img


# =====================================================================
# COMPONENTE NATIVO HTML5 CANVAS PARA STREAMLIT (ZOOM + PAN + CURSOR LIVE)
# Sin dependencias externas (sin npm, sin streamlit-image-coordinates).
# =====================================================================
VISOR_CAL_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; user-select: none; -webkit-user-select: none; }
  html, body {
    margin: 0; padding: 0; width: 100%; overflow: hidden;
    background: #111827; color: #F9FAFB;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .shell {
    display: flex; flex-direction: column; width: 100%;
    border: 1px solid #4B5563; border-radius: 8px; overflow: hidden;
    background: #111827;
  }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 6px; padding: 6px 10px;
    background: #1F2937; border-bottom: 1px solid #374151;
    font-size: 12px;
  }
  .tb-group { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .tb-btn {
    background: #374151; color: #F9FAFB; border: 1px solid #6B7280;
    border-radius: 5px; padding: 4px 9px; font-size: 12px; font-weight: 600;
    cursor: pointer; line-height: 1.2; transition: background 0.12s ease;
  }
  .tb-btn:hover { background: #4B5563; }
  .tb-btn.active {
    background: #1D4ED8; border-color: #93C5FD; color: #FFFFFF;
  }
  .zoom-badge {
    min-width: 52px; text-align: center; font-variant-numeric: tabular-nums;
    background: #111827; border: 1px solid #4B5563; border-radius: 5px;
    padding: 4px 6px; color: #E5E7EB; font-weight: 700;
  }
  .hud-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 5px 10px;
    background: #0F172A; border-bottom: 1px solid #334155;
    font-size: 12px; font-variant-numeric: tabular-nums;
    color: #E2E8F0;
  }
  .hud-pill {
    display: inline-flex; align-items: center; gap: 6px;
  }
  .hud-coord {
    color: #FDE047; font-weight: 700;
  }
  .hud-mm {
    color: #7DD3FC; font-weight: 600;
  }
  .hud-hint {
    color: #94A3B8; font-size: 11px;
  }
  .viewport {
    position: relative; width: 100%; background: #0B1120; overflow: hidden;
  }
  canvas {
    display: block; width: 100%; height: 100%;
    cursor: crosshair;
  }
  canvas.pan-mode { cursor: grab; }
  canvas.panning { cursor: grabbing; }
</style>
</head>
<body>
<div class="shell" id="shell">
  <div class="toolbar">
    <div class="tb-group">
      <button class="tb-btn" id="btnZoomOut" title="Alejar zoom (-)">🔍 −</button>
      <span class="zoom-badge" id="zoomLabel">100%</span>
      <button class="tb-btn" id="btnZoomIn" title="Acercar zoom (+)">🔍 +</button>
      <button class="tb-btn" id="btnFit" title="Ajustar imagen completa al visor (0)">⊡ Ajustar</button>
      <button class="tb-btn" id="btnOneToOne" title="Escala real 1:1 (1 px pantalla = 1 px nativo)">1:1</button>
    </div>
    <div class="tb-group">
      <button class="tb-btn active" id="btnToolClick" title="Clic corto marca/prueba; arrastrar desplaza">📍 Clic / Marcar</button>
      <button class="tb-btn" id="btnToolPan" title="Bloquea clics para navegar sin marcar por error">✋ Solo navegar</button>
    </div>
  </div>
  <div class="hud-bar">
    <div class="hud-pill">
      <span id="hudCursor" class="hud-coord">Mueve el cursor sobre la imagen para ver [U, V]</span>
      <span id="hudMm" class="hud-mm"></span>
    </div>
    <span class="hud-hint" id="hudHint">Rueda: zoom | Arrastrar: mover | Clic: marcar</span>
  </div>
  <div class="viewport" id="viewport">
    <canvas id="canvas"></canvas>
  </div>
</div>

<script>
(function() {
  // ---- Protocolo oficial Streamlit Component v1 ----
  function sendToStreamlit(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), "*");
  }
  function setFrameHeight(h) {
    sendToStreamlit("streamlit:setFrameHeight", { height: h });
  }
  function setComponentValue(val) {
    sendToStreamlit("streamlit:setComponentValue", { value: val, dataType: "json" });
  }

  // ---- Elementos DOM ----
  const shell = document.getElementById("shell");
  const viewport = document.getElementById("viewport");
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const zoomLabel = document.getElementById("zoomLabel");
  const hudCursor = document.getElementById("hudCursor");
  const hudMm = document.getElementById("hudMm");
  const hudHint = document.getElementById("hudHint");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnFit = document.getElementById("btnFit");
  const btnOneToOne = document.getElementById("btnOneToOne");
  const btnToolClick = document.getElementById("btnToolClick");
  const btnToolPan = document.getElementById("btnToolPan");

  // ---- Estado interno (persiste entre reruns de Streamlit mientras sea la misma imagen) ----
  let img = new Image();
  let imgLoaded = false;
  let lastImgId = null;
  let imgW = 1, imgH = 1;
  let viewW = 640, viewH = 520;

  let scale = 1.0;
  let offsetX = 0.0;
  let offsetY = 0.0;
  const MIN_SCALE = 0.15;
  const MAX_SCALE = 16.0;

  let toolMode = "click"; // "click" | "pan"
  let isPointerDown = false;
  let isDragging = false;
  let dragButton = 0;
  let downX = 0, downY = 0;
  let lastDragX = 0, lastDragY = 0;
  let clickCounter = 0;

  let hoverValid = false;
  let hoverU = 0, hoverV = 0;
  let hoverCanvasX = 0, hoverCanvasY = 0;

  let renderArgs = {
    puntos: [],
    alertas: [],
    ejes: null,
    prueba_uv: null,
    fila_activa: null,
    H: null,
    modo_accion: "marcar",
    canvas_h: 520
  };

  function updateCursorClass() {
    canvas.classList.remove("pan-mode", "panning");
    if (isDragging) {
      canvas.classList.add("panning");
    } else if (toolMode === "pan") {
      canvas.classList.add("pan-mode");
    }
  }

  function setTool(mode) {
    toolMode = mode;
    btnToolClick.classList.toggle("active", mode === "click");
    btnToolPan.classList.toggle("active", mode === "pan");
    hudHint.textContent = mode === "pan"
      ? "Modo navegación (clics bloqueados) | Rueda: zoom | Arrastrar: mover"
      : "Rueda: zoom | Arrastrar: mover | Clic: " + (renderArgs.modo_accion === "probar" ? "probar píxel" : "marcar punto");
    updateCursorClass();
  }

  btnToolClick.addEventListener("click", () => setTool("click"));
  btnToolPan.addEventListener("click", () => setTool("pan"));

  function resizeCanvas() {
    const h = Math.max(300, Number(renderArgs.canvas_h) || 520);
    viewport.style.height = h + "px";
    const rect = viewport.getBoundingClientRect();
    viewW = Math.max(200, Math.floor(rect.width));
    viewH = Math.max(200, Math.floor(h));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(viewW * dpr);
    canvas.height = Math.floor(viewH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const totalH = Math.ceil(shell.getBoundingClientRect().height) + 4;
    setFrameHeight(totalH);
  }

  function fitToView() {
    if (!imgLoaded) return;
    const pad = 10;
    const sx = (viewW - pad * 2) / imgW;
    const sy = (viewH - pad * 2) / imgH;
    scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, Math.min(sx, sy)));
    offsetX = (viewW - imgW * scale) / 2;
    offsetY = (viewH - imgH * scale) / 2;
    updateZoomBadge();
    draw();
  }

  function zoomAt(factor, cx, cy) {
    if (!imgLoaded) return;
    const newScale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, scale * factor));
    const uImg = (cx - offsetX) / scale;
    const vImg = (cy - offsetY) / scale;
    scale = newScale;
    offsetX = cx - uImg * scale;
    offsetY = cy - vImg * scale;
    updateZoomBadge();
    draw();
  }

  function setScaleCentered(targetScale) {
    if (!imgLoaded) return;
    const cx = viewW / 2;
    const cy = viewH / 2;
    const uImg = (cx - offsetX) / scale;
    const vImg = (cy - offsetY) / scale;
    scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, targetScale));
    offsetX = cx - uImg * scale;
    offsetY = cy - vImg * scale;
    updateZoomBadge();
    draw();
  }

  function updateZoomBadge() {
    zoomLabel.textContent = Math.round(scale * 100) + "%";
  }

  btnZoomIn.addEventListener("click", () => zoomAt(1.3, viewW / 2, viewH / 2));
  btnZoomOut.addEventListener("click", () => zoomAt(1 / 1.3, viewW / 2, viewH / 2));
  btnFit.addEventListener("click", fitToView);
  btnOneToOne.addEventListener("click", () => setScaleCentered(1.0));

  function evalHomography(H, u, v) {
    if (!H || H.length !== 3) return null;
    const w = H[2][0] * u + H[2][1] * v + H[2][2];
    if (!isFinite(w) || Math.abs(w) < 1e-12) return null;
    const x = (H[0][0] * u + H[0][1] * v + H[0][2]) / w;
    const y = (H[1][0] * u + H[1][1] * v + H[1][2]) / w;
    if (!isFinite(x) || !isFinite(y)) return null;
    return [x, y];
  }

  function imgToCanvas(u, v) {
    return [offsetX + (u + 0.5) * scale, offsetY + (v + 0.5) * scale];
  }

  function canvasToImgPixel(cx, cy) {
    const u = Math.floor((cx - offsetX) / scale);
    const v = Math.floor((cy - offsetY) / scale);
    return [u, v];
  }

  function drawLabel(text, x, y, fg, bg) {
    ctx.font = "600 12px system-ui, -apple-system, sans-serif";
    const padX = 5, padY = 3;
    const m = ctx.measureText(text);
    const tw = m.width;
    const th = 13;
    let lx = x;
    let ly = y;
    if (lx + tw + padX * 2 > viewW - 4) lx = x - tw - padX * 2 - 14;
    if (lx < 4) lx = 4;
    if (ly - th - padY < 4) ly = y + th + 14;
    if (ly + padY > viewH - 4) ly = viewH - padY - 4;

    ctx.fillStyle = bg || "rgba(15, 23, 42, 0.88)";
    ctx.fillRect(lx - padX, ly - th - padY + 2, tw + padX * 2, th + padY * 2);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.65)";
    ctx.lineWidth = 1;
    ctx.strokeRect(lx - padX, ly - th - padY + 2, tw + padX * 2, th + padY * 2);
    ctx.fillStyle = fg || "#F8FAFC";
    ctx.fillText(text, lx, ly);
  }

  function drawArrow(x1, y1, x2, y2, color, label) {
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 2) return;
    const angle = Math.atan2(dy, dx);
    const head = Math.min(14, Math.max(8, len * 0.18));

    ctx.lineCap = "round";
    // Contorno blanco para contraste
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    // Flecha de color
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    drawLabel(label, x2 + 8, y2 - 6, "#FFFFFF", "rgba(15, 23, 42, 0.88)");
  }

  function draw() {
    ctx.clearRect(0, 0, viewW, viewH);
    ctx.fillStyle = "#0B1120";
    ctx.fillRect(0, 0, viewW, viewH);

    if (!imgLoaded) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "14px system-ui, sans-serif";
      ctx.fillText("Cargando imagen...", 20, 32);
      return;
    }

    // 1. Imagen nativa con suavizado desactivado al hacer mucho zoom (píxeles nítidos)
    ctx.imageSmoothingEnabled = scale < 2.2;
    ctx.drawImage(img, offsetX, offsetY, imgW * scale, imgH * scale);

    // Borde sutil del fotograma real
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(offsetX, offsetY, imgW * scale, imgH * scale);

    // 2. Ejes proyectados +X / +Y (H^-1)
    if (renderArgs.ejes) {
      const o = imgToCanvas(renderArgs.ejes.origen[0], renderArgs.ejes.origen[1]);
      const ex = imgToCanvas(renderArgs.ejes.eje_x[0], renderArgs.ejes.eje_x[1]);
      const ey = imgToCanvas(renderArgs.ejes.eje_y[0], renderArgs.ejes.eje_y[1]);
      drawArrow(o[0], o[1], ex[0], ex[1], "#D55E00", "+X (100mm)");
      drawArrow(o[0], o[1], ey[0], ey[1], "#009E73", "+Y (100mm)");
    }

    // 3. Puntos de calibración (paleta Okabe-Ito)
    const alertasSet = new Set(renderArgs.alertas || []);
    const filaActiva = renderArgs.fila_activa;
    const puntos = renderArgs.puntos || [];
    for (let i = 0; i < puntos.length; i++) {
      const p = puntos[i];
      const u = Number(p.u), v = Number(p.v);
      if (!isFinite(u) || !isFinite(v)) continue;
      const pt = imgToCanvas(u, v);
      const x = pt[0], y = pt[1];
      const esAlerta = alertasSet.has(i);
      const esActivo = (filaActiva !== null && filaActiva !== undefined && i === filaActiva);

      if (esAlerta) {
        const r = 8;
        ctx.beginPath();
        ctx.moveTo(x, y - r - 2);
        ctx.lineTo(x + r + 2, y);
        ctx.lineTo(x, y + r + 2);
        ctx.lineTo(x - r - 2, y);
        ctx.closePath();
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(x, y - r);
        ctx.lineTo(x + r, y);
        ctx.lineTo(x, y + r);
        ctx.lineTo(x - r, y);
        ctx.closePath();
        ctx.fillStyle = "#D55E00";
        ctx.fill();
      } else {
        const r = 6;
        if (esActivo) {
          ctx.beginPath();
          ctx.arc(x, y, r + 6, 0, Math.PI * 2);
          ctx.strokeStyle = "#009E73";
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(x, y, r + 2, 0, Math.PI * 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = esActivo ? "#009E73" : "#0072B2";
        ctx.fill();
      }

      const txt = i + ": [" + Math.round(u) + "," + Math.round(v) + "]" + (esAlerta ? " !" : "");
      drawLabel(txt, x + 10, y - 8, "#FFFFFF", "rgba(15, 23, 42, 0.86)");
    }

    // 4. Punto de prueba activo (cruz + cuadrado púrpura)
    if (renderArgs.prueba_uv && renderArgs.prueba_uv.length === 2) {
      const pu = Number(renderArgs.prueba_uv[0]);
      const pv = Number(renderArgs.prueba_uv[1]);
      if (isFinite(pu) && isFinite(pv)) {
        const pt = imgToCanvas(pu, pv);
        const x = pt[0], y = pt[1];
        const arm = 14;
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(x - arm, y); ctx.lineTo(x + arm, y);
        ctx.moveTo(x, y - arm); ctx.lineTo(x, y + arm);
        ctx.stroke();
        ctx.strokeRect(x - 7, y - 7, 14, 14);

        ctx.strokeStyle = "#CC79A7";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - arm, y); ctx.lineTo(x + arm, y);
        ctx.moveTo(x, y - arm); ctx.lineTo(x, y + arm);
        ctx.stroke();
        ctx.strokeRect(x - 7, y - 7, 14, 14);

        drawLabel("PRUEBA [" + Math.round(pu) + "," + Math.round(pv) + "]", x + 16, y + 14, "#FBCFE8", "rgba(15, 23, 42, 0.9)");
      }
    }

    // 5. Seguimiento del cursor en vivo (crosshair + cuadro de píxel exacto + tooltip)
    if (hoverValid) {
      const cx = hoverCanvasX;
      const cy = hoverCanvasY;

      // Líneas guía en cruz sobre todo el visor
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, viewH);
      ctx.moveTo(0, cy); ctx.lineTo(viewW, cy);
      ctx.stroke();

      ctx.strokeStyle = "rgba(253, 224, 71, 0.9)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, 0); ctx.lineTo(cx, viewH);
      ctx.moveTo(0, cy); ctx.lineTo(viewW, cy);
      ctx.stroke();
      ctx.restore();

      // Cuando hay zoom >= 2.5x, resalta el contorno exacto del píxel nativo [u, v]
      if (scale >= 2.5) {
        const pxX = offsetX + hoverU * scale;
        const pxY = offsetY + hoverV * scale;
        ctx.strokeStyle = "#FDE047";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(pxX, pxY, scale, scale);
      }

      // Tooltip flotante junto al cursor
      const mm = evalHomography(renderArgs.H, hoverU, hoverV);
      const txtHover = "[" + hoverU + ", " + hoverV + "]" +
        (mm ? " | (" + mm[0].toFixed(1) + ", " + mm[1].toFixed(1) + " mm)" : "");
      drawLabel(txtHover, cx + 14, cy - 12, "#FDE047", "rgba(15, 23, 42, 0.94)");
    }
  }

  function updateHoverFromEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    hoverCanvasX = mx;
    hoverCanvasY = my;

    if (!imgLoaded) {
      hoverValid = false;
      return;
    }
    const uv = canvasToImgPixel(mx, my);
    const u = uv[0], v = uv[1];
    if (u >= 0 && u < imgW && v >= 0 && v < imgH) {
      hoverValid = true;
      hoverU = u;
      hoverV = v;
      hudCursor.textContent = "Cursor nativo: U = " + u + " px, V = " + v + " px";
      const mm = evalHomography(renderArgs.H, u, v);
      hudMm.textContent = mm
        ? "| Frente [0,0]: X = " + mm[0].toFixed(1) + " mm, Y = " + mm[1].toFixed(1) + " mm"
        : "";
    } else {
      hoverValid = false;
      hudCursor.textContent = "Cursor fuera de la imagen (" + imgW + "×" + imgH + " px)";
      hudMm.textContent = "";
    }
  }

  // ---- Eventos de ratón ----
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    zoomAt(factor, mx, my);
    updateHoverFromEvent(e);
    draw();
  }, { passive: false });

  canvas.addEventListener("mousedown", (e) => {
    e.preventDefault();
    isPointerDown = true;
    isDragging = false;
    dragButton = e.button;
    const rect = canvas.getBoundingClientRect();
    downX = lastDragX = e.clientX - rect.left;
    downY = lastDragY = e.clientY - rect.top;
    if (toolMode === "pan" || dragButton === 1 || dragButton === 2) {
      isDragging = true;
      updateCursorClass();
    }
  });

  window.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (isPointerDown) {
      const dist = Math.hypot(mx - downX, my - downY);
      if (!isDragging && dist >= 5) {
        isDragging = true;
        updateCursorClass();
      }
      if (isDragging) {
        offsetX += (mx - lastDragX);
        offsetY += (my - lastDragY);
        lastDragX = mx;
        lastDragY = my;
        updateHoverFromEvent(e);
        draw();
        return;
      }
    }

    if (mx >= 0 && mx <= rect.width && my >= 0 && my <= rect.height) {
      updateHoverFromEvent(e);
      draw();
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (!isPointerDown) return;
    const wasDragging = isDragging;
    const btn = dragButton;
    isPointerDown = false;
    isDragging = false;
    updateCursorClass();

    if (!wasDragging && btn === 0 && toolMode === "click" && imgLoaded) {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const uv = canvasToImgPixel(mx, my);
      const u = uv[0], v = uv[1];
      if (u >= 0 && u < imgW && v >= 0 && v < imgH) {
        clickCounter += 1;
        setComponentValue({
          u: u,
          v: v,
          click_id: Date.now() + "_" + clickCounter
        });
      }
    }
  });

  canvas.addEventListener("mouseleave", () => {
    if (!isPointerDown) {
      hoverValid = false;
      hudCursor.textContent = "Mueve el cursor sobre la imagen para ver [U, V]";
      hudMm.textContent = "";
      draw();
    }
  });

  window.addEventListener("resize", () => {
    resizeCanvas();
    draw();
  });

  // ---- Recepción de props desde Python (Streamlit) ----
  window.addEventListener("message", (event) => {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const prevH = renderArgs.canvas_h;
    renderArgs = Object.assign(renderArgs, args);

    if (prevH !== renderArgs.canvas_h || canvas.width === 0) {
      resizeCanvas();
    }

    setTool(toolMode); // actualiza texto de ayuda según modo_accion

    const newImgId = args.img_id || null;
    if (args.img_uri && newImgId !== lastImgId) {
      lastImgId = newImgId;
      imgLoaded = false;
      const nuevaImg = new Image();
      nuevaImg.onload = () => {
        img = nuevaImg;
        imgW = Number(args.img_w) || nuevaImg.naturalWidth;
        imgH = Number(args.img_h) || nuevaImg.naturalHeight;
        imgLoaded = true;
        resizeCanvas();
        fitToView();
      };
      nuevaImg.src = args.img_uri;
    } else {
      draw();
      const totalH = Math.ceil(shell.getBoundingClientRect().height) + 4;
      setFrameHeight(totalH);
    }
  });

  // Inicialización del componente
  resizeCanvas();
  sendToStreamlit("streamlit:componentReady", { apiVersion: 1 });
})();
</script>
</body>
</html>
"""


def asegurar_visor_html(carpeta: str = DIR_VISOR_COMPONENT) -> str:
    """
    Crea o actualiza automáticamente visor_calibracion/index.html junto a los scripts
    para el componente Canvas nativo de Streamlit (zoom, pan y seguimiento del cursor).
    """
    os.makedirs(carpeta, exist_ok=True)
    ruta_html = os.path.join(carpeta, "index.html")
    contenido_actual = None
    if os.path.isfile(ruta_html):
        try:
            with open(ruta_html, "r", encoding="utf-8") as f:
                contenido_actual = f.read()
        except OSError:
            contenido_actual = None
    if contenido_actual != VISOR_CAL_HTML:
        with open(ruta_html, "w", encoding="utf-8") as f:
            f.write(VISOR_CAL_HTML)
    return carpeta
