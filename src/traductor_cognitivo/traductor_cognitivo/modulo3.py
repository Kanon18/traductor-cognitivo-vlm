import copy
import json
import re
import threading

import cv2
import numpy as np

import calibracion_mesa as _cal

# ==========================================
# ESTADO ACTIVO DE CALIBRACIÓN (recargable en caliente desde el HMI)
# ==========================================
_LOCK = threading.RLock()

puntos_imagen = np.empty((0, 2), dtype="float32")
puntos_reales_frente = np.empty((0, 2), dtype="float32")
matriz_homografia = np.eye(3, dtype="float64")
estado = None

# Compatibilidad con accesos directos existentes
DESFASE_X = 145.0
DESFASE_Y = 20.0
DESFASES_ROBOT = {
    "Niryo": (DESFASE_X, DESFASE_Y),
    "Dobot": (80.0, 0.0),
}
RESOLUCION_CALIBRACION = None
_META_CALIBRACION = {}


def recargar_calibracion(ruta: str = _cal.RUTA_CALIBRACION_JSON):
    """
    Carga calibracion_modulo3.json (o el respaldo integrado si aún no existe),
    recalcula la matriz de homografía y actualiza los parámetros en memoria
    sin reiniciar CommunicationNode ni RoboDK.
    """
    global puntos_imagen, puntos_reales_frente, matriz_homografia, estado
    global DESFASE_X, DESFASE_Y, DESFASES_ROBOT, RESOLUCION_CALIBRACION, _META_CALIBRACION

    with _LOCK:
        datos = _cal.cargar_datos_calibracion(ruta)
        diag = _cal.calcular_homografia_y_diagnostico(datos["puntos"])
        if not diag["ok"]:
            raise ValueError(f"[MÓDULO 3] Calibración inválida: {diag['error_msg']}")

        puntos_imagen = diag["puntos_imagen"]
        puntos_reales_frente = diag["puntos_reales_frente"]
        matriz_homografia = diag["H"]
        estado = diag["estado"]

        desfases_dict = {}
        for robot, (dx, dy) in datos["desfases_robot"].items():
            desfases_dict[robot] = (float(dx), float(dy))
        DESFASES_ROBOT = desfases_dict

        dx_niryo, dy_niryo = DESFASES_ROBOT.get("Niryo", (145.0, 20.0))
        DESFASE_X = dx_niryo
        DESFASE_Y = dy_niryo

        RESOLUCION_CALIBRACION = (
            list(datos["resolucion_calibracion"]) if datos["resolucion_calibracion"] is not None else None
        )
        _META_CALIBRACION = {
            "origen_archivo": datos.get("origen_archivo", "defecto_integrado"),
            "actualizado_en": datos.get("actualizado_en"),
            "n_puntos": len(datos["puntos"]),
            "error_rms_mm": diag["error_rms_mm"],
            "error_max_mm": diag["error_max_mm"],
            "resolucion_calibracion": RESOLUCION_CALIBRACION,
            "rotacion_grados": datos.get("rotacion_grados", 0),
            "desfases_robot": copy.deepcopy(datos["desfases_robot"]),
        }
        return copy.deepcopy(_META_CALIBRACION)


def obtener_resumen_calibracion():
    """Devuelve metadatos de la calibración activa en memoria (usado por el HMI)."""
    with _LOCK:
        return copy.deepcopy(_META_CALIBRACION)


# Carga inicial automática al importar el módulo
recargar_calibracion()


# ==========================================
# CONVERSIÓN PÍXEL -> MILÍMETROS
# ==========================================
def pixel_a_frente(u, v):
    """Transforma un píxel [u, v] a mm referenciados al FRENTE de la base."""
    with _LOCK:
        H = matriz_homografia
    pixel = np.array([[[u, v]]], dtype="float32")
    coordenada_fisica_frente = cv2.perspectiveTransform(pixel, H)
    x_frente, y_frente = coordenada_fisica_frente[0][0]
    return float(x_frente), float(y_frente)


def pixel_a_robot(u, v, tipo_robot="Niryo"):
    """Transforma un píxel [u, v] a mm referenciados al CENTRO del robot (RoboDK)."""
    with _LOCK:
        dx, dy = DESFASES_ROBOT.get(tipo_robot, (DESFASE_X, DESFASE_Y))
    x_frente, y_frente = pixel_a_frente(u, v)
    return x_frente + dx, y_frente + dy


# ==========================================
# INTERFAZ CON EL MÓDULO 2 (JSON del VLM)
# ==========================================
def _como_dict(json_robot):
    """Acepta el plan como dict (lo normal: ya parseado por el Módulo 2) o como texto JSON."""
    if isinstance(json_robot, dict):
        return json_robot
    if isinstance(json_robot, str):
        texto = re.sub(r"^```(?:json)?\s*|\s*```$", "", json_robot.strip())
        return json.loads(texto)
    raise TypeError(f"Formato de plan no soportado: {type(json_robot).__name__}")


def convertir_plan(json_robot, estricto=False, tipo_robot="Niryo"):
    """
    Recibe el JSON del Módulo 2 y añade las coordenadas en mm (centro del robot)
    calculadas con la homografía sobre la resolución nativa de la imagen:
        origen_uv  -> origen_robot_mm
        destino_uv -> destino_robot_mm

    estricto=True (modo físico): si la resolución de la imagen no coincide con la de la calibración
    se lanza ValueError en lugar de solo imprimir un aviso, para no enviar coordenadas erróneas al robot.
    tipo_robot: selecciona el desfase (DESFASES_ROBOT) correspondiente al manipulador activo.
    """
    plan = copy.deepcopy(_como_dict(json_robot))

    with _LOCK:
        res_cal = list(RESOLUCION_CALIBRACION) if RESOLUCION_CALIBRACION is not None else None

    res_entrante = plan.get("resolucion_nativa")
    if res_cal is None:
        if estricto:
            print(
                "⚠️ [AVISO MÓDULO 3]: RESOLUCION_CALIBRACION no está definida; no se puede verificar que la "
                "imagen entrante coincida con la resolución de la calibración."
            )
    elif res_entrante is not None and list(res_entrante) != res_cal:
        mensaje = (
            f"La imagen entrante tiene resolución {res_entrante}, "
            f"pero la homografía fue calibrada en {res_cal}. "
            f"Recalibra 'puntos_imagen' si cambiaste de cámara."
        )
        if estricto:
            raise ValueError(f"[MÓDULO 3] {mensaje}")
        print(f"⚠️ [AVISO MÓDULO 3]: {mensaje}")

    for subtarea in plan.get("plan_subtareas", []):
        for clave_uv, clave_mm in (("origen_uv", "origen_robot_mm"),
                                   ("destino_uv", "destino_robot_mm")):
            uv = subtarea.get(clave_uv)
            if uv is not None:
                x, y = pixel_a_robot(uv[0], uv[1], tipo_robot=tipo_robot)
                subtarea[clave_mm] = [round(x, 2), round(y, 2)]
    return plan
