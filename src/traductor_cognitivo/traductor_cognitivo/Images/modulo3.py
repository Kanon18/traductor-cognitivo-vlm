import copy
import json
import re

import cv2
import numpy as np

# ==========================================
# CALIBRACIÓN (homografía planar)
# ==========================================
# 1. Coordenadas en píxeles (Tu clic visual)
puntos_imagen = np.array([
    [494, 613],     # Píxel del Centro FRONTAL de la base
    [1075, 475],    # Píxel del Punto de calibración 1 (Cubo 1)
    [794, 83],      # Píxel del Punto de calibración 2 (Cubo 2)
    [79, 196],      # Píxel del Punto de calibración 3 (Cubo 3)
    [0, 0],         # Píxel del Punto de calibración 4 (REEMPLAZAR)
    [0, 0],         # Píxel del Punto de calibración 5 (REEMPLAZAR)
    [0, 0],         # Píxel del Punto de calibración 6 (REEMPLAZAR)
    [0, 0],         # Píxel del Punto de calibración 7 (REEMPLAZAR)
    [0, 0]          # Píxel del Punto de calibración 8 (REEMPLAZAR)
], dtype="float32")

# 2. Coordenadas físicas medidas desde el FRENTE
# Como mediste desde el frente y el píxel es el frente, este es tu origen [0,0]
puntos_reales_frente = np.array([
    [0, 0],           # Origen de medición (Frente de la base)
    [53, -215],       # Medida real al Punto de calibración 1 (Cubo 1)
    [196, -110],      # Medida real al Punto de calibración 2 (Cubo 2)
    [155, 155],       # Medida real al Punto de calibración 3 (Cubo 3)
    [0, 0],           # Medida real al Punto de calibración 4 (REEMPLAZAR)
    [0, 0],           # Medida real al Punto de calibración 5 (REEMPLAZAR)
    [0, 0],           # Medida real al Punto de calibración 6 (REEMPLAZAR)
    [0, 0],           # Medida real al Punto de calibración 7 (REEMPLAZAR)
    [0, 0]            # Medida real al Punto de calibración 8 (REEMPLAZAR)
], dtype="float32")

# 3. Calcular la Matriz de Homografía (Plano referenciado al frente)
matriz_homografia, estado = cv2.findHomography(puntos_imagen, puntos_reales_frente)

# 4. Desfase para referenciar el resultado al centro del robot (RoboDK)
# Trasladamos el punto calculado 65 mm hacia adelante para referenciarlo al centro del robot
DESFASE_X = 65.0 + 50 + 10
DESFASE_Y = 0.0
# Si defines (ANCHO, ALTO) de la cámara con la que tomaste 'puntos_imagen',
# el Módulo 3 verificará automáticamente que la imagen entrante coincida.
# IMPORTANTE: en modo físico (estricto=True) una discrepancia lanza ValueError y NO se mueve el robot.
# Con None la verificación queda desactivada (en modo físico se imprime un aviso).
# NOTA: tus puntos de calibración llegan hasta u=1075, por lo que parecen tomados en una imagen de
#       al menos 1280 px de ancho. Fija aquí la resolución real, p. ej. [1280, 960].
RESOLUCION_CALIBRACION = None  # Ejemplo: [1280, 960] o None para aceptar cualquiera


# ==========================================
# CONVERSIÓN PÍXEL -> MILÍMETROS
# ==========================================
def pixel_a_frente(u, v):
    """Transforma un píxel [u, v] a mm referenciados al FRENTE de la base."""
    pixel = np.array([[[u, v]]], dtype="float32")
    coordenada_fisica_frente = cv2.perspectiveTransform(pixel, matriz_homografia)
    x_frente, y_frente = coordenada_fisica_frente[0][0]
    return float(x_frente), float(y_frente)


def pixel_a_robot(u, v):
    """Transforma un píxel [u, v] a mm referenciados al CENTRO del robot (RoboDK)."""
    x_frente, y_frente = pixel_a_frente(u, v)
    return x_frente + DESFASE_X, y_frente + DESFASE_Y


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


def convertir_plan(json_robot, estricto=False):
    """
    Recibe el JSON del Módulo 2 y añade las coordenadas en mm (centro del robot)
    calculadas con la homografía sobre la resolución nativa de la imagen:
        origen_uv  -> origen_robot_mm
        destino_uv -> destino_robot_mm

    estricto=True (modo físico): si la resolución de la imagen no coincide con la de la calibración
    se lanza ValueError en lugar de solo imprimir un aviso, para no enviar coordenadas erróneas al robot.
    """
    plan = copy.deepcopy(_como_dict(json_robot))

    res_entrante = plan.get("resolucion_nativa")
    if RESOLUCION_CALIBRACION is None:
        if estricto:
            print(
                "⚠️ [AVISO MÓDULO 3]: RESOLUCION_CALIBRACION no está definida; no se puede verificar que la "
                "imagen entrante coincida con la resolución de la calibración."
            )
    elif res_entrante is not None and list(res_entrante) != list(RESOLUCION_CALIBRACION):
        mensaje = (
            f"La imagen entrante tiene resolución {res_entrante}, "
            f"pero la homografía fue calibrada en {RESOLUCION_CALIBRACION}. "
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
                x, y = pixel_a_robot(uv[0], uv[1])
                subtarea[clave_mm] = [round(x, 2), round(y, 2)]
    return plan


# --- PRUEBA DEL MÓDULO ---
if __name__ == "__main__":
    # Transformar el píxel objetivo (Simulando JSON del VLM)
    x_frente, y_frente = pixel_a_frente(290.0, 236.0)  # Píxel del Cubo 2
    x_centro_robot = x_frente + DESFASE_X
    y_centro_robot = y_frente + DESFASE_Y

    print(f"Píxel de entrada [u, v]: [290, 236]")
    print(f"Distancia desde el FRENTE calculada: [{x_frente:.2f} mm, {y_frente:.2f} mm]")
    print(f"Coordenada final para RoboDK (CENTRO): [{x_centro_robot:.2f} mm, {y_centro_robot:.2f} mm]")

    # Prueba de la interfaz con el Módulo 2: plan con la misma estructura que devuelve el Colab
    plan_demo = {
        "comando_original": "prueba de comunicacion exitosa",
        "plan_subtareas": [{
            "paso": 1, "accion": "pick_and_place", "objeto": "objeto_dummy",
            "origen_uv": [343, 87], "destino_uv": [285, 169],
            "angulo_yaw_grados": 0.0, "estrategia_agarre": "top_down"
        }]
    }
    print("\nPlan convertido (interfaz con el Módulo 2):")
    print(json.dumps(convertir_plan(plan_demo), indent=2, ensure_ascii=False))