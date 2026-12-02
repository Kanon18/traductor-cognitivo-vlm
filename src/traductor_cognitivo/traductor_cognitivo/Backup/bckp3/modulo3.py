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
    [786, 234],     # Píxel del Centro FRONTAL de la base
    [245, 366],    # Píxel del Punto de calibración 1 (Cubo 1)
    [511, 726],      # Píxel del Punto de calibración 2 (Cubo 2)
    [831, 282],      # Píxel del Punto de calibración 3 (Cubo 3)
    [1172, 621],         # Píxel del Punto de calibración 4 (REEMPLAZAR)
    [586, 432],         # Píxel del Punto de calibración 5 (REEMPLAZAR)
    [788, 634],         # Píxel del Punto de calibración 6 (REEMPLAZAR)
    [985, 441],         # Píxel del Punto de calibración 7 (REEMPLAZAR)
    [1135, 365]          # Píxel del Punto de calibración 8 (REEMPLAZAR)
], dtype="float32")

# 2. Coordenadas físicas medidas desde el FRENTE
# Como mediste desde el frente y el píxel es el frente, este es tu origen [0,0]
puntos_reales_frente = np.array([
    [0, 0],           # Origen de medición (Frente de la base)
    [53, -215],       # Medida real al Punto de calibración 1 (Cubo 1)
    [196, -110],      # Medida real al Punto de calibración 2 (Cubo 2)
    [20, 18],       # Medida real al Punto de calibración 3 (Cubo 3)
    [155, 155],           # Medida real al Punto de calibración 4 (REEMPLAZAR)
    [80, -80],           # Medida real al Punto de calibración 5 (REEMPLAZAR)
    [160, 0],           # Medida real al Punto de calibración 6 (REEMPLAZAR)
    [80, 80],           # Medida real al Punto de calibración 7 (REEMPLAZAR)
    [50, 140]            # Medida real al Punto de calibración 8 (REEMPLAZAR)
], dtype="float32")

# 3. Calcular la Matriz de Homografía (Plano referenciado al frente)
matriz_homografia, estado = cv2.findHomography(puntos_imagen, puntos_reales_frente)

# 4. Desfase para referenciar el resultado al centro del robot (RoboDK)
# Trasladamos el punto calculado 65 mm hacia adelante para referenciarlo al centro del robot
DESFASE_X = 65.0 + 50 + 30
DESFASE_Y = 20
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


"""
# 4. Bucle interactivo para pruebas de píxeles
while True:
    entrada = input("Ingresa un píxel [u, v] separado por coma (o 'q' para salir): ")
    
    if entrada.strip().lower() == 'q':
        print("\nSaliendo del verificador de coordenadas del Módulo 3.")
        sys.exit(0)
        
    try:
        # Extraer y limpiar los valores ingresados por el usuario
        valores = entrada.split(',')
        u_ingresado = float(valores[0].strip())
        v_ingresado = float(valores[1].strip())
        
        # Transformar el píxel objetivo (Simulando JSON del VLM)
        pixel_vlm = np.array([[[u_ingresado, v_ingresado]]], dtype="float32") 
        coordenada_fisica_frente = cv2.perspectiveTransform(pixel_vlm, matriz_homografia)
        x_frente, y_frente = coordenada_fisica_frente[0][0]

        # 5. Aplicar el desfase al resultado final para RoboDK
        x_centro_robot = x_frente + DESFASE_X
        y_centro_robot = y_frente + DESFASE_Y

        print(f"\n📍 Píxel analizado [u, v]: [{u_ingresado}, {v_ingresado}]")
        print(f"📏 Distancia desde el FRENTE calculada: [{x_frente:.2f} mm, {y_frente:.2f} mm]")
        print(f"🤖 Coordenada final para RoboDK (CENTRO): [{x_centro_robot:.2f} mm, {y_centro_robot:.2f} mm]\n")
        
    except (ValueError, IndexError):
        print("\n⚠️ Entrada inválida. Por favor, ingresa dos números separados por coma (ejemplo: 400, 50)\n")
"""