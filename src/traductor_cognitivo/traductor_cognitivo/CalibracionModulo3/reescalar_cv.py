import cv2
import sys
import os
import numpy as np

# ==========================================
# VARIABLE GLOBAL DE ROTACIÓN (en grados)
# Ejemplos: 0 (sin rotación), 90, -90, 180, 45
# Positivo = sentido antihorario | Negativo = sentido horario
# ==========================================
ROTACION_GRADOS = 180


def rotar_imagen(img, angulo):
    """Rota la imagen sin recortar las esquinas si el ángulo no es múltiplo de 90."""
    if angulo == 0:
        return img
    elif angulo == 90 or angulo == -270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angulo == -90 or angulo == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif abs(angulo) == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    else:
        # Rotación arbitraria expandiendo el lienzo para no cortar la imagen
        h, w = img.shape[:2]
        centro = (w / 2, h / 2)
        matriz = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        cos = np.abs(matriz[0, 0])
        sin = np.abs(matriz[0, 1])

        nuevo_w = int((h * sin) + (w * cos))
        nuevo_h = int((h * cos) + (w * sin))

        matriz[0, 2] += (nuevo_w / 2) - centro[0]
        matriz[1, 2] += (nuevo_h / 2) - centro[1]

        return cv2.warpAffine(img, matriz, (nuevo_w, nuevo_h))


def reescalar_sin_deformar(ruta_imagen, ancho_obj, alto_obj, con_bordes=False, angulo=ROTACION_GRADOS):
    img = cv2.imread(ruta_imagen)
    if img is None:
        print(f"Error: No se pudo cargar '{ruta_imagen}'")
        return

    h_orig, w_orig = img.shape[:2]

    # 1. Calcular factor de escala manteniendo la relación de aspecto
    escala = min(ancho_obj / w_orig, alto_obj / h_orig)
    nuevo_w = int(round(w_orig * escala))
    nuevo_h = int(round(h_orig * escala))

    interpolacion = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_CUBIC
    img_reescalada = cv2.resize(img, (nuevo_w, nuevo_h), interpolation=interpolacion)

    # 2. Aplicar bordes si se solicitó antes o después (aquí se aplica al contenedor objetivo)
    if con_bordes:
        lienzo = np.zeros((alto_obj, ancho_obj, 3), dtype=np.uint8)
        x_offset = (ancho_obj - nuevo_w) // 2
        y_offset = (alto_obj - nuevo_h) // 2
        lienzo[y_offset:y_offset+nuevo_h, x_offset:x_offset+nuevo_w] = img_reescalada
        resultado = lienzo
    else:
        resultado = img_reescalada

    # 3. Aplicar rotación configurada en ROTACION_GRADOS
    if angulo != 0:
        resultado = rotar_imagen(resultado, angulo)

    h_final, w_final = resultado.shape[:2]
    res_final = f"{w_final}x{h_final}"

    # 4. Guardar conservando extensión y calidad
    nombre, ext = os.path.splitext(ruta_imagen)
    sufijo_rot = f"_rot{int(angulo)}" if angulo != 0 else ""
    ruta_salida = f"{nombre}_{res_final}{sufijo_rot}{ext}"

    cv2.imwrite(ruta_salida, resultado, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Original: {w_orig}x{h_orig} -> Guardada: {ruta_salida} ({res_final}, rotación: {angulo}°)")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Uso: python3 reescalar_cv.py <imagen> <ancho> <alto> [--bordes] [--rotar GRADOS]")
        print("Ejemplo: python3 reescalar_cv.py foto.jpg 640 480 --rotar -90")
        sys.exit(1)

    ruta = sys.argv[1]
    ancho = int(sys.argv[2])
    alto = int(sys.argv[3])
    bordes = "--bordes" in sys.argv

    # Permite usar la variable global por defecto o pasar --rotar por terminal
    angulo_final = ROTACION_GRADOS
    if "--rotar" in sys.argv:
        idx = sys.argv.index("--rotar")
        if idx + 1 < len(sys.argv):
            angulo_final = float(sys.argv[idx + 1])

    reescalar_sin_deformar(ruta, ancho, alto, bordes, angulo_final)
