import cv2
import numpy as np

# 1. Coordenadas en píxeles [u, v] extraídas de la imagen
# Reemplaza estos valores con los clics obtenidos en verificador_pixeles.py
puntos_imagen = np.array([
    [584, 298],  # Centro de la base del robot (Origen)
    [427, 639],  # Cubo 1
    [637, 789],  # Cubo 2
    [855, 646]   # Cubo 3
], dtype="float32")

# 2. Coordenadas físicas reales [X, Y] en milímetros
# Ejemplo usando una hoja A4 plana en la mesa (210mm x 297mm)
puntos_reales = np.array([
    [0, 0],         # Origen físico - Base del robot (X=0, Y=0) [mm]
    [250, -150],    # Distancia real al Cubo 1 [mm](EJEMPLO)
    [0, 380],       # Distancia real al Cubo 2 [mm](EJEMPLO)
    [250, 150]      # Distancia real al Cubo 3 [mm](EJEMPLO)
], dtype="float32")

# 3. Calcular la Matriz de Homografía
matriz_homografia, estado = cv2.findHomography(puntos_imagen, puntos_reales)
print("Matriz de Homografía calculada:\n", matriz_homografia)

# 4. Prueba de transformación del píxel del objeto (JSON del VLM)
# Supongamos que el VLM nos pide ir al Cubo 2 (637, 789)
pixel_vlm = np.array([[[637.0, 789.0]]], dtype="float32")

# 5. Aplicar la matriz matemática para obtener (X, Y)
coordenada_fisica = cv2.perspectiveTransform(pixel_vlm, matriz_homografia)
x_real, y_real = coordenada_fisica[0][0]

print(f"\nPíxel de entrada [u, v]: [637, 789]")
print(f"Coordenada física calculada [X, Y]: [{x_real:.2f} mm, {y_real:.2f} mm]")
