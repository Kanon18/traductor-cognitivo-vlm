import cv2
import os

# Inicializar la cámara (el índice 0 suele ser la webcam USB por defecto en Ubuntu)
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara. Verifica la conexión USB.")
    exit()

print("Presiona la barra ESPACIADORA para tomar una foto.")
print("Presiona ESC para salir.")

photo_count = 1

while True:
    # Capturar fotograma por fotograma
    ret, frame = cap.read()
    
    if not ret:
        print("Error: No se pudo leer el fotograma de la cámara.")
        break
        
    # Mostrar la vista previa
    cv2.imshow("Vista previa de la cámara", frame)
    
    # Esperar por la pulsación de una tecla (1 milisegundo)
    key = cv2.waitKey(1) & 0xFF
    
    # Si se presiona ESC (código ASCII 27), salir del bucle
    if key == 27:
        print("Saliendo...")
        break
        
    # Si se presiona la barra ESPACIADORA (código ASCII 32), guardar la imagen
    elif key == 32:
        filename = f"foto_capturada_{photo_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"¡Fotografía guardada como {filename} en el directorio actual!")
        photo_count += 1

# Liberar la cámara y cerrar las ventanas
cap.release()
cv2.destroyAllWindows()
