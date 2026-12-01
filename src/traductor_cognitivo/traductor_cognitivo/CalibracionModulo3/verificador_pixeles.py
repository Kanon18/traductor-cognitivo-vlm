import cv2
import os

# Variables globales
coordenadas = []
mouse_x = 0
mouse_y = 0
img_w = 0
img_h = 0

def dibujar_texto_con_fondo(img, texto, x, y, es_hover=False):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.6 if es_hover else 0.5
    grosor = 2 if es_hover else 1
    color_texto = (255, 255, 0) if es_hover else (0, 255, 0) 
    color_fondo = (0, 0, 0) 

    (text_w, text_h), baseline = cv2.getTextSize(texto, fuente, escala, grosor)
    
    offset_x = 15 if es_hover else 10
    offset_y = 15 if es_hover else 10
    
    text_x = x + offset_x
    text_y = y + offset_y + text_h if es_hover else y - offset_y

    if text_x + text_w > img_w:
        text_x = x - text_w - offset_x 

    if text_x < 0:
        text_x = 5

    if text_y + baseline > img_h:
        text_y = y - offset_y 

    if text_y - text_h < 0:
        text_y = text_h + 5

    cv2.rectangle(img, 
                  (text_x - 3, text_y - text_h - 3), 
                  (text_x + text_w + 3, text_y + baseline), 
                  color_fondo, 
                  -1)
    
    cv2.putText(img, texto, (text_x, text_y), fuente, escala, color_texto, grosor)


def obtener_pixeles(event, x, y, flags, param):
    global mouse_x, mouse_y, img_marcas
    
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_x = x
        mouse_y = y

    elif event == cv2.EVENT_LBUTTONDOWN:
        print(f"📍 Clic detectado en Píxel [u, v]: [{x}, {y}]")
        coordenadas.append((x, y))
        
        cv2.circle(img_marcas, (x, y), 5, (0, 0, 255), -1)
        texto = f"[{x}, {y}]"
        dibujar_texto_con_fondo(img_marcas, texto, x, y, es_hover=False)


if __name__ == "__main__":
    print("="*50)
    # 1. Permite ingresar el nombre de la imagen desde la terminal
    ruta_imagen = input("Ingresa el nombre de la imagen con su extensión (ej. fotoMesa1.jpeg): ")
    
    img_original = cv2.imread(ruta_imagen)
    
    if img_original is None:
        print(f"Error: No se encontró la imagen en la ruta '{ruta_imagen}'. Asegúrate de que esté en la misma carpeta.")
        exit()

    # 2. Líneas de reescalamiento comentadas
    # h, w = img_original.shape[:2]
    # escala = 1280 / max(h, w)
    # nuevo_w = int(w * escala)
    # nuevo_h = int(h * escala)
    # img_limpia = cv2.resize(img_original, (nuevo_w, nuevo_h))
    # print(f"Resolución escalada para verificar: {nuevo_w}x{nuevo_h}")
    
    # Abrir la imagen en su resolución original
    img_limpia = img_original.copy()
    
    img_h, img_w = img_limpia.shape[:2]
    print(f"Resolución original para verificar: {img_w}x{img_h}")
    img_marcas = img_limpia.copy()

    # Mantiene WINDOW_NORMAL para que la ventana se adapte a tu pantalla sin alterar 
    # la matriz real de la imagen. Los clics seguirán reportando las coordenadas originales.
    cv2.namedWindow("Verificador de Pixeles VLM", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Verificador de Pixeles VLM", 1000, 750) 
    
    cv2.setMouseCallback("Verificador de Pixeles VLM", obtener_pixeles)

    print("="*50)
    print("🖥️  VERIFICADOR DE PÍXELES PARA MÓDULO 2 (VLM)")
    print("="*50)
    print("1. Mueve el ratón para ver las coordenadas en tiempo real.")
    print("2. Haz clic para marcar un punto permanentemente.")
    print("3. Presiona la tecla 'c' para BORRAR todas las marcas.")
    print("\n[Presiona la tecla 'ESC' en la ventana de la imagen para cerrar]")
    print("-" * 50)

    while True:
        img_mostrar = img_marcas.copy()
        
        texto_hover = f"Hover: [{mouse_x}, {mouse_y}]"
        dibujar_texto_con_fondo(img_mostrar, texto_hover, mouse_x, mouse_y, es_hover=True)
        
        cv2.imshow("Verificador de Pixeles VLM", img_mostrar)
        
        tecla = cv2.waitKey(1) & 0xFF
        
        if tecla == 27:
            break
            
        elif tecla == ord('c') or tecla == ord('C'):
            img_marcas = img_limpia.copy()
            coordenadas.clear()
            print("🧹 Marcas borradas de la imagen.")

    cv2.destroyAllWindows()
    print("\n✅ Verificación finalizada.")
