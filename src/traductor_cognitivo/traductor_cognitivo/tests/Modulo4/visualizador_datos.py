import cv2
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Rutas basadas en tu árbol de directorios
RUTA_AUDIO = "tests/test2/orden.wav"
RUTA_IMAGEN = "tests/test2/escena.jpg"

def graficar_audio_completo(ruta_audio):
    print("Generando forma de onda y espectrograma alineados...")
    
    # Cargar el archivo de audio puro (.wav)
    y, sr = librosa.load(ruta_audio)
    
    # Calcular el espectrograma de Mel
    espectrograma = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    espectrograma_db = librosa.power_to_db(espectrograma, ref=np.max)
    
    # Crear la figura (sharex=True coordina los ejes X lógicamente)
    fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(10, 6), sharex=True)
    
    # ==========================================
    # 1. Gráfico Superior: Forma de Onda
    # ==========================================
    librosa.display.waveshow(y, sr=sr, ax=axs[0], color='blue')
    axs[0].set_title('Forma de Onda de la Señal Acústica (Audio Puro)')
    axs[0].set_ylabel('Amplitud')
    
    # TRUCO DE ALINEACIÓN: Crear un eje "fantasma" a la derecha
    divider0 = make_axes_locatable(axs[0])
    cax0 = divider0.append_axes("right", size="3%", pad=0.1)
    cax0.axis('off') # Lo ocultamos para que sea transparente
    
    # ==========================================
    # 2. Gráfico Inferior: Espectrograma de Mel
    # ==========================================
    img = librosa.display.specshow(espectrograma_db, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=axs[1])
    axs[1].set_title('Espectrograma de Mel (Entrada a la red neuronal Whisper)')
    axs[1].set_ylabel('Hz (Escala Mel)')
    axs[1].set_xlabel('Tiempo (s)')
    
    # Asignar la barra de color a su propia dimensión fija a la derecha
    divider1 = make_axes_locatable(axs[1])
    cax1 = divider1.append_axes("right", size="3%", pad=0.1)
    fig.colorbar(img, cax=cax1, format='%+2.0f dB')
    
    # Ajustar para que nada se solape
    plt.tight_layout()
    plt.show()

def graficar_canales_rgb(ruta_imagen):
    print("Generando descomposición RGB...")
    # OpenCV carga en BGR por defecto
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        print(f"Error: No se pudo cargar la imagen en {ruta_imagen}")
        return
        
    # Convertir a RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Separar canales (R, G, B)
    R, G, B = cv2.split(img_rgb)
    
    # Crear matrices de cero para visualizar los canales con su color real
    zeros = np.zeros_like(R)
    img_R = cv2.merge([R, zeros, zeros])
    img_G = cv2.merge([zeros, G, zeros])
    img_B = cv2.merge([zeros, zeros, B])
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    
    axs[0, 0].imshow(img_rgb)
    axs[0, 0].set_title('Imagen Original (RGB)')
    axs[0, 0].axis('off')
    
    axs[0, 1].imshow(img_R)
    axs[0, 1].set_title('Canal Rojo (R)')
    axs[0, 1].axis('off')
    
    axs[1, 0].imshow(img_G)
    axs[1, 0].set_title('Canal Verde (G)')
    axs[1, 0].axis('off')
    
    axs[1, 1].imshow(img_B)
    axs[1, 1].set_title('Canal Azul (B)')
    axs[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    graficar_audio_completo(RUTA_AUDIO)
    graficar_canales_rgb(RUTA_IMAGEN)
