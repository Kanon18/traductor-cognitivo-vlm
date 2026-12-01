import cv2
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
import os
import time
import requests

# ==========================================
# CONFIGURACIÓN GLOBAL
# ==========================================
MODO_CAMARA = "test" # "usb", "ip", o "test"
Modelo_Whisper = "small" # tiny, base, small, (medium, large, turbo => requieren GPU dedicada)
URL_TAILSCALE = "http://100.76.115.63:8000" # Usa la IP real que te dio Colab

# Rutas para el modo test
RUTA_TEST_AUDIO = "test1/orden.wav"
RUTA_TEST_IMAGEN = "test1/escena.jpg"

class CapturaMultimodal:
    def __init__(self, modo_camara):
        self.modo_camara = modo_camara
        self.url_ip = None
        
        print("Iniciando Módulo 1 (Captura Multimodal)...")
        
        if self.modo_camara == "ip":
            print("\n--- Configuración de IP Webcam ---")
            ip_input = input("Ingresa la IP y puerto (ejemplo: 192.168.1.15:8080): ").strip()
            if not ip_input.startswith("http://"):
                ip_input = f"http://{ip_input}"
            self.url_ip = f"{ip_input}/video"
            print(f"✅ Cámara IP configurada en: {self.url_ip}\n")
            
        print(f"Cargando modelo Whisper ({Modelo_Whisper}) para reconocimiento de voz...")
        self.modelo_voz = WhisperModel(Modelo_Whisper, device="cpu", compute_type="int8")
        
    def capturar_foto(self, nombre_archivo="escena.jpg"):
        if self.modo_camara == "test":
            print(f"Modo Test: Usando imagen estática '{RUTA_TEST_IMAGEN}'")
            return RUTA_TEST_IMAGEN

        print(f"Activando cámara (Modo: {self.modo_camara})...")
        fuente = 0 if self.modo_camara == "usb" else self.url_ip
            
        cap = cv2.VideoCapture(fuente)
        if not cap.isOpened():
            print("❌ Error: No se pudo acceder a la cámara.")
            return None
            
        for _ in range(10): cap.read()
            
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(nombre_archivo, frame)
            print(f"✅ Foto guardada exitosamente como '{nombre_archivo}'")
        else:
            print("❌ Error al capturar el fotograma.")
        
        cap.release()
        return nombre_archivo

    def grabar_audio(self, duracion=5, fs=44100, nombre_archivo="orden.wav"):
        if self.modo_camara == "test":
            print(f"Modo Test: Usando audio estático '{RUTA_TEST_AUDIO}'")
            return RUTA_TEST_AUDIO

        print(f"\n🎤 Habla ahora... (Grabando {duracion} segundos)")
        grabacion = sd.rec(int(duracion * fs), samplerate=fs, channels=1)
        sd.wait()
        write(nombre_archivo, fs, grabacion)
        print("✅ Grabación finalizada.")
        return nombre_archivo

    def transcribir_voz(self, archivo_audio):
        print("Transcribiendo orden...")
        segmentos, info = self.modelo_voz.transcribe(archivo_audio, beam_size=5, language="es")
        texto_completo = "".join(segmento.text + " " for segmento in segmentos)
        return texto_completo.strip()

# --- PRUEBA DEL MÓDULO ---
if __name__ == "__main__":
    modulo = CapturaMultimodal(MODO_CAMARA)
    
    while True:
        opcion = input("\nPresiona ENTER para procesar (o escribe 'q' para salir): ")
        if opcion.lower() == 'q':
            break
            
        # 1. Grabación / Carga
        archivo_wav = modulo.grabar_audio(duracion=4)
        archivo_img = modulo.capturar_foto()
        
       # 2. Procesamiento y Cronometría
        if archivo_img and archivo_wav:
            inicio = time.perf_counter()
            instruccion = modulo.transcribir_voz(archivo_wav)
            fin = time.perf_counter()
            
            tiempo_ejecucion = fin - inicio
            
            print("\n" + "="*50)
            print(" RESUMEN DEL MÓDULO 1 ")
            print(f" Imagen procesada: {archivo_img}")
            print(f" Orden transcrita: '{instruccion}'")
            print(f" Latencia Whisper: {tiempo_ejecucion:.4f} segundos")
            print("="*50)
            
            # --- NUEVO BLOQUE: ENVÍO AL MÓDULO 2 ---
            url_endpoint = f"{URL_TAILSCALE}/inferir"
            print(f"\n🚀 Enviando datos al servidor en la nube ({url_endpoint})...")
            try:
                # Abrimos la imagen en modo binario
                with open(archivo_img, 'rb') as img_file:
                    # Empaquetamos la imagen y el texto
                    archivos = {'imagen': (archivo_img, img_file, 'image/jpeg')}
                    datos = {'instruccion': instruccion}
                    
                    # Realizamos la petición HTTP POST
                    t0 = time.perf_counter()
                    respuesta = requests.post(url_endpoint, files=archivos, data=datos, timeout=60)
                    print(f" Round-trip red: {time.perf_counter() - t0:.3f} s")
                    
                if respuesta.status_code == 200:
                    print("\n✅ ¡Conexión y respuesta exitosa del servidor!")
                    print("JSON Recibido:")
                    print(respuesta.json()['json_robot'])
                else:
                    print(f"\n❌ Error del servidor. Código HTTP: {respuesta.status_code}")
                    print(respuesta.text)
                    
            except Exception as e:
                print(f"\n❌ Error de conexión de red: {e}")
