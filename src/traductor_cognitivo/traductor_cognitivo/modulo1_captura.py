import os
import shutil
import subprocess
import time
from typing import Optional

import cv2
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

# ==========================================
# CONFIGURACIÓN GLOBAL
# ==========================================
MODO_CAMARA = "usb"     # "usb", "ip", o "test" (controla SOLO la adquisición visual)
MODO_AUDIO = "mic"       # "mic" (micrófono local), "ip" (stream de red), o "test" (.wav estático)
Modelo_Whisper = "small" # tiny, base, small, (medium, large, turbo => requieren GPU dedicada)

# Rutas por defecto para los modos "test"
RUTA_TEST_AUDIO = "tests/Modulo1/test1/orden.wav"
RUTA_TEST_IMAGEN = "Images/MesaTrabajo1.jpeg"  # "Images/foto_capturada_2.jpg"


class CapturaMultimodal:
    def __init__(
        self,
        modo_camara: str = MODO_CAMARA,
        modo_audio: Optional[str] = None,
        modelo_whisper: str = Modelo_Whisper,
        cargar_whisper: bool = True,
        url_camara_ip: Optional[str] = None,
        url_audio_ip: Optional[str] = None,
    ):
        """
        Desacopla el origen de cámara ('test', 'usb', 'ip') del origen de audio ('mic', 'ip', 'test').
        Compatibilidad retroactiva: si modo_audio es None (llamadas heredadas con un solo
        argumento), se mantiene el comportamiento anterior ('test' si modo_camara=='test',
        en caso contrario 'mic').
        """
        if modo_camara not in ("test", "usb", "ip"):
            raise ValueError(f"modo_camara inválido: '{modo_camara}'. Usa 'test', 'usb' o 'ip'.")

        if modo_audio is None:
            modo_audio = "test" if modo_camara == "test" else "mic"
        if modo_audio not in ("mic", "ip", "test"):
            raise ValueError(f"modo_audio inválido: '{modo_audio}'. Usa 'mic', 'ip' o 'test'.")

        self.modo_camara = modo_camara
        self.modo_audio = modo_audio
        self.nombre_modelo_whisper = modelo_whisper
        self.ip_base_camara: Optional[str] = None
        self.url_ip: Optional[str] = None
        self.url_audio_ip: Optional[str] = None
        self.modelo_voz = None

        print(
            f"Iniciando Módulo 1 (Captura Multimodal Local) "
            f"[Cámara: {self.modo_camara} | Audio: {self.modo_audio}]..."
        )

        # --- Configuración de Cámara IP ---
        if self.modo_camara == "ip":
            if url_camara_ip:
                self.url_ip = self._normalizar_url(url_camara_ip, sufijo_default="/video")
            else:
                print("\n--- Configuración de Cámara IP ---")
                ip_input = input("Ingresa la IP y puerto (ejemplo: 192.168.1.15:8080): ").strip()
                self.ip_base_camara = self._extraer_base_http(ip_input)
                self.url_ip = self._normalizar_url(ip_input, sufijo_default="/video")
            print(f"✅ Cámara IP configurada en: {self.url_ip}")

        # --- Configuración de Micrófono IP ---
        if self.modo_audio == "ip":
            if url_audio_ip:
                self.url_audio_ip = self._normalizar_url(url_audio_ip, sufijo_default="/audio.wav")
            else:
                print("\n--- Configuración de Micrófono IP ---")
                reusar = ""
                if self.ip_base_camara:
                    reusar = input(
                        f"¿Usar el micrófono integrado de la misma cámara ({self.ip_base_camara}/audio.wav)? [S/n]: "
                    ).strip().lower()

                if self.ip_base_camara and reusar in ("", "s", "si", "sí", "y", "yes"):
                    self.url_audio_ip = f"{self.ip_base_camara}/audio.wav"
                else:
                    audio_input = input(
                        "Ingresa la IP:puerto o URL completa del micrófono "
                        "(ej: 192.168.1.15:8080 o rtsp://...): "
                    ).strip()
                    self.url_audio_ip = self._normalizar_url(audio_input, sufijo_default="/audio.wav")
            print(f"✅ Micrófono IP configurado en: {self.url_audio_ip}\n")

        if cargar_whisper:
            self.cargar_modelo_voz(self.nombre_modelo_whisper)

    @staticmethod
    def _extraer_base_http(entrada: str) -> str:
        """Devuelve 'http://ip:puerto' limpio a partir de una entrada del usuario."""
        url = entrada.strip().rstrip("/")
        if not url.startswith(("http://", "https://", "rtsp://")):
            url = f"http://{url}"
        partes = url.split("/")
        return "/".join(partes[:3]) if len(partes) >= 3 else url

    @staticmethod
    def _normalizar_url(entrada: str, sufijo_default: str) -> str:
        """
        Si el usuario ingresa solo 'ip:puerto', agrega http:// y el sufijo por defecto.
        Si ya ingresa una ruta completa (ej: http://.../audio.aac o rtsp://...), la respeta.
        """
        url = entrada.strip()
        if not url.startswith(("http://", "https://", "rtsp://")):
            url = f"http://{url}"
        # Verifica si ya tiene una ruta después de protocolo://host:puerto
        sin_protocolo = url.split("://", 1)[1]
        if "/" not in sin_protocolo:
            url = f"{url}{sufijo_default}"
        return url

    def cargar_modelo_voz(self, modelo_whisper: Optional[str] = None) -> None:
        """Carga (o recarga) la variante solicitada de Faster-Whisper en CPU (INT8)."""
        if modelo_whisper:
            self.nombre_modelo_whisper = modelo_whisper
        print(f"Cargando modelo Whisper ({self.nombre_modelo_whisper}) para reconocimiento de voz...")
        self.modelo_voz = WhisperModel(self.nombre_modelo_whisper, device="cpu", compute_type="int8")

    def capturar_foto(self, nombre_archivo: str = "escena.jpg") -> Optional[str]:
        """Adquiere el fotograma RGB según self.modo_camara (independiente de self.modo_audio)."""
        if self.modo_camara == "test":
            print(f"Modo Test (Cámara): Usando imagen estática '{RUTA_TEST_IMAGEN}' en su resolución original.")
            return RUTA_TEST_IMAGEN

        print(f"Activando cámara (Modo: {self.modo_camara})...")
        fuente = 0 if self.modo_camara == "usb" else self.url_ip

        cap = cv2.VideoCapture(fuente)
        if not cap.isOpened():
            print("❌ Error: No se pudo acceder a la cámara.")
            return None

        for _ in range(10):
            cap.read()

        ret, frame = cap.read()
        cap.release()

        if ret:
            carpeta = os.path.dirname(os.path.abspath(nombre_archivo))
            if carpeta:
                os.makedirs(carpeta, exist_ok=True)
            cv2.imwrite(nombre_archivo, frame)
            alto, ancho = frame.shape[:2]
            print(f"✅ Foto guardada como '{nombre_archivo}' (Resolución nativa: {ancho}x{alto} px)")
            return nombre_archivo

        print("❌ Error al capturar el fotograma.")
        return None

    def grabar_audio(
        self,
        duracion: int = 10,
        fs: int = 44100,
        nombre_archivo: str = "orden.wav",
    ) -> str:
        """Graba desde micrófono local, stream IP o devuelve el .wav estático según self.modo_audio."""
        if self.modo_audio == "test":
            print(f"Modo Test (Audio): Usando audio estático '{RUTA_TEST_AUDIO}'")
            return RUTA_TEST_AUDIO

        carpeta = os.path.dirname(os.path.abspath(nombre_archivo))
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)

        if self.modo_audio == "ip":
            return self._grabar_audio_ip(duracion=duracion, fs=fs, nombre_archivo=nombre_archivo)

        print(f"\n🎤 Habla ahora... (Grabando {duracion} segundos a {fs} Hz - Micrófono local)")
        grabacion = sd.rec(int(duracion * fs), samplerate=fs, channels=1)
        sd.wait()
        write(nombre_archivo, fs, grabacion)
        print(f"✅ Grabación finalizada: '{nombre_archivo}'")
        return nombre_archivo

    def _grabar_audio_ip(self, duracion: int, fs: int, nombre_archivo: str) -> str:
        """Captura audio desde un stream de red (HTTP/RTSP) usando ffmpeg."""
        if not self.url_audio_ip:
            raise RuntimeError("No hay una URL configurada para el micrófono IP.")
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "No se encontró 'ffmpeg' en el sistema. Instálalo con: sudo apt install ffmpeg"
            )

        print(f"\n📡 Habla ahora... (Grabando {duracion}s desde {self.url_audio_ip})")
        comando = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-i", self.url_audio_ip,
            "-t", str(duracion),
            "-vn",              # Ignora pista de video si el stream es RTSP combinado
            "-ac", "1",         # Mono
            "-ar", str(fs),     # Frecuencia de muestreo
            "-acodec", "pcm_s16le",
            nombre_archivo,
        ]

        try:
            subprocess.run(comando, check=True, timeout=duracion + 10)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Tiempo de espera agotado al conectar con el micrófono IP ({self.url_audio_ip})."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Error al capturar audio desde {self.url_audio_ip}. "
                "Verifica que el servidor de audio esté activo en la red."
            ) from exc

        print(f"✅ Grabación IP finalizada: '{nombre_archivo}'")
        return nombre_archivo

    def transcribir_voz(self, archivo_audio: str) -> str:
        """Transcribe un archivo .wav en español usando la instancia local de Faster-Whisper."""
        if self.modelo_voz is None:
            self.cargar_modelo_voz(self.nombre_modelo_whisper)
        if not archivo_audio or not os.path.isfile(archivo_audio):
            raise FileNotFoundError(f"No se encontró el archivo de audio: '{archivo_audio}'")

        print("Transcribiendo orden...")
        segmentos, _ = self.modelo_voz.transcribe(archivo_audio, beam_size=5, language="es")
        return "".join(segmento.text + " " for segmento in segmentos).strip()

    def preparar_orden_manual(self, texto_orden: str) -> str:
        """Valida y normaliza una orden ingresada manualmente por texto (omite micrófono y Whisper)."""
        instruccion = (texto_orden or "").strip()
        if not instruccion:
            raise ValueError("La orden manual está vacía. Ingresa una instrucción válida.")
        print(f"⌨️ Orden ingresada manualmente: '{instruccion}'")
        return instruccion


if __name__ == "__main__":
    # Ejemplo Escenario 1 (cámara + micro integrados en IP Webcam):
    # mod1 = CapturaMultimodal(modo_camara="ip", modo_audio="ip", modelo_whisper=Modelo_Whisper)

    # Ejemplo Escenario 2 (cámara USB fija + micro IP independiente):
    # mod1 = CapturaMultimodal(modo_camara="usb", modo_audio="ip", modelo_whisper=Modelo_Whisper)

    mod1 = CapturaMultimodal(modo_camara="test", modo_audio="mic", modelo_whisper=Modelo_Whisper)
    while True:
        cmd = input("\nENTER para grabar y transcribir (o 'q' para salir): ").strip().lower()
        if cmd == "q":
            break
        wav = mod1.grabar_audio(duracion=10, nombre_archivo="prueba_m1.wav")
        t0 = time.perf_counter()
        texto = mod1.transcribir_voz(wav)
        dt = time.perf_counter() - t0
        print(f"📝 Transcripción ({mod1.nombre_modelo_whisper}): '{texto}' | Latencia: {dt:.4f} s")