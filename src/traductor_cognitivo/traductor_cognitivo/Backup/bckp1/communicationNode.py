import os
import sys
import time
import uuid
import json
import mimetypes
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
import cv2
import requests

# Importación de los módulos locales en la PC (Ubuntu)
from modulo1_captura import CapturaMultimodal, MODO_CAMARA
import modulo3
from modulo4_control import ModuloControlRobot


# =====================================================================
# 1. PROTOCOLO INTERNO DE IDENTIFICACIÓN Y PREVENCIÓN DE CRUCE DE DATOS
# =====================================================================
MODULO_1 = "MODULO_1_CAPTURA"
MODULO_2 = "MODULO_2_VLM_COLAB"
MODULO_3 = "MODULO_3_HOMOGRAFIA"
MODULO_4 = "MODULO_4_CONTROL_ROBOT"

TIPO_MULTIMODAL = "CAPTURA_AUDIO_IMAGEN"
TIPO_PLAN_UV    = "PLAN_PIXELES_UV"
TIPO_PLAN_MM    = "PLAN_METRICO_MM"

# Tabla estricta de rutas válidas: (Origen, Destino) -> Tipo de Carga exigido
RUTAS_PERMITIDAS = {
    (MODULO_1, MODULO_2): TIPO_MULTIMODAL,
    (MODULO_2, MODULO_3): TIPO_PLAN_UV,
    (MODULO_3, MODULO_4): TIPO_PLAN_MM,
}


@dataclass
class SobreComunicacion:
    """Encapsula cada transferencia garantizando trazabilidad de origen y destino."""
    id_transaccion: str
    timestamp: float
    origen: str
    destino: str
    tipo_carga: str
    payload: Dict[str, Any]


class CommunicationNode:
    """
    Nodo único encargado de gestionar las comunicaciones y transferencias de datos:
    Módulo 1 (Local) -> Módulo 2 (Colab) -> Módulo 3 (Local) -> Módulo 4 (Local).
    """
    def __init__(
        self,
        url_colab: Optional[str] = None,
        modo_camara: str = MODO_CAMARA,
        modo_simulacion: bool = False, #True,
        tipo_robot: str = "Niryo",
        ip_robot: str = "192.168.0.107" #"192.168.0.100"
    ):
        self.url_colab = (url_colab or os.environ.get("COLAB_URL", "http://100.95.182.123:8000")).rstrip("/")
        self.timeout_conexion = 10
        self.timeout_inferencia = 120

        print("=" * 65)
        print(" 🌐 INICIANDO COMMUNICATION NODE (ORQUESTADOR CENTRAL) ")
        print("=" * 65)

        # Instanciamos los módulos locales (1 y 4); el Módulo 3 es funcional
        self.mod1 = CapturaMultimodal(modo_camara=modo_camara)
        self.mod4 = ModuloControlRobot(
            modo_simulacion=modo_simulacion,
            tipo_robot=tipo_robot,
            ip_robot=ip_robot
        )

    # -----------------------------------------------------------------
    # VALIDADOR DE ENRUTAMIENTO Y ESTRUCTURA (ANTI-CRUCE DE DATOS)
    # -----------------------------------------------------------------
    def _crear_sobre(self, id_tx: str, origen: str, destino: str, tipo_carga: str, payload: Dict[str, Any]) -> SobreComunicacion:
        sobre = SobreComunicacion(
            id_transaccion=id_tx,
            timestamp=time.time(),
            origen=origen,
            destino=destino,
            tipo_carga=tipo_carga,
            payload=payload
        )
        self._validar_sobre(sobre)
        return sobre

    def _validar_sobre(self, sobre: SobreComunicacion) -> None:
        par = (sobre.origen, sobre.destino)
        if par not in RUTAS_PERMITIDAS:
            raise PermissionError(
                f"[BLOQUEO DE SEGURIDAD] Ruta no autorizada: {sobre.origen} -> {sobre.destino}"
            )
        tipo_esperado = RUTAS_PERMITIDAS[par]
        if sobre.tipo_carga != tipo_esperado:
            raise ValueError(
                f"[CRUCE DE DATOS DETECTADO] La ruta {par} exige '{tipo_esperado}', "
                f"pero recibió '{sobre.tipo_carga}'."
            )

        # Validaciones específicas de integridad de contenido según etapa
        datos = sobre.payload
        if sobre.tipo_carga == TIPO_MULTIMODAL:
            if not datos.get("instruccion") or not datos.get("ruta_imagen"):
                raise ValueError("[M1->M2] Faltan 'instruccion' o 'ruta_imagen' en el paquete.")
            if not os.path.isfile(datos["ruta_imagen"]):
                raise FileNotFoundError(f"[M1->M2] No existe la imagen: {datos['ruta_imagen']}")

        elif sobre.tipo_carga == TIPO_PLAN_UV:
            subtareas = datos.get("plan_subtareas")
            if not isinstance(subtareas, list) or len(subtareas) == 0:
                raise ValueError("[M2->M3] El JSON del VLM no contiene una lista 'plan_subtareas' válida.")
            for st in subtareas:
                if "origen_uv" not in st or "destino_uv" not in st:
                    raise ValueError(f"[M2->M3] Subtarea incompleta (faltan coordenadas UV): {st}")

        elif sobre.tipo_carga == TIPO_PLAN_MM:
            subtareas = datos.get("plan_subtareas", [])
            for st in subtareas:
                if "origen_robot_mm" not in st or "destino_robot_mm" not in st:
                    raise ValueError(
                        f"[M3->M4] Intento de enviar subtarea sin conversión métrica (mm) al robot: {st}"
                    )

        print(f"🔒 [ENRUTADOR OK] TX:{sobre.id_transaccion[:8]} | {sobre.origen} ➔ {sobre.destino} ({sobre.tipo_carga})")

    # -----------------------------------------------------------------
    # ETAPA 1: ADQUISICIÓN EN MÓDULO 1 (LOCAL)
    # -----------------------------------------------------------------
    def recolectar_desde_modulo1(self, id_tx: str, duracion_audio: int = 10) -> SobreComunicacion:
        archivo_wav = self.mod1.grabar_audio(duracion=duracion_audio)
        archivo_img = self.mod1.capturar_foto()

        if not archivo_img or not archivo_wav:
            raise RuntimeError("El Módulo 1 falló al capturar el audio o la imagen.")

        img_cv = cv2.imread(archivo_img)
        if img_cv is None:
            raise RuntimeError(f"No se pudo leer la imagen capturada en '{archivo_img}'.")
        alto_nativo, ancho_nativo = img_cv.shape[:2]

        t0 = time.perf_counter()
        instruccion = self.mod1.transcribir_voz(archivo_wav)
        latencia_whisper = time.perf_counter() - t0

        payload_m1 = {
            "instruccion": instruccion,
            "ruta_imagen": archivo_img,
            "resolucion_nativa": [ancho_nativo, alto_nativo],
            "latencia_whisper_s": round(latencia_whisper, 4)
        }
        return self._crear_sobre(id_tx, MODULO_1, MODULO_2, TIPO_MULTIMODAL, payload_m1)

    # -----------------------------------------------------------------
    # ETAPA 2: COMUNICACIÓN MÓDULO 1 -> MÓDULO 2 (COLAB VÍA TAILSCALE)
    # -----------------------------------------------------------------
    def verificar_estado_modulo2(self) -> bool:
        try:
            r = requests.get(f"{self.url_colab}/health", timeout=self.timeout_conexion)
            r.raise_for_status()
            print(f"✅ Módulo 2 (Colab) en línea: {self.url_colab} -> {r.json()}")
            return True
        except requests.RequestException as e:
            print(f"⚠️ Módulo 2 inalcanzable en {self.url_colab}: {e}")
            return False

    def transmitir_m1_a_m2(self, sobre_m1_m2: SobreComunicacion) -> SobreComunicacion:
        self._validar_sobre(sobre_m1_m2)
        datos = sobre_m1_m2.payload
        ruta_img = datos["ruta_imagen"]
        instruccion = datos["instruccion"]
        mime = mimetypes.guess_type(ruta_img)[0] or "image/jpeg"

        url_endpoint = f"{self.url_colab}/inferir"
        print(f"🚀 [RED TAILSCALE] Enviando paquete TX:{sobre_m1_m2.id_transaccion[:8]} a {url_endpoint}...")

        with open(ruta_img, "rb") as img_file:
            archivos = {"imagen": (os.path.basename(ruta_img), img_file, mime)}
            form_data = {"instruccion": instruccion}
            t0 = time.perf_counter()
            respuesta = requests.post(
                url_endpoint,
                files=archivos,
                data=form_data,
                timeout=(self.timeout_conexion, self.timeout_inferencia)
            )
            round_trip = time.perf_counter() - t0

        if respuesta.status_code != 200:
            raise RuntimeError(f"Error HTTP {respuesta.status_code} desde Módulo 2: {respuesta.text}")

        cuerpo = respuesta.json()
        t_inf = cuerpo.get("t_inferencia_s", 0.0)
        print(f"⏱️ [MÉTRICAS M2] Round-Trip: {round_trip:.2f}s | Inferencia VLM: {t_inf:.2f}s | Red: {round_trip - t_inf:.2f}s")

        if cuerpo.get("status") != "success" or not cuerpo.get("json_robot"):
            raise ValueError(f"Módulo 2 devolvió un JSON inválido. Raw: {cuerpo.get('raw')}")

        plan_uv = cuerpo["json_robot"]
        # Adjuntamos la resolución nativa verificada para que el Módulo 3 la audite
        if "resolucion_nativa" not in plan_uv:
            plan_uv["resolucion_nativa"] = datos["resolucion_nativa"]

        return self._crear_sobre(sobre_m1_m2.id_transaccion, MODULO_2, MODULO_3, TIPO_PLAN_UV, plan_uv)

    # -----------------------------------------------------------------
    # ETAPA 3: COMUNICACIÓN MÓDULO 2 -> MÓDULO 3 (HOMOGRAFÍA LOCAL)
    # -----------------------------------------------------------------
    def transmitir_m2_a_m3(self, sobre_m2_m3: SobreComunicacion) -> SobreComunicacion:
        self._validar_sobre(sobre_m2_m3)
        plan_uv = sobre_m2_m3.payload

        # Transformación geométrica [u, v] -> [X, Y] en milímetros
        plan_mm = modulo3.convertir_plan(plan_uv)

        return self._crear_sobre(sobre_m2_m3.id_transaccion, MODULO_3, MODULO_4, TIPO_PLAN_MM, plan_mm)

    # -----------------------------------------------------------------
    # ETAPA 4: COMUNICACIÓN MÓDULO 3 -> MÓDULO 4 ( EJECUCIÓN ROBÓTICA)
    # -----------------------------------------------------------------
    def transmitir_m3_a_m4(self, sobre_m3_m4: SobreComunicacion) -> bool:
        self._validar_sobre(sobre_m3_m4)
        plan_mm = sobre_m3_m4.payload
        subtareas = plan_mm.get("plan_subtareas", [])

        print(f"\n🤖 [MÓDULO 4] Ejecutando plan con {len(subtareas)} subtarea(s)...")
        for st in subtareas:
            paso = st.get("paso", 1)
            accion = st.get("accion", "pick_and_place")
            objeto = st.get("objeto", "objeto")
            orig_x, orig_y = st["origen_robot_mm"]
            dest_x, dest_y = st["destino_robot_mm"]
            yaw = float(st.get("angulo_yaw_grados", 0.0))

            print(f"\n➡️ Paso {paso} ({accion}) sobre '{objeto}':")
            print(f"   Origen  (mm): X={orig_x}, Y={orig_y} | Píxel original: {st.get('origen_uv')}")
            print(f"   Destino (mm): X={dest_x}, Y={dest_y} | Píxel original: {st.get('destino_uv')}")

            exito_pick = self.mod4.agarrar(orig_x, orig_y, yaw_grados=yaw)
            if not exito_pick:
                print(f"❌ Abortando secuencia en Paso {paso}: Coordenada de origen inalcanzable.")
                return False

            exito_place = self.mod4.soltar(dest_x, dest_y, yaw_grados=yaw)
            if not exito_place:
                print(f"❌ Abortando secuencia en Paso {paso}: Coordenada de destino inalcanzable.")
                return False

        print("\n✅ [CICLO COMPLETO] Todas las subtareas finalizaron exitosamente.")
        return True

    # -----------------------------------------------------------------
    # CICLO MAESTRO DE EXTREMO A EXTREMO
    # -----------------------------------------------------------------
    def ejecutar_ciclo_completo(self) -> bool:
        id_tx = str(uuid.uuid4())
        print(f"\n--- INICIANDO TRANSACCIÓN {id_tx} ---")
        try:
            # 1. Módulo 1 -> Nodo (Empaqueta hacia Módulo 2)
            sobre_1_2 = self.recolectar_desde_modulo1(id_tx)
            print(f"📝 Orden transcrita: '{sobre_1_2.payload['instruccion']}' "
                  f"(Resolución nativa: {sobre_1_2.payload['resolucion_nativa'][0]}x{sobre_1_2.payload['resolucion_nativa'][1]})")

            # 2. Módulo 1 -> Módulo 2 -> Nodo (Empaqueta hacia Módulo 3)
            sobre_2_3 = self.transmitir_m1_a_m2(sobre_1_2)

            # 3. Módulo 2 -> Módulo 3 -> Nodo (Empaqueta hacia Módulo 4)
            sobre_3_4 = self.transmitir_m2_a_m3(sobre_2_3)
            print("\n📐 Plan enriquecido por Módulo 3 (mm):")
            print(json.dumps(sobre_3_4.payload, indent=2, ensure_ascii=False))

            # 4. Módulo 3 -> Módulo 4 (Ejecución en RoboDK / Robot físico)
            return self.transmitir_m3_a_m4(sobre_3_4)

        except Exception as e:
            print(f"\n❌ [ERROR EN TRANSACCIÓN {id_tx[:8]}]: {e}")
            return False


if __name__ == "__main__":
    nodo = CommunicationNode(
        modo_camara=MODO_CAMARA,
        modo_simulacion=True,
        tipo_robot="Niryo"
    )
    nodo.verificar_estado_modulo2()

    while True:
        opcion = input("\nPresiona ENTER para iniciar un ciclo completo M1->M2->M3->M4 (o 'q' para salir): ")
        if opcion.strip().lower() == "q":
            break
        nodo.ejecutar_ciclo_completo()