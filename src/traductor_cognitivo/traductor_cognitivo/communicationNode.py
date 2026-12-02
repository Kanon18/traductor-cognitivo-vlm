import os
import sys
import gc
import time
import uuid
import json
import argparse
import mimetypes
import threading
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import cv2
import requests

# Importación de los módulos locales en la PC (Ubuntu)
from modulo1_captura import CapturaMultimodal, MODO_CAMARA
import modulo3
from modulo4_control import (
    ModuloControlRobot,
    IP_ROBOT_DEFECTO,
    VELOCIDAD_PCT_DEFECTO,
    NOMBRES_ROBOT_ROBODK,
)


# =====================================================================
# 0. CONFIGURACIÓN POR DEFECTO (fuente única: el HMI importa estos valores de aquí)
# =====================================================================
# La IP de Tailscale del Colab cambia en cada sesión: se puede fijar con la variable de entorno COLAB_URL.
URL_COLAB_DEFECTO = os.environ.get("COLAB_URL", "http://100.113.175.109:8000")
MODO_SIMULACION_DEFECTO = False   # False = robot físico | True = RoboDK en simulación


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
        modo_simulacion: bool = MODO_SIMULACION_DEFECTO,
        tipo_robot: str = "Niryo",
        ip_robot: str = IP_ROBOT_DEFECTO,
        velocidad_pct: int = VELOCIDAD_PCT_DEFECTO,
    ):
        self.url_colab = (url_colab or URL_COLAB_DEFECTO).rstrip("/")
        self.timeout_conexion = 10
        self.timeout_inferencia = 120

        # Estado de la última transacción (lo lee el HMI)
        self.metricas: Dict[str, float] = {}
        self.ultimo_error: str = ""

        self.mod1 = None
        self.mod4 = None

        print("=" * 65)
        print(" 🌐 INICIANDO COMMUNICATION NODE (ORQUESTADOR CENTRAL) ")
        print("=" * 65)

        try:
            # Instanciamos los módulos locales (1 y 4); el Módulo 3 es funcional
            self.mod1 = CapturaMultimodal(modo_camara=modo_camara)
            self.mod4 = ModuloControlRobot(
                modo_simulacion=modo_simulacion,
                tipo_robot=tipo_robot,
                ip_robot=ip_robot,
                velocidad_pct=velocidad_pct,
            )
        except Exception:
            self.cerrar()
            raise

    # -----------------------------------------------------------------
    # CIERRE ORDENADO DE RECURSOS (robot, RoboDK en segundo plano, modelo Whisper)
    # -----------------------------------------------------------------
    def cerrar(self) -> None:
        if self.mod4 is not None:
            try:
                self.mod4.cerrar()
            except Exception as e:
                print(f"⚠️ Error al cerrar el Módulo 4: {e}")
            self.mod4 = None
        if self.mod1 is not None:
            try:
                if hasattr(self.mod1, "modelo_voz"):
                    del self.mod1.modelo_voz
            except Exception as e:
                print(f"⚠️ Error al liberar el modelo Whisper: {e}")
            self.mod1 = None
        gc.collect()

    def reset_metricas(self) -> None:
        self.metricas = {}
        self.ultimo_error = ""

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
    def recolectar_desde_modulo1(
        self,
        id_tx: str,
        duracion_audio: int = 10,
        orden_manual: Optional[str] = None,
    ) -> SobreComunicacion:
        if orden_manual is not None:
            instruccion = self.mod1.preparar_orden_manual(orden_manual)
            archivo_img = self.mod1.capturar_foto()
            if not archivo_img:
                raise RuntimeError("El Módulo 1 falló al capturar la imagen.")
            latencia_whisper = 0.0
            origen_orden = "manual"
        else:
            archivo_wav = self.mod1.grabar_audio(duracion=duracion_audio)
            archivo_img = self.mod1.capturar_foto()
            if not archivo_img or not archivo_wav:
                raise RuntimeError("El Módulo 1 falló al capturar el audio o la imagen.")
            t0 = time.perf_counter()
            instruccion = self.mod1.transcribir_voz(archivo_wav)
            latencia_whisper = time.perf_counter() - t0
            self.metricas["latencia_whisper_s"] = round(latencia_whisper, 4)
            origen_orden = "voz"

        img_cv = cv2.imread(archivo_img)
        if img_cv is None:
            raise RuntimeError(f"No se pudo leer la imagen capturada en '{archivo_img}'.")
        alto_nativo, ancho_nativo = img_cv.shape[:2]

        payload_m1 = {
            "instruccion": instruccion,
            "origen_orden": origen_orden,
            "ruta_imagen": archivo_img,
            "resolucion_nativa": [ancho_nativo, alto_nativo],
            "latencia_whisper_s": round(latencia_whisper, 4),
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
        self.metricas["round_trip_s"] = round(round_trip, 3)
        self.metricas["inferencia_vlm_s"] = round(t_inf, 3)
        self.metricas["red_s"] = round(round_trip - t_inf, 3)

        status = cuerpo.get("status")
        if status == "orden_rechazada":
            plan_err = cuerpo.get("json_robot") or {}
            motivo = plan_err.get("motivo_error") or "El VLM rechazó la orden."
            raise ValueError(f"Orden rechazada por el Módulo 2: {motivo}")
        if status == "plan_invalido":
            errores = " | ".join(cuerpo.get("errores") or ["Error de validación desconocido"])
            raise ValueError(f"Plan rechazado por el planificador del Módulo 2: {errores}")
        if status != "success" or not cuerpo.get("json_robot"):
            detalle = " (salida truncada por límite de tokens)" if cuerpo.get("truncado") else ""
            raise ValueError(f"Módulo 2 devolvió un JSON inválido{detalle}. Raw: {cuerpo.get('raw')}")

        plan_uv = cuerpo["json_robot"]
        if "resolucion_nativa" not in plan_uv:
            plan_uv["resolucion_nativa"] = datos["resolucion_nativa"]

        return self._crear_sobre(sobre_m1_m2.id_transaccion, MODULO_2, MODULO_3, TIPO_PLAN_UV, plan_uv)

    # -----------------------------------------------------------------
    # ETAPA 3: COMUNICACIÓN MÓDULO 2 -> MÓDULO 3 (HOMOGRAFÍA LOCAL)
    # -----------------------------------------------------------------
    def transmitir_m2_a_m3(self, sobre_m2_m3: SobreComunicacion) -> SobreComunicacion:
        self._validar_sobre(sobre_m2_m3)
        plan_uv = sobre_m2_m3.payload

        # Transformación geométrica [u, v] -> [X, Y] en milímetros con el desfase del robot activo.
        # En modo físico la verificación de resolución es estricta (error en vez de aviso).
        t0 = time.perf_counter()
        plan_mm = modulo3.convertir_plan(
            plan_uv,
            estricto=not self.mod4.modo_simulacion,
            tipo_robot=self.mod4.tipo_robot,
        )
        self.metricas["modulo3_s"] = round(time.perf_counter() - t0, 4)

        return self._crear_sobre(sobre_m2_m3.id_transaccion, MODULO_3, MODULO_4, TIPO_PLAN_MM, plan_mm)

    # -----------------------------------------------------------------
    # VALIDACIÓN PREVIA DEL PLAN COMPLETO (sin mover el robot)
    # -----------------------------------------------------------------
    def validar_plan_completo(self, subtareas: List[Dict[str, Any]]) -> Tuple[bool, List[str], List[str]]:
        """
        Comprueba con la cinemática inversa que TODOS los puntos del plan (origen y destino de cada paso,
        tanto a z_seguro como a z_mesa) son alcanzables antes de ejecutar el primer movimiento.
        Devuelve (ok, errores, lineas_de_detalle).
        """
        errores: List[str] = []
        detalle: List[str] = []
        for st in subtareas:
            paso = st.get("paso", "?")
            yaw = float(st.get("angulo_yaw_grados", 0.0))
            for etiqueta, clave in (("origen", "origen_robot_mm"), ("destino", "destino_robot_mm")):
                x, y = st[clave]
                res = self.mod4.validar_punto(x, y, yaw)
                if res["ok"]:
                    detalle.append(
                        f"Paso {paso} {etiqueta} (X={x}, Y={y}, yaw={yaw}): OK | "
                        f"joints z_seguro (rad) = {res['joints_seguro_rad']}"
                    )
                else:
                    errores.append(
                        f"Paso {paso}: {etiqueta} (X={x}, Y={y}) inalcanzable a {res['fallo_en']}."
                    )
        return len(errores) == 0, errores, detalle

    # -----------------------------------------------------------------
    # ETAPA 4: COMUNICACIÓN MÓDULO 3 -> MÓDULO 4 (EJECUCIÓN ROBÓTICA)
    # -----------------------------------------------------------------
    def transmitir_m3_a_m4(self, sobre_m3_m4: SobreComunicacion, ensayo: bool = False,
                           detener: Optional[threading.Event] = None) -> bool:
        """
        ensayo=True  : valida el plan completo e imprime los ángulos, SIN mover el robot.
        detener      : threading.Event; si se activa, la secuencia se detiene antes del siguiente movimiento.
        Ante un fallo deja el motivo en self.ultimo_error (lo muestra el HMI).
        """
        self._validar_sobre(sobre_m3_m4)
        plan_mm = sobre_m3_m4.payload
        subtareas = plan_mm.get("plan_subtareas", [])
        self.ultimo_error = ""

        # --- FASE 1: validar TODO el plan antes de mover nada ---
        print(f"\n🔎 [MÓDULO 4] Validando alcance del plan completo ({len(subtareas)} subtarea(s))...")
        t0 = time.perf_counter()
        ok, errores, detalle = self.validar_plan_completo(subtareas)
        self.metricas["validacion_plan_s"] = round(time.perf_counter() - t0, 3)
        for linea in detalle:
            print(f"   {linea}")
        if not ok:
            for e in errores:
                print(f"❌ {e}")
            self.ultimo_error = "Plan rechazado ANTES de mover el robot: " + " | ".join(errores)
            return False

        if ensayo:
            print("\n🧪 [ENSAYO] El plan es alcanzable en todos sus puntos. No se movió el robot.")
            return True

        # --- FASE 2: ejecución ---
        print(f"\n🤖 [MÓDULO 4] Ejecutando plan con {len(subtareas)} subtarea(s)...")
        t0 = time.perf_counter()
        try:
            for st in subtareas:
                paso = st.get("paso", 1)
                accion = st.get("accion", "pick_and_place")
                objeto = st.get("etiqueta") or st.get("objeto", "objeto")
                orig_x, orig_y = st["origen_robot_mm"]
                dest_x, dest_y = st["destino_robot_mm"]
                yaw = float(st.get("angulo_yaw_grados", 0.0))

                if detener is not None and detener.is_set():
                    self.ultimo_error = f"Detenido por el operador antes del paso {paso}."
                    print(f"⛔ {self.ultimo_error}")
                    return False

                print(f"\n➡️ Paso {paso} ({accion}) sobre '{objeto}':")
                print(f"   Origen  (mm): X={orig_x}, Y={orig_y} | Píxel original: {st.get('origen_uv')}")
                print(f"   Destino (mm): X={dest_x}, Y={dest_y} | Píxel original: {st.get('destino_uv')}")

                if not self.mod4.agarrar(orig_x, orig_y, yaw_grados=yaw, detener=detener):
                    return self._abortar_paso(paso, "origen", self.mod4.motivo_aborto)

                if not self.mod4.soltar(dest_x, dest_y, yaw_grados=yaw, detener=detener):
                    motivo = self.mod4.motivo_aborto
                    # Recuperación: si la pieza sigue en la pinza por un fallo de ALCANCE, se devuelve a su origen
                    if motivo == "alcance" and self.mod4.pieza_en_pinza:
                        print("↩️ Recuperación: intentando devolver la pieza a su posición de origen...")
                        if self.mod4.soltar(orig_x, orig_y, yaw_grados=yaw):
                            print("   Pieza devuelta al origen.")
                        else:
                            print("   ⚠️ No se pudo devolver la pieza: queda sujeta en la pinza. Revisa el robot.")
                    elif self.mod4.pieza_en_pinza:
                        print("   ⚠️ La pieza queda sujeta en la pinza. Revisa el robot manualmente.")
                    return self._abortar_paso(paso, "destino", motivo)

                if not self.mod4.ir_a_home(detener=detener):
                    return self._abortar_paso("Home", "retorno a Home", self.mod4.motivo_aborto)
        finally:
            self.metricas["robot_s"] = round(time.perf_counter() - t0, 3)

        print("\n✅ [CICLO COMPLETO] Todas las subtareas finalizaron exitosamente.")
        return True

    def _abortar_paso(self, paso, tramo: str, motivo: str) -> bool:
        descripciones = {
            "alcance": f"coordenada de {tramo} inalcanzable",
            "movimiento": f"el robot rechazó o falló el movimiento hacia el {tramo}",
            "parada": "detenido por el operador",
        }
        detalle = descripciones.get(motivo, f"fallo en el {tramo}")
        suffix = " (la pieza sigue en la pinza)" if self.mod4.pieza_en_pinza else ""
        self.ultimo_error = f"Secuencia abortada en el paso {paso}: {detalle}{suffix}."
        print(f"❌ {self.ultimo_error}")
        return False

    # -----------------------------------------------------------------
    # CICLO MAESTRO DE EXTREMO A EXTREMO (uso por consola)
    # -----------------------------------------------------------------
    def ejecutar_ciclo_completo(
        self,
        ensayo: bool = False,
        detener: Optional[threading.Event] = None,
        duracion_audio: int = 10,
        orden_manual: Optional[str] = None,
    ) -> bool:
        id_tx = str(uuid.uuid4())
        self.reset_metricas()
        t_total = time.perf_counter()
        print(f"\n--- INICIANDO TRANSACCIÓN {id_tx} {'(ENSAYO)' if ensayo else ''} ---")
        try:
            # 1. Módulo 1 -> Nodo (Empaqueta hacia Módulo 2)
            sobre_1_2 = self.recolectar_desde_modulo1(
                id_tx, duracion_audio=duracion_audio, orden_manual=orden_manual
            )
            etq_orden = "Orden manual" if sobre_1_2.payload.get("origen_orden") == "manual" else "Orden transcrita"
            print(f"📝 {etq_orden}: '{sobre_1_2.payload['instruccion']}' "
                  f"(Resolución nativa: {sobre_1_2.payload['resolucion_nativa'][0]}x{sobre_1_2.payload['resolucion_nativa'][1]})")

            # 2. Módulo 1 -> Módulo 2 -> Nodo (Empaqueta hacia Módulo 3)
            sobre_2_3 = self.transmitir_m1_a_m2(sobre_1_2)

            # 3. Módulo 2 -> Módulo 3 -> Nodo (Empaqueta hacia Módulo 4)
            sobre_3_4 = self.transmitir_m2_a_m3(sobre_2_3)
            print("\n📐 Plan enriquecido por Módulo 3 (mm):")
            print(json.dumps(sobre_3_4.payload, indent=2, ensure_ascii=False))

            # 4. Módulo 3 -> Módulo 4 (Ejecución en RoboDK / Robot físico)
            return self.transmitir_m3_a_m4(sobre_3_4, ensayo=ensayo, detener=detener)

        except Exception as e:
            self.ultimo_error = str(e)
            print(f"\n❌ [ERROR EN TRANSACCIÓN {id_tx[:8]}]: {e}")
            return False
        finally:
            self.metricas["total_s"] = round(time.perf_counter() - t_total, 3)
            print(f"⏱️ [MÉTRICAS] {self.metricas}")


def _parsear_argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Orquestador M1->M2->M3->M4 (modo consola)")
    grupo = p.add_mutually_exclusive_group()
    grupo.add_argument("--sim", action="store_true", help="RoboDK en simulación")
    grupo.add_argument("--fisico", action="store_true", help="Robot físico (solo Niryo ONE por el momento)")
    p.add_argument("--robot", default="Niryo", choices=["Niryo", "Dobot"], help="Tipo de robot (defecto Niryo)")
    p.add_argument("--ensayo", action="store_true", help="Valida el plan e imprime ángulos, sin mover el robot")
    p.add_argument("--ip", default=IP_ROBOT_DEFECTO, help=f"IP del robot (defecto {IP_ROBOT_DEFECTO})")
    p.add_argument("--camara", default=MODO_CAMARA, choices=["test", "usb", "ip"])
    p.add_argument("--velocidad", type=int, default=VELOCIDAD_PCT_DEFECTO, help="Velocidad del brazo (%%)")
    p.add_argument("--orden", default=None, help="Orden manual por texto (omite micrófono y Whisper)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parsear_argumentos()
    if args.sim:
        modo_sim = True
    elif args.fisico:
        modo_sim = False
    else:
        modo_sim = MODO_SIMULACION_DEFECTO

    nombre_robot = NOMBRES_ROBOT_ROBODK.get(args.robot, args.robot)
    print(f"Modo de robot: {'SIMULACIÓN (RoboDK - ' + nombre_robot + ')' if modo_sim else 'FÍSICO (' + nombre_robot + ' ' + args.ip + ')'}"
          f"{' | ENSAYO (sin mover)' if args.ensayo else ''}")

    nodo = CommunicationNode(
        modo_camara=args.camara,
        modo_simulacion=modo_sim,
        tipo_robot=args.robot,
        ip_robot=args.ip,
        velocidad_pct=args.velocidad,
    )
    try:
        nodo.verificar_estado_modulo2()

        while True:
            opcion = input("\nPresiona ENTER para iniciar un ciclo completo M1->M2->M3->M4 (o 'q' para salir): ")
            if opcion.strip().lower() == "q":
                break
            if not modo_sim and not args.ensayo:
                confirmacion = input("⚠️ Robot físico: escribe EJECUTAR para confirmar que el área está despejada: ")
                if confirmacion.strip() != "EJECUTAR":
                    print("Ciclo cancelado (no se confirmó el área despejada).")
                    continue
            nodo.ejecutar_ciclo_completo(ensayo=args.ensayo, orden_manual=args.orden)
    finally:
        nodo.cerrar()
