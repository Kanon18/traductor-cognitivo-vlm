import io
import os
import time
import uuid
import html
import atexit
import threading
import contextlib
from datetime import datetime
from urllib.parse import urlparse

import cv2
import numpy as np
import streamlit as st

# Importación compatible con communicationNode.py o communicationNode_2.py.
# Solo se usa el respaldo si FALTA el módulo; un ImportError interno (p. ej. 'robodk' no instalado) se propaga.
try:
    from communicationNode import (
        CommunicationNode,
        URL_COLAB_DEFECTO,
        MODO_SIMULACION_DEFECTO,
        IP_ROBOT_DEFECTO,
    )
except ModuleNotFoundError as _e:
    if _e.name != "communicationNode":
        raise
    from communicationNode_2 import (  # type: ignore
        CommunicationNode,
        URL_COLAB_DEFECTO,
        MODO_SIMULACION_DEFECTO,
        IP_ROBOT_DEFECTO,
    )

from modulo4_control import (
    validar_ip,
    verificar_conexion_niryo,
    VELOCIDAD_PCT_DEFECTO,
    ESTACIONES_SIMULACION,
    NOMBRES_ROBOT_ROBODK,
)

URL_NOTEBOOK_COLAB = (
    "https://colab.research.google.com/drive/1EmyI1m1jy8m1q2ABoutde6Rkl_Xs1zkQ?usp=sharing"
)

# =====================================================================
# CONFIGURACIÓN DE PÁGINA Y DETECCIÓN DE TEMA (CLARO / OSCURO)
# =====================================================================
st.set_page_config(
    page_title="HMI - Traductor Cognitivo Multimodal",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def obtener_tema_actual() -> str:
    """Detecta el tema activo en Streamlit ('light' o 'dark')."""
    try:
        tema = getattr(st.context.theme, "type", None)
        if tema in ("light", "dark"):
            return tema
    except Exception:
        pass
    return "light"


def _ancho_completo(fn, *args, **kwargs):
    """Streamlit reciente usa width='stretch'; versiones anteriores, use_container_width=True."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


tema_actual = obtener_tema_actual()

# ---------------------------------------------------------------------
# PALETA (criterios aplicados)
#  - ISA-101: fondos neutros (grises); el color saturado se reserva para estados/acciones con significado.
#  - IEC 60073 / IEC 60204-1: VERDE = marcha/ejecutar, ROJO = paro/emergencia.
#  - WCAG 2.x: texto >= 4.5:1 y bordes/componentes >= 3:1.
# ---------------------------------------------------------------------
if tema_actual == "dark":
    SIDEBAR_BG = "#D1D5DB"      # texto #1F2937 -> 9.96:1
    SIDEBAR_BORDER = "#4B5563"  # 5.13:1 sobre el fondo del panel
else:
    SIDEBAR_BG = "#E5E7EB"      # texto #1F2937 -> 11.86:1
    SIDEBAR_BORDER = "#6B7280"  # 3.90:1 sobre el fondo del panel

COLAB_BG = "#F3F4F6"
COLAB_BORDER = "#374151"        # 9.37:1
COLAB_TEXT = "#111827"          # 16.1:1
COLAB_HOVER = "#D1D5DB"         # texto #111827 -> 12.0:1

BTN_EJECUTAR_BG = "#166534"     # blanco -> 7.13:1 (verde: marcha)
BTN_EJECUTAR_HOVER = "#14532D"  # 9.11:1
BTN_PARO_BG = "#B91C1C"         # blanco -> 6.47:1 (rojo: paro)
BTN_PARO_HOVER = "#991B1B"      # 8.31:1
BTN_DESHAB_BG = "#9CA3AF"       # texto #111827 -> 6.99:1
BTN_DESHAB_TXT = "#111827"

st.markdown(
    f"""
    <style>
    /* Panel izquierdo: gris neutro (ISA-101) en ambos temas */
    [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG};
        border-right: 2px solid {SIDEBAR_BORDER};
    }}

    /* Títulos, etiquetas y textos estáticos del sidebar siempre en tono oscuro legible */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] p,
    [data-testid="stSidebar"] [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stTickBarMax"] {{
        color: #1F2937 !important;
    }}

    /* Botones secundarios: respetar el color de fuente nativo del botón */
    [data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] p {{
        color: inherit !important;
    }}

    /* EJECUTAR = verde (IEC 60073 / IEC 60204-1: el rojo se reserva para paro y emergencia) */
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button {{
        background-color: {BTN_EJECUTAR_BG} !important;
        border: 2px solid {BTN_EJECUTAR_HOVER} !important;
    }}
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:hover:not(:disabled) {{
        background-color: {BTN_EJECUTAR_HOVER} !important;
    }}

    /* PARO = rojo */
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button {{
        background-color: {BTN_PARO_BG} !important;
        border: 2px solid {BTN_PARO_HOVER} !important;
    }}
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:hover:not(:disabled) {{
        background-color: {BTN_PARO_HOVER} !important;
    }}

    /* Texto blanco en ambos botones */
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button,
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button [data-testid="stMarkdownContainer"] p {{
        color: #FFFFFF !important;
        font-weight: 700;
    }}

    /* Estado deshabilitado: gris neutro con texto oscuro (legible) */
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:disabled,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:disabled {{
        background-color: {BTN_DESHAB_BG} !important;
        border: 2px solid #4B5563 !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:disabled,
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:disabled [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:disabled,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:disabled [data-testid="stMarkdownContainer"] p {{
        color: {BTN_DESHAB_TXT} !important;
    }}

    /* Icono de interrogación (?) de ayuda: sin relleno sólido, solo trazo oscuro nítido */
    [data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {{
        fill: none !important;
        stroke: #1F2937 !important;
        color: #1F2937 !important;
    }}

    /* Enlace al Notebook de Colab junto al título 1 */
    .titulo-colab-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin: 0.6rem 0 0.4rem 0;
    }}
    .titulo-colab-row span {{
        font-size: 1.15rem;
        font-weight: 700;
        color: #1F2937 !important;
    }}
    .colab-link-icon {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        text-decoration: none !important;
        background-color: {COLAB_BG};
        border: 1px solid {COLAB_BORDER};
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.95rem;
        color: {COLAB_TEXT} !important;
        transition: background-color 0.2s ease;
        white-space: nowrap;
    }}
    .colab-link-icon:hover {{
        background-color: {COLAB_HOVER};
    }}

    /* Orden transcrita / manual: panel neutro (el color se reserva para estados) */
    .bloque-orden {{
        background-color: #F3F4F6;
        border: 2px solid #4B5563;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        min-height: 95px;
    }}
    .bloque-orden h4 {{
        margin-top: 0;
        margin-bottom: 6px;
        color: #111827 !important;
    }}
    .texto-orden {{
        font-size: 1.15rem;
        font-weight: 500;
        color: #111827 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# ESTADO COMPARTIDO (sobrevive a recargas de página y a los reruns de Streamlit)
# =====================================================================
PRIORIDAD = {"error": "ALTA", "warning": "MEDIA", "success": "INFO", "info": "INFO"}
ICONOS = {"error": "⛔", "warning": "⚠️", "success": "✅", "info": "ℹ️"}


class EstadoHMI:
    """
    Contenedor único y compartido (st.cache_resource):
      - guarda el CommunicationNode, de modo que recargar la página NO deja procesos huérfanos;
      - lo comparte el hilo de ejecución con la interfaz (el hilo nunca llama a funciones st.*);
      - impide que dos pestañas manden órdenes al robot a la vez.
    """

    def __init__(self):
        self.lock = threading.RLock()
        self.nodo = None
        self.config_actual = None
        self.log_init = ""
        # Datos de visualización
        self.imagen = None
        self.caption = "Esperando captura de escena..."
        self.orden = "Sin orden capturada todavía."
        self.origen_orden = "voz"   # "voz" | "manual"
        self.plan_mm = None
        self.metricas = {}
        # Alertas (ISA-18.2: hora, prioridad y reconocimiento)
        self.alerta = {
            "tipo": "info",
            "mensaje": "Sistema listo. Configura los parámetros en el menú izquierdo e inicia el nodo.",
            "hora": datetime.now().strftime("%H:%M:%S"),
            "reconocida": True,
        }
        self.historial = []
        # Ejecución
        self.ejecutando = False
        self.etapa = ""
        self.detener = threading.Event()
        self.hilo = None
        self.desarmar_pendiente = False

    def registrar_alerta(self, tipo: str, mensaje: str):
        with self.lock:
            hora = datetime.now().strftime("%H:%M:%S")
            requiere_ack = tipo in ("error", "warning")
            self.alerta = {"tipo": tipo, "mensaje": mensaje, "hora": hora, "reconocida": not requiere_ack}
            self.historial.insert(0, f"[{hora}] [{PRIORIDAD[tipo]}] {mensaje}")
            self.historial = self.historial[:30]

    def reconocer_alerta(self):
        with self.lock:
            self.alerta["reconocida"] = True
            self.historial.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] [INFO] Alarma reconocida por el operador.")
            self.historial = self.historial[:30]

    def set_etapa(self, texto: str):
        with self.lock:
            self.etapa = texto

    def actualizar(self, **campos):
        with self.lock:
            for k, v in campos.items():
                setattr(self, k, v)

    def instantanea(self) -> dict:
        with self.lock:
            return {
                "imagen": self.imagen,
                "caption": self.caption,
                "orden": self.orden,
                "origen_orden": self.origen_orden,
                "plan_mm": self.plan_mm,
                "metricas": dict(self.metricas),
                "alerta": dict(self.alerta),
                "historial": list(self.historial),
                "ejecutando": self.ejecutando,
                "etapa": self.etapa,
            }

    def cerrar_nodo(self):
        with self.lock:
            nodo, self.nodo, self.config_actual = self.nodo, None, None
        if nodo is not None:
            try:
                nodo.cerrar()
            except Exception as e:
                print(f"⚠️ Error al cerrar el nodo: {e}")


@st.cache_resource
def obtener_estado() -> EstadoHMI:
    estado = EstadoHMI()
    atexit.register(estado.cerrar_nodo)  # cierra RoboDK y la conexión al robot al detener Streamlit
    return estado


est = obtener_estado()


# =====================================================================
# UTILIDADES: VALIDACIÓN Y DIBUJO
# =====================================================================
def validar_url_colab(url: str):
    try:
        p = urlparse(url.strip())
    except Exception:
        return False, "La URL del Colab no es válida."
    if p.scheme not in ("http", "https") or not p.hostname:
        return False, "La URL del Colab debe tener el formato http://IP:8000 (o https://...)."
    return True, ""


def validar_ip_camara(valor: str):
    texto = valor.strip()
    for prefijo in ("http://", "https://"):
        if texto.startswith(prefijo):
            texto = texto[len(prefijo):]
    host, _, puerto = texto.partition(":")
    ok, msg = validar_ip(host)
    if not ok:
        return False, f"IP Webcam: {msg}"
    if puerto and (not puerto.isdigit() or not (1 <= int(puerto) <= 65535)):
        return False, "IP Webcam: el puerto debe ser un número entre 1 y 65535."
    return True, ""


# Paleta Okabe-Ito (apta para daltonismo) + formas distintas además del color (WCAG 1.4.1)
COLOR_ORIGEN = (0, 114, 178)     # azul
COLOR_DESTINO = (230, 159, 0)    # naranja
COLOR_FLECHA = (204, 121, 167)   # púrpura rojizo


def _texto_con_contorno(img, texto, pos, color, escala, grosor):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def _punto(uv):
    if isinstance(uv, (list, tuple)) and len(uv) == 2:
        try:
            return int(uv[0]), int(uv[1])
        except (TypeError, ValueError):
            return None
    return None


def _acortar_segmento(p, q, d):
    """Recorta d píxeles en cada extremo para que la punta de la flecha no quede tapada por las marcas."""
    vx, vy = q[0] - p[0], q[1] - p[1]
    n = (vx * vx + vy * vy) ** 0.5
    if n <= 2 * d + 4:
        return p, q, n
    ux, uy = vx / n, vy / n
    return (int(p[0] + ux * d), int(p[1] + uy * d)), (int(q[0] - ux * d), int(q[1] - uy * d)), n - 2 * d


def dibujar_puntos_vlm(ruta_imagen: str, plan: dict):
    """
    Dibuja sobre la imagen original: origen = círculo azul, destino = cuadrado naranja,
    flecha púrpura. Se trabaja directamente en RGB (los colores se ven como están definidos).
    """
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        return None
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    alto, ancho = img.shape[:2]
    esc = max(max(ancho, alto) / 1280.0, 0.6)       # que rótulos y marcas escalen con la resolución
    radio = max(int(9 * esc), 5)
    grosor = max(int(2 * esc), 1)
    fuente = max(0.55 * esc, 0.5)

    for item in plan.get("plan_subtareas", []):
        paso = item.get("paso", "")
        pt_o = _punto(item.get("origen_uv"))
        pt_d = _punto(item.get("destino_uv"))

        if pt_o and pt_d:
            a, b, largo = _acortar_segmento(pt_o, pt_d, radio + 5)
            punta = max(0.08, min(0.45, 16 * esc / max(largo, 1.0)))
            cv2.arrowedLine(img, a, b, (255, 255, 255), grosor + 3, cv2.LINE_AA, tipLength=punta)
            cv2.arrowedLine(img, a, b, COLOR_FLECHA, grosor + 1, cv2.LINE_AA, tipLength=punta)

        if pt_o:
            cv2.circle(img, pt_o, radio + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt_o, radio, COLOR_ORIGEN, -1, cv2.LINE_AA)
            _texto_con_contorno(img, f"P{paso} Origen", (pt_o[0] + radio + 4, pt_o[1] - 6), (255, 255, 255), fuente, grosor)

        if pt_d:
            cv2.rectangle(img, (pt_d[0] - radio - 2, pt_d[1] - radio - 2),
                          (pt_d[0] + radio + 2, pt_d[1] + radio + 2), (255, 255, 255), -1)
            cv2.rectangle(img, (pt_d[0] - radio, pt_d[1] - radio),
                          (pt_d[0] + radio, pt_d[1] + radio), COLOR_DESTINO, -1)
            _texto_con_contorno(img, f"P{paso} Destino", (pt_d[0] + radio + 4, pt_d[1] + radio + 14), (255, 255, 255), fuente, grosor)

    return img


# =====================================================================
# INICIALIZACIÓN DEL NODO
# =====================================================================
def iniciar_o_recargar_nodo(url_colab, cfg):
    """
    Valida las entradas, libera el nodo anterior y crea uno nuevo.
    Evita bloqueos por input() y atrapa tanto Exception como SystemExit.
    """
    # --- Validación previa (falla rápido, antes de cargar Whisper o abrir RoboDK) ---
    ok, msg = validar_url_colab(url_colab)
    if not ok:
        est.registrar_alerta("error", msg)
        return
    if cfg["modo_camara"] == "ip":
        ok, msg = validar_ip_camara(cfg["url_ip_cam"])
        if not ok:
            est.registrar_alerta("error", msg)
            return
    if not cfg["modo_simulacion"]:
        if cfg["tipo_robot"] == "Dobot":
            est.registrar_alerta(
                "warning",
                "Dobot Magician está habilitado únicamente en Modo Simulación (RoboDK) por el momento. "
                "Activa 'Modo Simulación (RoboDK UI)' antes de inicializar.",
            )
            return
        ok, msg = validar_ip(cfg["ip_robot"])
        if not ok:
            est.registrar_alerta("error", msg)
            return
        if cfg["tipo_robot"] == "Niryo":
            ok, msg = verificar_conexion_niryo(cfg["ip_robot"])
            if not ok:
                est.registrar_alerta("error", msg)
                return

    # --- Liberar el nodo anterior (RoboDK, conexión al robot, Whisper) ---
    est.cerrar_nodo()

    buf_salida = io.StringIO()
    try:
        modo_init = "test" if cfg["modo_camara"] == "ip" else cfg["modo_camara"]  # evita el input() del Módulo 1
        with contextlib.redirect_stdout(buf_salida), contextlib.redirect_stderr(buf_salida):
            nodo = CommunicationNode(
                url_colab=url_colab,
                modo_camara=modo_init,
                modo_simulacion=cfg["modo_simulacion"],
                tipo_robot=cfg["tipo_robot"],
                ip_robot=cfg["ip_robot"] or IP_ROBOT_DEFECTO,
                velocidad_pct=cfg["velocidad_pct"] or VELOCIDAD_PCT_DEFECTO,
            )
            if cfg["modo_camara"] == "ip":
                ip_limpia = cfg["url_ip_cam"].strip()
                if ip_limpia and not ip_limpia.startswith("http://"):
                    ip_limpia = f"http://{ip_limpia}"
                nodo.mod1.modo_camara = "ip"
                nodo.mod1.url_ip = f"{ip_limpia}/video"

        with est.lock:
            est.nodo = nodo
            est.config_actual = dict(cfg)
            est.log_init = "\n".join(buf_salida.getvalue().splitlines()[-40:])
        est.registrar_alerta(
            "success",
            f"CommunicationNode inicializado (Robot: {cfg['tipo_robot']} "
            f"{'simulación' if cfg['modo_simulacion'] else 'físico'}, Cámara: {cfg['modo_camara']}).",
        )
    except (SystemExit, Exception) as e:
        salida = buf_salida.getvalue().strip()
        lineas = [ln.strip() for ln in salida.splitlines() if ln.strip()]
        est.actualizar(log_init="\n".join(lineas[-40:]))
        detalle = str(e) if isinstance(e, Exception) and str(e) else (lineas[-1] if lineas else f"código {getattr(e, 'code', '?')}")
        nombre_rdk = ESTACIONES_SIMULACION.get(cfg["tipo_robot"], "la estación .rdk")
        nombre_rob = NOMBRES_ROBOT_ROBODK.get(cfg["tipo_robot"], cfg["tipo_robot"])
        if cfg["modo_simulacion"]:
            ayuda = (
                f"En modo simulación se carga '{nombre_rdk}' desde la carpeta de los scripts "
                f"(robot '{nombre_rob}'). Verifica que el archivo exista y que RoboDK pueda abrirlo."
            )
        else:
            ayuda = (
                "En modo físico RoboDK se inicia solo en segundo plano; revisa la IP, la red y que el "
                "Niryo ONE esté encendido."
            )
        with est.lock:
            est.nodo = None
            est.config_actual = None
        est.registrar_alerta("error", f"Inicialización interrumpida: {detalle}. {ayuda}")


# =====================================================================
# HILO DE EJECUCIÓN (la interfaz nunca bloquea ni interrumpe al robot)
# =====================================================================
def _publicar_captura(id_tx, sobre):
    ruta_img = sobre.payload["ruta_imagen"]
    res = sobre.payload["resolucion_nativa"]
    img_bgr = cv2.imread(ruta_img)
    est.actualizar(
        orden=sobre.payload["instruccion"],
        origen_orden=sobre.payload.get("origen_orden", "voz"),
        imagen=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr is not None else None,
        caption=f"Escena capturada ({res[0]}x{res[1]} px) | TX: {id_tx[:8]}",
    )


def _hilo_ejecucion(nodo, modo, duracion_audio, mostrar_overlay, ensayo, orden_manual=None):
    id_tx = str(uuid.uuid4())
    tx = id_tx[:8]
    t_ini = time.perf_counter()
    nodo.reset_metricas()
    es_manual = orden_manual is not None
    try:
        if modo == "captura":
            est.set_etapa(
                "Capturando escena y aplicando orden manual (Módulo 1)..."
                if es_manual else "Capturando audio/imagen y transcribiendo con Whisper (Módulo 1)..."
            )
            sobre_1_2 = nodo.recolectar_desde_modulo1(
                id_tx, duracion_audio=duracion_audio, orden_manual=orden_manual
            )
            _publicar_captura(id_tx, sobre_1_2)
            if es_manual:
                est.registrar_alerta(
                    "success",
                    f"Captura local exitosa (TX: {tx}). Orden ingresada manualmente (Whisper omitido).",
                )
            else:
                est.registrar_alerta(
                    "success",
                    f"Captura local exitosa (TX: {tx}). Latencia Whisper: {sobre_1_2.payload['latencia_whisper_s']} s.",
                )
            return

        est.set_etapa("0/4 Verificando conexión con el Colab (/health)...")
        if not nodo.verificar_estado_modulo2():
            raise ConnectionError(
                f"Módulo 2 (Colab) inalcanzable en {nodo.url_colab}. Verifica Tailscale y la Celda 10 del notebook."
            )

        est.set_etapa(
            "1/4 Capturando escena y preparando orden manual (Módulo 1)..."
            if es_manual else "1/4 Capturando escena y transcribiendo orden (Módulo 1)..."
        )
        sobre_1_2 = nodo.recolectar_desde_modulo1(
            id_tx, duracion_audio=duracion_audio, orden_manual=orden_manual
        )
        _publicar_captura(id_tx, sobre_1_2)
        ruta_img = sobre_1_2.payload["ruta_imagen"]
        res = sobre_1_2.payload["resolucion_nativa"]

        if est.detener.is_set():
            est.registrar_alerta("warning", f"Ciclo detenido por el operador antes de consultar el VLM (TX: {tx}).")
            return

        est.set_etapa("2/4 Enviando a Qwen2.5-VL en Colab vía Tailscale (Módulo 2)...")
        sobre_2_3 = nodo.transmitir_m1_a_m2(sobre_1_2)

        if mostrar_overlay:
            img_anotada = dibujar_puntos_vlm(ruta_img, sobre_2_3.payload)
            if img_anotada is not None:
                est.actualizar(
                    imagen=img_anotada,
                    caption=f"Escena con puntos VLM ({res[0]}x{res[1]} px) | TX: {tx}",
                )

        est.set_etapa("3/4 Convirtiendo píxeles [u, v] a milímetros [X, Y] (Módulo 3)...")
        sobre_3_4 = nodo.transmitir_m2_a_m3(sobre_2_3)
        est.actualizar(plan_mm=sobre_3_4.payload)

        if est.detener.is_set():
            est.registrar_alerta("warning", f"Ciclo detenido por el operador antes de mover el robot (TX: {tx}).")
            return

        est.set_etapa(
            "4/4 Validando el plan completo (ensayo, sin mover el robot)..."
            if ensayo else "4/4 Validando alcance y ejecutando trayectorias en el robot (Módulo 4)..."
        )
        exito = nodo.transmitir_m3_a_m4(sobre_3_4, ensayo=ensayo, detener=est.detener)

        if exito and ensayo:
            est.registrar_alerta("success", f"Ensayo completado (TX: {tx}): el plan es alcanzable. NO se movió el robot.")
        elif exito:
            est.registrar_alerta("success", f"Ciclo completo ejecutado con éxito (TX: {tx}).")
        elif est.detener.is_set():
            est.registrar_alerta("warning", f"Secuencia detenida por el operador (TX: {tx}). {nodo.ultimo_error}")
        else:
            est.registrar_alerta("error", f"Secuencia abortada (TX: {tx}). {nodo.ultimo_error}")

    except Exception as e:
        est.registrar_alerta("error", f"Error en transacción {tx}: {e}")
    finally:
        nodo.metricas["total_s"] = round(time.perf_counter() - t_ini, 3)
        with est.lock:
            est.metricas = dict(nodo.metricas)
            est.etapa = ""
            est.ejecutando = False
            est.desarmar_pendiente = True   # el armado se pierde tras cada ejecución


def _hilo_init(url_colab, cfg):
    try:
        iniciar_o_recargar_nodo(url_colab, cfg)
    except Exception as e:  # red de seguridad: el hilo nunca debe morir en silencio
        est.registrar_alerta("error", f"Error inesperado al inicializar: {e}")
    finally:
        with est.lock:
            est.etapa = ""
            est.ejecutando = False


def lanzar_inicializacion(url_colab, cfg):
    """La inicialización (Whisper, RoboDK, calibrate_auto) también va en un hilo: tocar un widget no la interrumpe."""
    with est.lock:
        if est.ejecutando:
            est.registrar_alerta("warning", "Hay una operación en curso.")
            return False
        est.ejecutando = True
        est.etapa = "Inicializando el nodo (Whisper, RoboDK y conexión con el robot)..."
        est.hilo = threading.Thread(target=_hilo_init, args=(url_colab, cfg), daemon=True)
        est.hilo.start()
    return True


def lanzar_ejecucion(modo, duracion_audio, mostrar_overlay, ensayo, url_colab, orden_manual=None):
    with est.lock:
        if est.ejecutando:
            est.registrar_alerta("warning", "Ya hay una ejecución en curso.")
            return False
        nodo = est.nodo
        if nodo is None:
            est.registrar_alerta("warning", "Inicializa primero el CommunicationNode desde el menú izquierdo.")
            return False
        nodo.url_colab = url_colab.rstrip("/")
        est.detener.clear()
        est.ejecutando = True
        est.hilo = threading.Thread(
            target=_hilo_ejecucion,
            args=(nodo, modo, duracion_audio, mostrar_overlay, ensayo, orden_manual),
            daemon=True,
        )
        est.hilo.start()
    return True


# =====================================================================
# INTERFAZ PRINCIPAL
# =====================================================================
# Tras una ejecución el armado se anula (debe confirmarse de nuevo). Se hace ANTES de crear el widget.
if est.desarmar_pendiente:
    st.session_state["armado"] = False
    est.desarmar_pendiente = False

ejecutando_inicio = est.ejecutando   # una sola lectura para toda la pasada (evita estados inconsistentes)
bloqueado = ejecutando_inicio        # mientras corre el robot, la configuración queda bloqueada

# ---------------------------------------------------------------------
# ZONA IZQUIERDA: Menú de opciones, configuraciones y herramientas
# ---------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Menú y Configuraciones")
    st.caption(
        "Control de robots articulados mediante lenguaje natural y visión utilizando un modelo de visión-lenguaje (VLM)"
    )
    st.divider()

    st.markdown(
        f"""
        <div class="titulo-colab-row">
            <span>1. Conexión Módulo 2 (Colab)</span>
            <a class="colab-link-icon"
               href="{URL_NOTEBOOK_COLAB}"
               target="_blank"
               rel="noopener noreferrer"
               title="Abrir Notebook del Módulo 2 en Google Colab">
               🔗 Colab
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    url_colab = st.text_input(
        "URL Tailscale del Colab",
        value=URL_COLAB_DEFECTO,
        help="Pega aquí la IP privada que imprime la Celda 5/10 de Google Colab. Se aplica al instante.",
        disabled=bloqueado,
    )

    st.subheader("2. Captura (Módulo 1)")
    modo_camara = st.selectbox("Modo de Cámara", options=["test", "usb", "ip"], index=0, disabled=bloqueado)
    url_ip_cam = ""
    if modo_camara == "ip":
        url_ip_cam = st.text_input("IP Webcam (ej. 192.168.1.15:8080)", value="192.168.1.15:8080", disabled=bloqueado)

    modo_orden_manual = st.toggle(
        "Ingreso manual de orden (texto)",
        value=False,
        disabled=bloqueado,
        help="Activa para escribir la instrucción por teclado en lugar de grabarla por voz con Whisper. "
             "Se aplica al instante sin reiniciar el nodo.",
    )
    orden_manual_txt = ""
    if modo_orden_manual:
        orden_manual_txt = st.text_area(
            "Orden manual para el robot",
            placeholder="Ej.: Intercambia el cubo rojo con el cubo azul usando un punto medio como pivote.",
            height=90,
            disabled=bloqueado,
            key="orden_manual_txt",
        )
    duracion_audio = st.slider(
        "Duración de grabación de voz (s)", min_value=3, max_value=15, value=10,
        disabled=bloqueado or modo_camara == "test" or modo_orden_manual,
        help="Sin efecto cuando está activo el ingreso manual de orden o el modo de cámara 'test'.",
    )

    st.subheader("3. Robot (Módulo 4)")
    modo_simulacion = st.toggle("Modo Simulación (RoboDK UI)", value=MODO_SIMULACION_DEFECTO, disabled=bloqueado)
    tipo_robot = st.selectbox("Tipo de Robot", options=["Niryo", "Dobot"], index=0, disabled=bloqueado)
    ip_robot = st.text_input(
        "IP / Puerto del Robot Físico", value=IP_ROBOT_DEFECTO, disabled=modo_simulacion or bloqueado
    )
    velocidad_pct = st.slider(
        "Velocidad máxima del brazo (%)", min_value=10, max_value=100, value=VELOCIDAD_PCT_DEFECTO, step=5,
        disabled=modo_simulacion or bloqueado,
        help="Se fija al conectar con el robot. Mantén un valor bajo en las primeras pruebas.",
    )
    if modo_simulacion:
        st.caption(f"📂 Estación RoboDK: `{ESTACIONES_SIMULACION.get(tipo_robot, '-')}`")
    elif tipo_robot == "Dobot":
        st.caption(
            "ℹ️ Dobot Magician solo está habilitado en Modo Simulación (RoboDK) por el momento. "
            "Activa el interruptor superior."
        )
    else:
        st.caption(
            "⚠️ Modo físico: al aplicar los cambios se ejecuta calibrate_auto() y el robot PUEDE moverse. "
            "Despeja el área de trabajo."
        )

    # --- Detección de cambios sin aplicar (alternar orden manual/voz NO requiere reiniciar el nodo) ---
    cfg_ui = {
        "modo_camara": modo_camara,
        "url_ip_cam": url_ip_cam.strip() if modo_camara == "ip" else "",
        "modo_simulacion": modo_simulacion,
        "tipo_robot": tipo_robot,
        "ip_robot": "" if modo_simulacion else ip_robot.strip(),
        "velocidad_pct": 0 if modo_simulacion else velocidad_pct,
    }
    cfg_act = est.config_actual          # una sola lectura (el hilo de inicialización puede cambiarla)
    nodo_activo = est.nodo is not None and cfg_act is not None
    pendiente = nodo_activo and cfg_ui != cfg_act

    st.divider()
    st.subheader("🛠️ Herramientas")

    if nodo_activo:
        modo_txt = "simulación" if cfg_act["modo_simulacion"] else "físico"
        orden_txt = "manual" if modo_orden_manual else "voz"
        st.caption(
            f"🟢 Nodo activo — {cfg_act['tipo_robot']} ({modo_txt}), cámara: {cfg_act['modo_camara']}, orden: {orden_txt}"
        )
    else:
        st.caption("⚪ Nodo sin inicializar")
    if pendiente:
        st.warning("Hay cambios de configuración SIN APLICAR. Pulsa «Inicializar / Aplicar Cambios».", icon="⚠️")

    if _ancho_completo(st.button, "🔌 Inicializar / Aplicar Cambios", disabled=bloqueado):
        if lanzar_inicializacion(url_colab, dict(cfg_ui)):
            st.rerun()

    if _ancho_completo(st.button, "📡 Verificar Conexión Colab (/health)", disabled=bloqueado):
        if est.nodo is None:
            est.registrar_alerta("warning", "Primero presiona 'Inicializar / Aplicar Cambios'.")
        else:
            ok_url, msg_url = validar_url_colab(url_colab)
            if not ok_url:
                est.registrar_alerta("error", msg_url)
            else:
                est.nodo.url_colab = url_colab.rstrip("/")
                if est.nodo.verificar_estado_modulo2():
                    est.registrar_alerta("success", f"Módulo 2 (Colab) en línea y respondiendo en {url_colab}.")
                else:
                    est.registrar_alerta(
                        "error",
                        f"No se pudo contactar al Módulo 2 en {url_colab}. Verifica Tailscale y la Celda 10.",
                    )

    st.divider()
    st.subheader("▶️ Ejecución")
    ensayo = st.checkbox(
        "🧪 Modo ensayo (valida el plan, NO mueve el robot)", disabled=bloqueado, key="ensayo"
    )
    requiere_armado = (not modo_simulacion) and (not ensayo)
    armado = st.checkbox(
        "🔓 Armar robot: confirmo que el área de trabajo está despejada",
        key="armado", disabled=bloqueado or not requiere_armado,
        help="Obligatorio en modo físico. Se desactiva solo al terminar cada ejecución.",
    )
    mostrar_overlay = st.checkbox("Mostrar puntos VLM sobre la imagen", value=True, disabled=bloqueado)

    puede_ejecutar = (
        nodo_activo and not pendiente and not bloqueado and (armado or not requiere_armado)
    )
    ejecutar_btn = _ancho_completo(
        st.button, "▶️ EJECUTAR CICLO COMPLETO", type="primary", key="btn_ejecutar", disabled=not puede_ejecutar
    )
    paro_btn = _ancho_completo(st.button, "⛔ PARO (tras el movimiento en curso)", key="btn_paro", disabled=not bloqueado)
    st.caption(
        "El paro por software detiene la secuencia antes del siguiente movimiento. "
        "NO sustituye un paro de emergencia físico (ISO 13850)."
    )
    etiqueta_solo_m1 = (
        "📷 Solo Capturar Escena y Orden (M1)" if modo_orden_manual else "📷 Solo Capturar y Transcribir (M1)"
    )
    solo_captura_btn = _ancho_completo(
        st.button, etiqueta_solo_m1, disabled=bloqueado or not nodo_activo or pendiente
    )

# ---------------------------------------------------------------------
# ACCIONES DE LOS BOTONES
# ---------------------------------------------------------------------
if paro_btn:
    est.detener.set()
    est.registrar_alerta("warning", "PARO solicitado: la secuencia se detendrá antes del siguiente movimiento.")

if solo_captura_btn:
    if modo_orden_manual and not orden_manual_txt.strip():
        est.registrar_alerta(
            "warning",
            "El ingreso manual de orden está activo, pero el texto está vacío. Escribe una orden antes de capturar.",
        )
    else:
        orden_arg = orden_manual_txt.strip() if modo_orden_manual else None
        if lanzar_ejecucion("captura", duracion_audio, mostrar_overlay, ensayo, url_colab, orden_manual=orden_arg):
            st.rerun()

if ejecutar_btn:
    ok_url, msg_url = validar_url_colab(url_colab)
    if not ok_url:
        est.registrar_alerta("error", msg_url)
    elif modo_orden_manual and not orden_manual_txt.strip():
        est.registrar_alerta(
            "warning",
            "El ingreso manual de orden está activo, pero el texto está vacío. Escribe una instrucción antes de ejecutar.",
        )
    else:
        orden_arg = orden_manual_txt.strip() if modo_orden_manual else None
        if lanzar_ejecucion("ciclo", duracion_audio, mostrar_overlay, ensayo, url_colab, orden_manual=orden_arg):
            st.rerun()  # rerun completo: bloquea la configuración y activa el refresco periódico


# ---------------------------------------------------------------------
# ZONA DERECHA: imagen, orden, plan, métricas y alertas (se refresca sola mientras hay una ejecución)
# ---------------------------------------------------------------------
ETIQUETAS_METRICAS = [
    ("latencia_whisper_s", "Whisper (M1)"),
    ("round_trip_s", "Round-trip Colab"),
    ("inferencia_vlm_s", "Inferencia VLM"),
    ("red_s", "Red"),
    ("modulo3_s", "Homografía (M3)"),
    ("validacion_plan_s", "Validación plan"),
    ("robot_s", "Robot (M4)"),
    ("total_s", "Total"),
]


def panel_principal(sondeo: bool):
    snap = est.instantanea()

    # Fin de la ejecución: rerun completo para reactivar los controles y detener el refresco
    if sondeo and not snap["ejecutando"]:
        st.rerun()

    if snap["ejecutando"]:
        st.info(f"⏳ En ejecución — {snap['etapa']}", icon="⏳")

    with st.container(border=True):
        st.subheader("📷 Imagen Capturada")
        if snap["imagen"] is not None:
            _ancho_completo(st.image, snap["imagen"], caption=snap["caption"])
        else:
            st.info(
                "Aún no se ha capturado ninguna imagen. Presiona 'Ejecutar Ciclo Completo' o 'Solo Capturar y Transcribir'."
            )

    titulo_orden = '⌨️ "Orden Manual"' if snap["origen_orden"] == "manual" else '🎤 "Orden Transcrita"'
    st.markdown(
        f"""
        <div class="bloque-orden">
            <h4>{titulo_orden}</h4>
            <div class="texto-orden">{html.escape(str(snap["orden"]))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if snap["plan_mm"] is not None:
        with st.expander("📐 Ver detalles del plan generado (JSON + Coordenadas en mm)"):
            st.json(snap["plan_mm"])

    presentes = [(etq, snap["metricas"][k]) for k, etq in ETIQUETAS_METRICAS if k in snap["metricas"]]
    if presentes:
        with st.expander("⏱️ Métricas del último ciclo", expanded=True):
            columnas = st.columns(len(presentes))
            for col, (etq, valor) in zip(columnas, presentes):
                col.metric(etq, f"{valor:.2f} s")

    # --- Alertas (ISA-18.2: hora, prioridad, reconocimiento) ---
    with st.container(border=True):
        st.markdown("**🚨 Alertas y Errores**")
        al = snap["alerta"]
        tipo = al["tipo"]
        texto = f"[{al['hora']}] [{PRIORIDAD[tipo]}] {al['mensaje']}"
        if not al["reconocida"]:
            texto += "  —  SIN RECONOCER"
        icono = ICONOS[tipo]
        if tipo == "success":
            st.success(texto, icon=icono)
        elif tipo == "warning":
            st.warning(texto, icon=icono)
        elif tipo == "error":
            st.error(texto, icon=icono)
        else:
            st.info(texto, icon=icono)

        if not al["reconocida"]:
            if _ancho_completo(st.button, "✔ Reconocer alarma", key="btn_reconocer"):
                est.reconocer_alerta()
                st.rerun(scope="fragment")

        if snap["historial"]:
            with st.expander("Ver historial de eventos"):
                for item in snap["historial"]:
                    st.text(item)
        if est.log_init:
            with st.expander("Registro de consola de la última inicialización"):
                st.code(est.log_init, language="text")


# Mientras hay una ejecución, el panel se refresca cada segundo sin interrumpir el hilo del robot
st.fragment(panel_principal, run_every=1.0 if ejecutando_inicio else None)(ejecutando_inicio)
