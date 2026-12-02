import copy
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
import streamlit.components.v1 as components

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

import modulo3
import calibracion_mesa as cal_mesa
from modulo1_captura import RUTA_TEST_IMAGEN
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

# Registro único del componente Canvas interactivo (zoom, pan, seguimiento live del cursor)
try:
    _RUTA_VISOR_CAL = cal_mesa.asegurar_visor_html()
    _visor_calibracion_comp = components.declare_component(
        "visor_calibracion_m3",
        path=_RUTA_VISOR_CAL,
    )
except Exception:
    _visor_calibracion_comp = None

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


def _contenedor_scroll(alto_px: int, border: bool = True):
    """Crea un contenedor con scroll vertical independiente (compatible con versiones anteriores)."""
    try:
        return st.container(height=alto_px, border=border)
    except TypeError:
        return st.container(border=border)


tema_actual = obtener_tema_actual()

# ---------------------------------------------------------------------
# PALETA (criterios aplicados)
#  - ISA-101: fondos neutros (grises); el color saturado se reserva para estados/acciones con significado.
#  - IEC 60073 / IEC 60204-1: VERDE = marcha/ejecutar, ROJO = paro/emergencia, AZUL = acción de configuración/guardar.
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
BTN_GUARDAR_BG = "#1D4ED8"      # blanco -> 6.70:1 (azul: guardar calibración)
BTN_GUARDAR_HOVER = "#1E40AF"   # 8.59:1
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

    /* Todos los botones deshabilitados del sidebar con contraste WCAG legible */
    [data-testid="stSidebar"] [data-testid="stButton"] button:disabled {{
        background-color: {BTN_DESHAB_BG} !important;
        border: 1.5px solid #4B5563 !important;
        color: {BTN_DESHAB_TXT} !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stButton"] button:disabled [data-testid="stMarkdownContainer"] p {{
        color: {BTN_DESHAB_TXT} !important;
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

    /* GUARDAR CALIBRACIÓN = azul (acción de configuración, distinta de marcha/paro) */
    [class*="st-key-btn_cal_guardar"] button {{
        background-color: {BTN_GUARDAR_BG} !important;
        border: 2px solid {BTN_GUARDAR_HOVER} !important;
        color: #FFFFFF !important;
        font-weight: 700;
    }}
    [class*="st-key-btn_cal_guardar"] button:hover:not(:disabled) {{
        background-color: {BTN_GUARDAR_HOVER} !important;
    }}
    [class*="st-key-btn_cal_guardar"] button [data-testid="stMarkdownContainer"] p {{
        color: #FFFFFF !important;
        font-weight: 700;
    }}
    [class*="st-key-btn_cal_guardar"] button:disabled {{
        background-color: {BTN_DESHAB_BG} !important;
        border: 2px solid #4B5563 !important;
        color: {BTN_DESHAB_TXT} !important;
        opacity: 1 !important;
    }}
    [class*="st-key-btn_cal_guardar"] button:disabled [data-testid="stMarkdownContainer"] p {{
        color: {BTN_DESHAB_TXT} !important;
    }}

    /* Texto blanco en botones marcha y paro activos */
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:not(:disabled),
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:not(:disabled) [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:not(:disabled),
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:not(:disabled) [data-testid="stMarkdownContainer"] p {{
        color: #FFFFFF !important;
        font-weight: 700;
    }}

    /* Estado deshabilitado en marcha y paro */
    [data-testid="stSidebar"] [class*="st-key-btn_ejecutar"] button:disabled,
    [data-testid="stSidebar"] [class*="st-key-btn_paro"] button:disabled {{
        border: 2px solid #4B5563 !important;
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

    /* Resumen compacto de prueba bajo el visor de calibración */
    .cal-live-strip {{
        background-color: #1F2937;
        border: 1px solid #4B5563;
        border-radius: 6px;
        padding: 7px 12px;
        margin: 6px 0 8px 0;
        font-size: 0.88rem;
        color: #F9FAFB !important;
        font-variant-numeric: tabular-nums;
    }}
    .cal-live-strip code {{
        background-color: #111827;
        color: #FDE047;
        padding: 1px 5px;
        border-radius: 4px;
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
# UTILIDADES: VALIDACIÓN Y DIBUJO (OPERACIÓN)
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
    esc = max(max(ancho, alto) / 1280.0, 0.6)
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

    est.cerrar_nodo()

    buf_salida = io.StringIO()
    try:
        modo_init = "test" if cfg["modo_camara"] == "ip" else cfg["modo_camara"]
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
            est.desarmar_pendiente = True


def _hilo_init(url_colab, cfg):
    try:
        iniciar_o_recargar_nodo(url_colab, cfg)
    except Exception as e:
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
# ESTADO Y UTILIDADES DE LA PANTALLA DE CALIBRACIÓN (MÓDULO 3)
# =====================================================================
def _cargar_borrador_calibracion_desde_disco(forzar: bool = False):
    """Carga los valores vigentes de calibracion_modulo3.json (o por defecto) en session_state."""
    if not forzar and "cal_inicializada" in st.session_state:
        return
    datos = cal_mesa.cargar_datos_calibracion()
    st.session_state["cal_puntos"] = copy.deepcopy(datos["puntos"])
    st.session_state["cal_dx_niryo"] = float(datos["desfases_robot"]["Niryo"][0])
    st.session_state["cal_dy_niryo"] = float(datos["desfases_robot"]["Niryo"][1])
    st.session_state["cal_dx_dobot"] = float(datos["desfases_robot"]["Dobot"][0])
    st.session_state["cal_dy_dobot"] = float(datos["desfases_robot"]["Dobot"][1])
    st.session_state["in_dx_niryo"] = st.session_state["cal_dx_niryo"]
    st.session_state["in_dy_niryo"] = st.session_state["cal_dy_niryo"]
    st.session_state["in_dx_dobot"] = st.session_state["cal_dx_dobot"]
    st.session_state["in_dy_dobot"] = st.session_state["cal_dy_dobot"]
    rot_val = int(datos.get("rotacion_grados", 0))
    st.session_state["cal_rotacion"] = rot_val if rot_val in (0, 90, 180, -90) else 0
    st.session_state["cal_rot_sel"] = st.session_state["cal_rotacion"]
    st.session_state["cal_guardar_res"] = datos.get("resolucion_calibracion") is not None
    st.session_state["chk_cal_guardar_res"] = st.session_state["cal_guardar_res"]
    st.session_state["cal_editor_ver"] = st.session_state.get("cal_editor_ver", 0) + 1
    st.session_state["cal_undo"] = []
    st.session_state["cal_msg"] = None
    st.session_state["cal_ik_res"] = None

    if "cal_img_base_rgb" not in st.session_state:
        st.session_state["cal_img_base_rgb"] = None
        st.session_state["cal_img_origen"] = ""
        st.session_state["cal_img_ver"] = 0
        st.session_state["cal_uri_cache_key"] = None
        st.session_state["cal_uri_cache_val"] = None
        st.session_state["cal_ultimo_click_id"] = None
        st.session_state["cal_ultimo_upload"] = None
        ruta_def = RUTA_TEST_IMAGEN
        if not os.path.isfile(ruta_def):
            ruta_def = os.path.join(cal_mesa.DIRECTORIO_SCRIPTS, RUTA_TEST_IMAGEN)
        if os.path.isfile(ruta_def):
            img_bgr = cv2.imread(ruta_def)
            if img_bgr is not None:
                st.session_state["cal_img_base_rgb"] = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                st.session_state["cal_img_origen"] = ruta_def
                st.session_state["cal_img_ver"] = 1

    if "cal_prueba_u" not in st.session_state:
        p0 = datos["puntos"][0]
        st.session_state["cal_prueba_u"] = float(p0["u"])
        st.session_state["cal_prueba_v"] = float(p0["v"])
        st.session_state["in_cal_prueba_u"] = float(p0["u"])
        st.session_state["in_cal_prueba_v"] = float(p0["v"])
    st.session_state["cal_inicializada"] = True


def _guardar_undo_cal():
    pila = st.session_state.setdefault("cal_undo", [])
    pila.append(copy.deepcopy(st.session_state["cal_puntos"]))
    st.session_state["cal_undo"] = pila[-15:]


def _establecer_imagen_cal(img_rgb: np.ndarray, origen_txt: str, desde_upload: bool = False):
    """
    Reemplaza la imagen de calibración activa e invalida la caché del visor.
    Si la nueva imagen viene de Ruta o Cámara (desde_upload=False), limpia 'cal_ultimo_upload'
    para que volver a 'Explorar archivos' vuelva a sobrescribir inmediatamente con el archivo elegido.
    """
    st.session_state["cal_img_base_rgb"] = img_rgb
    st.session_state["cal_img_origen"] = origen_txt
    st.session_state["cal_img_ver"] = st.session_state.get("cal_img_ver", 0) + 1
    st.session_state["cal_uri_cache_key"] = None
    st.session_state["cal_uri_cache_val"] = None
    st.session_state["cal_ik_res"] = None
    if not desde_upload:
        st.session_state["cal_ultimo_upload"] = None


def _obtener_data_uri_cacheada(img_trabajo: np.ndarray, rotacion: int) -> tuple[str, str]:
    """Devuelve (img_id, data_uri) cacheado por versión de imagen y rotación."""
    img_ver = st.session_state.get("cal_img_ver", 0)
    cache_key = f"img_{img_ver}_rot_{rotacion}"
    if st.session_state.get("cal_uri_cache_key") != cache_key or not st.session_state.get("cal_uri_cache_val"):
        st.session_state["cal_uri_cache_val"] = cal_mesa.imagen_rgb_a_data_uri(img_trabajo, calidad_jpg=95)
        st.session_state["cal_uri_cache_key"] = cache_key
    return cache_key, st.session_state["cal_uri_cache_val"]


def _extraer_puntos_desde_editor(resultado_editor) -> list:
    """Convierte la salida de st.data_editor (list[dict] o DataFrame) al formato interno."""
    if hasattr(resultado_editor, "to_dict"):
        filas = resultado_editor.to_dict(orient="records")
    elif isinstance(resultado_editor, list):
        filas = resultado_editor
    else:
        filas = []

    puntos_limpios = []
    for idx, f in enumerate(filas):
        if not isinstance(f, dict):
            continue
        u = f.get("U (px)")
        v = f.get("V (px)")
        xf = f.get("X (mm)")
        yf = f.get("Y (mm)")
        if all(val is None or (isinstance(val, float) and np.isnan(val)) for val in (u, v, xf, yf)):
            continue

        def _num_o_cero(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return 0.0
            try:
                return round(float(val), 2)
            except (TypeError, ValueError):
                return 0.0

        ref = f.get("Ref.")
        ref_txt = str(ref).strip() if ref is not None and str(ref).strip() else (
            "Centro frontal" if idx == 0 else f"Punto {idx}"
        )
        puntos_limpios.append({
            "referencia": ref_txt,
            "u": _num_o_cero(u),
            "v": _num_o_cero(v),
            "x_frente": _num_o_cero(xf),
            "y_frente": _num_o_cero(yf),
        })
    return puntos_limpios


def _resolver_ruta_imagen(ruta_txt: str) -> str:
    ruta_limpia = os.path.expanduser((ruta_txt or "").strip())
    if os.path.isfile(ruta_limpia):
        return ruta_limpia
    candidata = os.path.join(cal_mesa.DIRECTORIO_SCRIPTS, ruta_limpia)
    if os.path.isfile(candidata):
        return candidata
    return ruta_limpia


def panel_calibracion(url_ip_cam_sidebar: str):
    """Pantalla completa dedicada a la calibración planar del Módulo 3."""
    # Aplicar banderas pendientes ANTES de instanciar widgets
    if st.session_state.pop("cal_recarga_pendiente", False):
        _cargar_borrador_calibracion_desde_disco(forzar=True)
        msg_post = st.session_state.pop("cal_msg_post_recarga", None)
        if msg_post:
            st.session_state["cal_msg"] = msg_post
    else:
        _cargar_borrador_calibracion_desde_disco()

    prueba_pend = st.session_state.pop("cal_prueba_pendiente", None)
    if prueba_pend is not None:
        st.session_state["cal_prueba_u"] = prueba_pend[0]
        st.session_state["cal_prueba_v"] = prueba_pend[1]
        st.session_state["in_cal_prueba_u"] = prueba_pend[0]
        st.session_state["in_cal_prueba_v"] = prueba_pend[1]

    resumen_activo = modulo3.obtener_resumen_calibracion()

    # --- Barra superior compacta ---
    col_tit, col_volver = st.columns([4.5, 1.3], vertical_alignment="center")
    with col_tit:
        st.markdown("### 📐 Calibración de Mesa de Trabajo (Módulo 3)")
        res_act_txt = (
            f"{resumen_activo['resolucion_calibracion'][0]}x{resumen_activo['resolucion_calibracion'][1]} px"
            if resumen_activo.get("resolucion_calibracion") else "Libre (sin filtro)"
        )
        act_en = resumen_activo.get("actualizado_en") or "valores integrados"
        st.caption(
            f"Activa en M3: `{resumen_activo.get('origen_archivo')}` "
            f"| {resumen_activo.get('n_puntos', 0)} pts | RMS: {resumen_activo.get('error_rms_mm')} mm "
            f"| Res.: {res_act_txt} | Actualizada: {act_en}"
        )
    with col_volver:
        if _ancho_completo(st.button, "⬅️ Volver a Operación", key="btn_cal_volver_top"):
            st.session_state["vista_actual"] = "operacion"
            st.rerun()

    # Mensaje contextual de la última acción
    msg_cal = st.session_state.get("cal_msg")
    if msg_cal:
        tipo_m, texto_m = msg_cal
        if tipo_m == "success":
            st.success(texto_m, icon="✅")
        elif tipo_m == "warning":
            st.warning(texto_m, icon="⚠️")
        elif tipo_m == "error":
            st.error(texto_m, icon="⛔")
        else:
            st.info(texto_m, icon="ℹ️")

    # =================================================================
    # A. SELECCIÓN DE IMAGEN DE CALIBRACIÓN (PLEGABLE PARA GANAR ESPACIO)
    # =================================================================
    img_base_prev = st.session_state.get("cal_img_base_rgb")
    etiq_origen = st.session_state.get("cal_img_origen") or "Sin imagen cargada"
    if img_base_prev is not None:
        etiq_exp = f"1. Imagen de referencia — {etiq_origen} ({img_base_prev.shape[1]}×{img_base_prev.shape[0]} px)"
    else:
        etiq_exp = "1. Imagen de referencia — Sin imagen cargada"

    with st.expander(etiq_exp, expanded=(img_base_prev is None or st.session_state.get("cal_exp_abierto", True))):
        col_f1, col_f2 = st.columns([2.4, 1.0], gap="medium")
        with col_f1:
            fuente_img = st.radio(
                "Origen de la imagen",
                options=["📁 Explorar archivos", "🔗 Ruta específica", "📷 Capturar desde cámara"],
                horizontal=True,
                key="cal_fuente_img",
            )
        with col_f2:
            rotacion = st.selectbox(
                "Rotación opcional (grados)",
                options=[0, 90, 180, -90],
                index=[0, 90, 180, -90].index(
                    st.session_state.get("cal_rotacion", 0)
                    if st.session_state.get("cal_rotacion", 0) in (0, 90, 180, -90) else 0
                ),
                key="cal_rot_sel",
                help="Mantén 0° salvo que el Módulo 1 también rote las imágenes con el mismo ángulo.",
            )
            st.session_state["cal_rotacion"] = rotacion

        if rotacion != 0:
            st.warning(
                f"Rotación activa ({rotacion}°): el Módulo 1 debe capturar con exactamente la misma orientación "
                f"para que las coordenadas del VLM y la homografía coincidan. Se recomienda calibrar en 0°.",
                icon="⚠️",
            )

        if fuente_img == "📁 Explorar archivos":
            archivo_subido = st.file_uploader(
                "Selecciona una fotografía de la mesa de trabajo (.jpg, .jpeg, .png)",
                type=["jpg", "jpeg", "png"],
                key="cal_uploader",
            )
            if archivo_subido is None:
                st.session_state["cal_ultimo_upload"] = None
            else:
                firma = (archivo_subido.name, archivo_subido.size)
                # Sobrescribe automáticamente si es un archivo nuevo O si se regresó tras usar Ruta/Cámara
                if firma != st.session_state.get("cal_ultimo_upload"):
                    raw_bytes = np.frombuffer(archivo_subido.getvalue(), dtype=np.uint8)
                    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        st.session_state["cal_msg"] = ("error", f"No se pudo decodificar la imagen '{archivo_subido.name}'.")
                    else:
                        st.session_state["cal_ultimo_upload"] = firma
                        _establecer_imagen_cal(
                            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                            f"Archivo: {archivo_subido.name}",
                            desde_upload=True,
                        )
                        st.session_state["cal_msg"] = (
                            "success",
                            f"Imagen '{archivo_subido.name}' ({img_bgr.shape[1]}×{img_bgr.shape[0]} px) cargada.",
                        )
                        st.rerun()

        elif fuente_img == "🔗 Ruta específica":
            c_ruta, c_btn = st.columns([4.0, 1.2], vertical_alignment="bottom")
            with c_ruta:
                ruta_input = st.text_input(
                    "Ruta absoluta o relativa a la carpeta de scripts",
                    value=st.session_state.get("cal_ruta_input", RUTA_TEST_IMAGEN),
                    placeholder="Ej.: Images/MesaTrabajo1.jpeg o /home/usuario/fotos/mesa.jpg",
                    key="cal_ruta_input",
                )
            with c_btn:
                if _ancho_completo(st.button, "📂 Cargar ruta", key="btn_cal_cargar_ruta"):
                    ruta_res = _resolver_ruta_imagen(ruta_input)
                    if not os.path.isfile(ruta_res):
                        st.session_state["cal_msg"] = ("error", f"No existe ningún archivo en '{ruta_res}'.")
                    else:
                        img_bgr = cv2.imread(ruta_res)
                        if img_bgr is None:
                            st.session_state["cal_msg"] = ("error", f"No se pudo leer '{ruta_res}' como imagen válida.")
                        else:
                            _establecer_imagen_cal(
                                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                                f"Ruta: {ruta_res}",
                                desde_upload=False,
                            )
                            st.session_state["cal_msg"] = ("success", f"Imagen cargada desde '{ruta_res}'.")
                            st.rerun()

        else:  # "📷 Capturar desde cámara"
            c_src, c_param, c_cap = st.columns([1.8, 2.0, 1.4], vertical_alignment="bottom")
            with c_src:
                tipo_cap = st.selectbox(
                    "Fuente de captura",
                    options=["Webcam USB", "IP Webcam", "Última imagen de Operación"],
                    key="cal_tipo_cap",
                )
            with c_param:
                if tipo_cap == "Webcam USB":
                    idx_usb = st.number_input(
                        "Índice de cámara USB", min_value=0, max_value=10, value=0, step=1,
                        help="Usa 0 para la cámara por defecto o 1 si tienes webcam externa (como en captura.py).",
                        key="cal_idx_usb",
                    )
                    ip_cap = ""
                elif tipo_cap == "IP Webcam":
                    idx_usb = 0
                    ip_cap = st.text_input(
                        "IP:Puerto de IP Webcam",
                        value=url_ip_cam_sidebar or "192.168.1.15:8080",
                        key="cal_ip_cap",
                    )
                else:
                    idx_usb = 0
                    ip_cap = ""
                    st.caption("Reutiliza la última foto capturada en la pantalla de Operación.")
            with c_cap:
                if _ancho_completo(st.button, "📸 Capturar ahora", key="btn_cal_capturar"):
                    if tipo_cap == "Última imagen de Operación":
                        snap_op = est.instantanea()
                        if snap_op["imagen"] is None:
                            st.session_state["cal_msg"] = (
                                "warning",
                                "Aún no hay ninguna imagen capturada en la pantalla de Operación.",
                            )
                        else:
                            _establecer_imagen_cal(
                                snap_op["imagen"].copy(),
                                "Última captura de Operación",
                                desde_upload=False,
                            )
                            st.session_state["cal_msg"] = ("success", "Imagen copiada desde la vista de Operación.")
                            st.rerun()
                    elif tipo_cap == "Webcam USB":
                        img_rgb, err = cal_mesa.capturar_fotograma_calibracion(int(idx_usb))
                        if err:
                            st.session_state["cal_msg"] = ("error", err)
                        else:
                            _establecer_imagen_cal(
                                img_rgb,
                                f"Webcam USB (índice {int(idx_usb)})",
                                desde_upload=False,
                            )
                            st.session_state["cal_msg"] = (
                                "success",
                                f"Fotograma capturado ({img_rgb.shape[1]}×{img_rgb.shape[0]} px) en calibracion_escena.jpg.",
                            )
                            st.rerun()
                    else:
                        ok_ip, msg_ip = validar_ip_camara(ip_cap)
                        if not ok_ip:
                            st.session_state["cal_msg"] = ("error", msg_ip)
                        else:
                            ip_limpia = ip_cap.strip()
                            if not ip_limpia.startswith(("http://", "https://")):
                                ip_limpia = f"http://{ip_limpia}"
                            url_video = ip_limpia if ip_limpia.endswith("/video") else f"{ip_limpia}/video"
                            img_rgb, err = cal_mesa.capturar_fotograma_calibracion(url_video)
                            if err:
                                st.session_state["cal_msg"] = ("error", err)
                            else:
                                _establecer_imagen_cal(
                                    img_rgb,
                                    f"IP Webcam ({url_video})",
                                    desde_upload=False,
                                )
                                st.session_state["cal_msg"] = (
                                    "success",
                                    f"Fotograma capturado ({img_rgb.shape[1]}×{img_rgb.shape[0]} px) desde IP Webcam.",
                                )
                                st.rerun()

    # Preparar imagen activa (con rotación si se seleccionó)
    img_base = st.session_state.get("cal_img_base_rgb")
    img_trabajo = cal_mesa.rotar_imagen_rgb(img_base, rotacion) if img_base is not None else None
    resolucion_img = [int(img_trabajo.shape[1]), int(img_trabajo.shape[0])] if img_trabajo is not None else None

    # =================================================================
    # B. ESPACIO DE TRABAJO EN DOS COLUMNAS DE IGUAL ALTURA (SIN HUECO NEGRO)
    #    - Izquierda: Visor Canvas interactivo fijo (Zoom, Pan, Cursor en vivo)
    #    - Derecha  : Panel independiente con scroll propio + pestañas
    # =================================================================
    col_img, col_ctrl = st.columns([1.28, 1.0], gap="medium")

    # -----------------------------------------------------------------
    # COLUMNA DERECHA (procesada primero para reflejar ediciones al instante en el visor)
    # -----------------------------------------------------------------
    with col_ctrl:
        st.markdown("#### 2. Panel de Calibración (scroll independiente)")

        with _contenedor_scroll(alto_px=575, border=True):
            tab_pts, tab_prueba = st.tabs(["📋 Puntos y Diagnóstico", "🎯 Comprobación y Desfases"])

            # --- TAB 1: TABLA DE PUNTOS + DIAGNÓSTICO ---
            with tab_pts:
                pts_actuales = st.session_state["cal_puntos"]
                diag_prev = cal_mesa.calcular_homografia_y_diagnostico(pts_actuales)
                errores_por_fila = {}
                if diag_prev["ok"]:
                    for d in diag_prev["detalle_puntos"]:
                        errores_por_fila[d["nro"]] = d["error_mm"]

                filas_editor_in = []
                for idx, p in enumerate(pts_actuales):
                    filas_editor_in.append({
                        "Nro.": idx,
                        "Ref.": p.get("referencia", "Centro frontal" if idx == 0 else f"Punto {idx}"),
                        "U (px)": float(p["u"]),
                        "V (px)": float(p["v"]),
                        "X (mm)": float(p["x_frente"]),
                        "Y (mm)": float(p["y_frente"]),
                        "Err (mm)": errores_por_fila.get(idx),
                    })

                editor_ver = st.session_state.get("cal_editor_ver", 0)
                filas_editadas = _ancho_completo(
                    st.data_editor,
                    filas_editor_in,
                    key=f"cal_tabla_{editor_ver}",
                    num_rows="dynamic",
                    hide_index=True,
                    height=350,
                    column_config={
                        "Nro.": st.column_config.NumberColumn("Nro.", disabled=True, width="small", format="%d"),
                        "Ref.": st.column_config.TextColumn("Ref.", width="small"),
                        "U (px)": st.column_config.NumberColumn("U (px)", format="%.1f", step=1.0, width="small"),
                        "V (px)": st.column_config.NumberColumn("V (px)", format="%.1f", step=1.0, width="small"),
                        "X (mm)": st.column_config.NumberColumn("X (mm)", format="%.1f", step=1.0, width="small"),
                        "Y (mm)": st.column_config.NumberColumn("Y (mm)", format="%.1f", step=1.0, width="small"),
                        "Err (mm)": st.column_config.NumberColumn("Err (mm)", disabled=True, format="%.2f", width="small"),
                    },
                )

                puntos_sync = _extraer_puntos_desde_editor(filas_editadas)
                st.session_state["cal_puntos"] = puntos_sync
                diag = cal_mesa.calcular_homografia_y_diagnostico(puntos_sync)

                # Diagnóstico compacto debajo de la tabla
                st.markdown("**📊 Diagnóstico de la Homografía Planar (cámara ↔ mesa)**")
                if diag["ok"]:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Puntos", f"{len(diag['detalle_puntos'])}")
                    m2.metric("Error RMS", f"{diag['error_rms_mm']:.2f} mm")
                    m3.metric("Error máx.", f"{diag['error_max_mm']:.2f} mm")
                    st.caption(
                        "ℹ️ El error mide la coherencia geométrica entre tus píxeles [U, V] y tus medidas [X, Y] "
                        "desde el frente [0, 0]. Es independiente de los desfases y aplica por igual a Niryo y Dobot."
                    )
                    if diag["puntos_con_alerta"]:
                        lista_al = ", ".join(
                            f"#{d['nro']} ({d['referencia']}: {d['error_mm']:.2f} mm)"
                            for d in diag["detalle_puntos"] if d["alerta"]
                        )
                        st.warning(
                            f"Puntos con error > {cal_mesa.UMBRAL_ERROR_ALERTA_MM:.0f} mm: {lista_al}. "
                            f"Revisa si hay algún signo o coordenada X/Y invertida.",
                            icon="⚠️",
                        )
                    else:
                        st.success(
                            f"Todos los puntos tienen error de reproyección ≤ {cal_mesa.UMBRAL_ERROR_ALERTA_MM:.0f} mm.",
                            icon="✅",
                        )
                else:
                    st.error(diag["error_msg"], icon="⛔")

            # --- TAB 2: COMPROBACIÓN EN VIVO + DESFASES POR ROBOT ---
            with tab_prueba:
                st.markdown("**🎯 Comprobación en vivo de un píxel [U, V]**")
                cp_u, cp_v = st.columns(2)
                with cp_u:
                    u_prueba = st.number_input(
                        "U prueba (px)", value=float(st.session_state.get("cal_prueba_u", 0.0)),
                        step=1.0, format="%.1f", key="in_cal_prueba_u",
                    )
                with cp_v:
                    v_prueba = st.number_input(
                        "V prueba (px)", value=float(st.session_state.get("cal_prueba_v", 0.0)),
                        step=1.0, format="%.1f", key="in_cal_prueba_v",
                    )
                st.session_state["cal_prueba_u"] = u_prueba
                st.session_state["cal_prueba_v"] = v_prueba

                # Desfases por robot (se leen antes de evaluar para actualización inmediata)
                st.divider()
                st.markdown("**🤖 Desfases independientes por robot (desde frente [0, 0] a centro base)**")
                col_dn, col_dd = st.columns(2)
                with col_dn:
                    st.caption("Niryo ONE (6 DOF)")
                    dx_niryo = st.number_input(
                        "DESFASE_X Niryo (mm)", value=float(st.session_state["cal_dx_niryo"]),
                        step=1.0, format="%.2f", key="in_dx_niryo",
                    )
                    dy_niryo = st.number_input(
                        "DESFASE_Y Niryo (mm)", value=float(st.session_state["cal_dy_niryo"]),
                        step=1.0, format="%.2f", key="in_dy_niryo",
                    )
                with col_dd:
                    st.caption("Dobot Magician (4 DOF)")
                    dx_dobot = st.number_input(
                        "DESFASE_X Dobot (mm)", value=float(st.session_state["cal_dx_dobot"]),
                        step=1.0, format="%.2f", key="in_dx_dobot",
                    )
                    dy_dobot = st.number_input(
                        "DESFASE_Y Dobot (mm)", value=float(st.session_state["cal_dy_dobot"]),
                        step=1.0, format="%.2f", key="in_dy_dobot",
                    )

                st.session_state["cal_dx_niryo"] = dx_niryo
                st.session_state["cal_dy_niryo"] = dy_niryo
                st.session_state["cal_dx_dobot"] = dx_dobot
                st.session_state["cal_dy_dobot"] = dy_dobot
                desfases_actuales = {
                    "Niryo": [dx_niryo, dy_niryo],
                    "Dobot": [dx_dobot, dy_dobot],
                }

                st.divider()
                if diag["ok"]:
                    ev = cal_mesa.evaluar_pixel(diag["H"], u_prueba, v_prueba, desfases_actuales)
                    r_niryo = ev["robots"]["Niryo"]
                    r_dobot = ev["robots"]["Dobot"]

                    st.markdown(
                        f"**Origen frontal `[0, 0]` (sin desfase):** "
                        f"`X = {ev['x_frente_mm']:.2f} mm`, `Y = {ev['y_frente_mm']:.2f} mm`"
                    )
                    c_res_n, c_res_d = st.columns(2)
                    with c_res_n:
                        st.markdown(
                            f"**Niryo ONE (`+{r_niryo['desfase'][0]}, +{r_niryo['desfase'][1]}`):**  \n"
                            f"`X = {r_niryo['x_mm']:.2f} mm` | `Y = {r_niryo['y_mm']:.2f} mm`  \n"
                            f"Radio: `{r_niryo['radio_mm']:.1f} mm`"
                        )
                        st.caption(("✅ " if r_niryo["en_rango"] else "⚠️ ") + r_niryo["estado_alcance"])
                    with c_res_d:
                        st.markdown(
                            f"**Dobot Magician (`+{r_dobot['desfase'][0]}, +{r_dobot['desfase'][1]}`):**  \n"
                            f"`X = {r_dobot['x_mm']:.2f} mm` | `Y = {r_dobot['y_mm']:.2f} mm`  \n"
                            f"Radio: `{r_dobot['radio_mm']:.1f} mm`"
                        )
                        st.caption(("✅ " if r_dobot["en_rango"] else "⚠️ ") + r_dobot["estado_alcance"])

                    nodo_ik = est.nodo
                    if nodo_ik is not None and nodo_ik.mod4 is not None:
                        rob_act = nodo_ik.mod4.tipo_robot
                        datos_rob = ev["robots"].get(rob_act, r_niryo)
                        if _ancho_completo(
                            st.button,
                            f"🧪 Validar alcance IK en RoboDK ({rob_act}, sin mover)",
                            key="btn_cal_validar_ik",
                        ):
                            try:
                                res_ik = nodo_ik.mod4.validar_punto(
                                    datos_rob["x_mm"], datos_rob["y_mm"], yaw_grados=0.0
                                )
                                if res_ik["ok"]:
                                    st.session_state["cal_ik_res"] = (
                                        "success",
                                        f"IK OK ({rob_act}) en X={datos_rob['x_mm']}, Y={datos_rob['y_mm']} mm "
                                        f"| Joints z_seguro (rad): {res_ik['joints_seguro_rad']}",
                                    )
                                else:
                                    st.session_state["cal_ik_res"] = (
                                        "error",
                                        f"INALCANZABLE ({rob_act}) en X={datos_rob['x_mm']}, "
                                        f"Y={datos_rob['y_mm']} mm (fallo en {res_ik['fallo_en']}).",
                                    )
                            except Exception as e_ik:
                                st.session_state["cal_ik_res"] = ("error", f"Error al validar IK: {e_ik}")
                        ik_msg = st.session_state.get("cal_ik_res")
                        if ik_msg:
                            (st.success if ik_msg[0] == "success" else st.error)(
                                ik_msg[1], icon="✅" if ik_msg[0] == "success" else "⛔"
                            )
                    else:
                        st.caption("Inicializa el nodo para habilitar además la prueba de cinemática inversa (IK).")
                else:
                    ev = None
                    st.info("Completa al menos 4 puntos válidos en la pestaña «Puntos y Diagnóstico».")

                if resolucion_img is not None:
                    guardar_res = st.checkbox(
                        f"Registrar [{resolucion_img[0]}×{resolucion_img[1]} px] como RESOLUCION_CALIBRACION "
                        f"(validación estricta en modo físico)",
                        value=bool(st.session_state.get("cal_guardar_res", True)),
                        key="chk_cal_guardar_res",
                    )
                else:
                    guardar_res = False
                st.session_state["cal_guardar_res"] = guardar_res

        # --- Botones de guardado y respaldo SIEMPRE FIJOS al pie de la columna derecha ---
        c_save, c_rest = st.columns([1.4, 1.0])
        with c_save:
            if _ancho_completo(
                st.button,
                "💾 Guardar y aplicar al Módulo 3",
                key="btn_cal_guardar",
                disabled=not diag["ok"],
            ):
                try:
                    res_guardar = resolucion_img if guardar_res and resolucion_img is not None else None
                    datos_g, diag_g = cal_mesa.guardar_datos_calibracion(
                        puntos=puntos_sync,
                        desfases_robot=desfases_actuales,
                        resolucion_calibracion=res_guardar,
                        rotacion_grados=rotacion,
                    )
                    modulo3.recargar_calibracion()
                    with est.lock:
                        est.desarmar_pendiente = True
                    res_txt = f"{res_guardar[0]}x{res_guardar[1]}" if res_guardar else "sin filtro"
                    aviso_txt = (
                        f"Calibración del Módulo 3 guardada y aplicada en caliente ({len(datos_g['puntos'])} puntos, "
                        f"RMS: {diag_g['error_rms_mm']:.2f} mm, resolución: {res_txt}). "
                        f"Robot físico desarmado por seguridad."
                    )
                    est.registrar_alerta("success", aviso_txt)
                    st.session_state["cal_msg"] = ("success", aviso_txt)
                    st.rerun()
                except Exception as e_save:
                    st.session_state["cal_msg"] = ("error", f"Error al guardar la calibración: {e_save}")
                    st.rerun()

        with c_rest:
            hay_bak = cal_mesa.existe_respaldo()
            if _ancho_completo(
                st.button,
                "↩ Restaurar anterior",
                key="btn_cal_restaurar",
                disabled=not hay_bak,
                help="Restaura calibracion_modulo3.bak.json creado antes del último guardado.",
            ):
                try:
                    cal_mesa.restaurar_respaldo()
                    modulo3.recargar_calibracion()
                    with est.lock:
                        est.desarmar_pendiente = True
                    st.session_state["cal_recarga_pendiente"] = True
                    aviso_rest = (
                        "Se restauró la calibración anterior desde el respaldo y se aplicó al Módulo 3. "
                        "Robot físico desarmado por seguridad."
                    )
                    est.registrar_alerta("warning", aviso_rest)
                    st.session_state["cal_msg_post_recarga"] = ("warning", aviso_rest)
                    st.rerun()
                except Exception as e_rest:
                    st.session_state["cal_msg"] = ("error", f"No se pudo restaurar el respaldo: {e_rest}")
                    st.rerun()

    # -----------------------------------------------------------------
    # COLUMNA IZQUIERDA: Visor Canvas interactivo (Zoom, Pan, Cursor en vivo)
    # -----------------------------------------------------------------
    with col_img:
        st.markdown("#### 3. Visor interactivo (Zoom + Navegación + Cursor en vivo)")

        if img_trabajo is None:
            st.info(
                "Selecciona una imagen arriba (explorar archivos, ruta específica o captura desde cámara) "
                "para abrir el visor interactivo."
            )
        else:
            h_nat, w_nat = img_trabajo.shape[:2]

            cm1, cm2 = st.columns([1.6, 1.0], vertical_alignment="center")
            with cm1:
                modo_clic = st.radio(
                    "Acción del clic izquierdo",
                    options=["📍 Marcar puntos", "🎯 Probar píxel"],
                    horizontal=True,
                    key="cal_modo_clic",
                )
            with cm2:
                mostrar_ejes = st.checkbox("Proyectar ejes +X / +Y (H⁻¹)", value=True, key="cal_mostrar_ejes")

            fila_objetivo_idx = None
            if modo_clic == "📍 Marcar puntos":
                opciones_dest = ["➕ Añadir como nuevo punto al final"] + [
                    f"Sobrescribir Fila #{i} ({p.get('referencia', f'Punto {i}')})"
                    for i, p in enumerate(puntos_sync)
                ]
                sel_dest = st.selectbox(
                    "Destino del próximo clic",
                    options=opciones_dest,
                    index=0,
                    key="cal_destino_clic",
                    label_visibility="collapsed",
                )
                if sel_dest != opciones_dest[0]:
                    fila_objetivo_idx = opciones_dest.index(sel_dest) - 1

            # Render del componente HTML5 Canvas (sin pérdida de zoom/pan al hacer clic)
            if _visor_calibracion_comp is not None:
                img_id, img_uri = _obtener_data_uri_cacheada(img_trabajo, rotacion)
                ejes_proj = cal_mesa.calcular_ejes_proyectados(diag, w_nat, h_nat) if mostrar_ejes else None
                H_list = diag["H"].tolist() if (diag["ok"] and diag.get("H") is not None) else None

                clic = _visor_calibracion_comp(
                    img_id=img_id,
                    img_uri=img_uri,
                    img_w=w_nat,
                    img_h=h_nat,
                    puntos=puntos_sync,
                    alertas=list(diag.get("puntos_con_alerta", [])) if diag["ok"] else [],
                    ejes=ejes_proj,
                    prueba_uv=[float(u_prueba), float(v_prueba)],
                    fila_activa=fila_objetivo_idx,
                    H=H_list,
                    modo_accion="probar" if modo_clic == "🎯 Probar píxel" else "marcar",
                    canvas_h=455 if modo_clic == "📍 Marcar puntos" else 495,
                    key="visor_calibracion_canvas",
                    default=None,
                )

                if isinstance(clic, dict) and "click_id" in clic:
                    if clic["click_id"] != st.session_state.get("cal_ultimo_click_id"):
                        st.session_state["cal_ultimo_click_id"] = clic["click_id"]
                        u_nat = max(0, min(w_nat - 1, int(clic["u"])))
                        v_nat = max(0, min(h_nat - 1, int(clic["v"])))

                        if modo_clic == "📍 Marcar puntos":
                            _guardar_undo_cal()
                            if fila_objetivo_idx is not None and 0 <= fila_objetivo_idx < len(st.session_state["cal_puntos"]):
                                st.session_state["cal_puntos"][fila_objetivo_idx]["u"] = float(u_nat)
                                st.session_state["cal_puntos"][fila_objetivo_idx]["v"] = float(v_nat)
                                st.session_state["cal_msg"] = (
                                    "info",
                                    f"Fila #{fila_objetivo_idx} actualizada con píxel nativo [{u_nat}, {v_nat}].",
                                )
                            else:
                                nuevo_idx = len(st.session_state["cal_puntos"])
                                st.session_state["cal_puntos"].append({
                                    "referencia": "Centro frontal" if nuevo_idx == 0 else f"Punto {nuevo_idx}",
                                    "u": float(u_nat),
                                    "v": float(v_nat),
                                    "x_frente": 0.0,
                                    "y_frente": 0.0,
                                })
                                st.session_state["cal_msg"] = (
                                    "info",
                                    f"Punto #{nuevo_idx} añadido en [{u_nat}, {v_nat}]. "
                                    f"Ingresa sus medidas físicas X e Y (mm) en la tabla derecha.",
                                )
                            st.session_state["cal_editor_ver"] = st.session_state.get("cal_editor_ver", 0) + 1
                        else:
                            st.session_state["cal_prueba_pendiente"] = (float(u_nat), float(v_nat))
                            st.session_state["cal_ik_res"] = None
                            st.session_state["cal_msg"] = (
                                "info",
                                f"Píxel de prueba seleccionado: [{u_nat}, {v_nat}] (resolución nativa {w_nat}×{h_nat}).",
                            )
                        st.rerun()
            else:
                img_anotada = cal_mesa.dibujar_escena_calibracion(
                    img_trabajo,
                    puntos=puntos_sync,
                    diagnostico=diag,
                    punto_prueba_uv=(u_prueba, v_prueba),
                    mostrar_ejes=mostrar_ejes,
                    fila_activa=fila_objetivo_idx,
                )
                _ancho_completo(st.image, img_anotada, caption=f"Vista previa ({w_nat}×{h_nat} px)")

            # Banda compacta de resultado en vivo (visible siempre debajo del visor, incluso estando en Tab 1)
            if ev is not None:
                rn = ev["robots"]["Niryo"]
                rd = ev["robots"]["Dobot"]
                st.markdown(
                    f"""
                    <div class="cal-live-strip">
                        🎯 <b>Prueba</b> <code>[{ev['u']:.0f}, {ev['v']:.0f}]</code> &nbsp;|&nbsp;
                        <b>Frente [0,0]:</b> <code>({ev['x_frente_mm']:.1f}, {ev['y_frente_mm']:.1f}) mm</code> &nbsp;|&nbsp;
                        <b>Niryo:</b> <code>({rn['x_mm']:.1f}, {rn['y_mm']:.1f}) mm</code> &nbsp;|&nbsp;
                        <b>Dobot:</b> <code>({rd['x_mm']:.1f}, {rd['y_mm']:.1f}) mm</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Controles rápidos debajo del visor
            b1, b2, b3 = st.columns(3)
            with b1:
                if _ancho_completo(
                    st.button, "↩ Deshacer clic", key="btn_cal_undo",
                    disabled=not bool(st.session_state.get("cal_undo")),
                ):
                    st.session_state["cal_puntos"] = st.session_state["cal_undo"].pop()
                    st.session_state["cal_editor_ver"] = st.session_state.get("cal_editor_ver", 0) + 1
                    st.session_state["cal_msg"] = ("info", "Último cambio deshecho.")
                    st.rerun()
            with b2:
                if _ancho_completo(st.button, "🧹 Vaciar tabla", key="btn_cal_vaciar"):
                    _guardar_undo_cal()
                    st.session_state["cal_puntos"] = []
                    st.session_state["cal_editor_ver"] = st.session_state.get("cal_editor_ver", 0) + 1
                    st.session_state["cal_msg"] = (
                        "info",
                        "Tabla vaciada. Haz clic en la imagen (comenzando por el centro frontal [0, 0]) para añadir puntos.",
                    )
                    st.rerun()
            with b3:
                if _ancho_completo(st.button, "🔄 Recargar vigente", key="btn_cal_recargar"):
                    st.session_state["cal_recarga_pendiente"] = True
                    st.session_state["cal_msg_post_recarga"] = (
                        "info",
                        "Valores recargados desde la calibración activa del Módulo 3.",
                    )
                    st.rerun()


# =====================================================================
# INTERFAZ PRINCIPAL
# =====================================================================
if "vista_actual" not in st.session_state:
    st.session_state["vista_actual"] = "operacion"

# Tras una ejecución o cambio de calibración el armado se anula. Se hace ANTES de crear el widget.
if est.desarmar_pendiente:
    st.session_state["armado"] = False
    est.desarmar_pendiente = False

ejecutando_inicio = est.ejecutando   # una sola lectura para toda la pasada (evita estados inconsistentes)
bloqueado = ejecutando_inicio        # mientras corre el robot, la configuración queda bloqueada

# Si hay una ejecución activa, forzar regreso a la vista de operación para supervisar el robot
if ejecutando_inicio and st.session_state["vista_actual"] != "operacion":
    st.session_state["vista_actual"] = "operacion"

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
    cfg_act = est.config_actual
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

    if st.session_state["vista_actual"] == "operacion":
        if _ancho_completo(st.button, "📐 Calibrar mesa de trabajo", disabled=bloqueado, key="btn_ir_calibracion"):
            st.session_state["cal_recarga_pendiente"] = True
            st.session_state["vista_actual"] = "calibracion"
            st.rerun()
    else:
        if _ancho_completo(st.button, "⬅️ Volver a Operación", disabled=bloqueado, key="btn_volver_operacion_sb"):
            st.session_state["vista_actual"] = "operacion"
            st.rerun()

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

    en_calibracion = st.session_state["vista_actual"] == "calibracion"
    puede_ejecutar = (
        nodo_activo and not pendiente and not bloqueado and not en_calibracion and (armado or not requiere_armado)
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
        st.button, etiqueta_solo_m1, disabled=bloqueado or not nodo_activo or pendiente or en_calibracion
    )

# ---------------------------------------------------------------------
# ACCIONES DE LOS BOTONES DE OPERACIÓN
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
            st.rerun()


# ---------------------------------------------------------------------
# ZONA DERECHA: Vista de Calibración O Vista de Operación Principal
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


if st.session_state["vista_actual"] == "calibracion":
    panel_calibracion(url_ip_cam)
else:
    st.fragment(panel_principal, run_every=1.0 if ejecutando_inicio else None)(ejecutando_inicio)
