import io
import os
import uuid
import json
import contextlib
import cv2
import numpy as np
import streamlit as st

# Importación compatible con communicationNode.py o communicationNode_2.py
try:
    from communicationNode import CommunicationNode
except ImportError:
    from communicationNode_2 import CommunicationNode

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


tema_actual = obtener_tema_actual()

if tema_actual == "dark":
    # Modo oscuro: fondo gris claro para el menú lateral
    SIDEBAR_BG = "#D1D5DB"
    SIDEBAR_BORDER = "#9CA3AF"
    COLAB_BG = "#E5E7EB"
    COLAB_BORDER = "#6B7280"
    COLAB_TEXT = "#111827"
    COLAB_HOVER = "#F3F4F6"
else:
    # Modo claro: fondo amarillo suave original del boceto
    SIDEBAR_BG = "#FFF9DB"
    SIDEBAR_BORDER = "#E6D89C"
    COLAB_BG = "#FDE68A"
    COLAB_BORDER = "#D97706"
    COLAB_TEXT = "#92400E"
    COLAB_HOVER = "#FCD34D"

st.markdown(
    f"""
    <style>
    /* Panel izquierdo adaptable: amarillo suave en modo claro, gris claro en modo oscuro */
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

    /* Botones secundarios: respetar el color de fuente nativo del botón (blanco en oscuro, oscuro en claro) */
    [data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] p {{
        color: inherit !important;
    }}

    /* Botón primario (rojo): texto siempre blanco en ambos modos */
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {{
        color: #FFFFFF !important;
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

    /* Contenedor de Orden Transcrita (Rosado suave con texto oscuro legible) */
    .bloque-orden {{
        background-color: #FDE2E4;
        border: 2px solid #F5B7B1;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        min-height: 95px;
    }}
    .bloque-orden h4 {{
        margin-top: 0;
        margin-bottom: 6px;
        color: #5C1A1B !important;
    }}
    .texto-orden {{
        font-size: 1.15rem;
        font-weight: 500;
        color: #1F2937 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# ESTADO DE SESIÓN Y GESTIÓN DE INSTANCIA DEL NODO
# =====================================================================
def inicializar_estado():
    defaults = {
        "nodo": None,
        "config_actual": None,
        "imagen_mostrar": None,
        "caption_imagen": "Esperando captura de escena...",
        "orden_transcrita": "Sin orden capturada todavía.",
        "plan_mm": None,
        "alerta_tipo": "info",  # "info", "success", "warning", "error"
        "alerta_mensaje": "Sistema listo. Configura los parámetros en el menú izquierdo e inicia el nodo.",
        "historial_alertas": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def registrar_alerta(tipo: str, mensaje: str):
    st.session_state["alerta_tipo"] = tipo
    st.session_state["alerta_mensaje"] = mensaje
    st.session_state["historial_alertas"].insert(0, f"[{tipo.upper()}] {mensaje}")
    st.session_state["historial_alertas"] = st.session_state["historial_alertas"][:15]


def dibujar_puntos_vlm(ruta_imagen: str, plan: dict):
    """Dibuja sobre la imagen original los puntos origen_uv (verde) y destino_uv (rojo)."""
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        return None

    for st_item in plan.get("plan_subtareas", []):
        paso = st_item.get("paso", "")
        orig = st_item.get("origen_uv")
        dest = st_item.get("destino_uv")

        if isinstance(orig, list) and len(orig) == 2:
            pt_o = (int(orig[0]), int(orig[1]))
            cv2.circle(img_bgr, pt_o, 8, (0, 200, 0), -1)
            cv2.putText(
                img_bgr,
                f"P{paso} Origen",
                (pt_o[0] + 10, pt_o[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 180, 0),
                2,
            )

        if isinstance(dest, list) and len(dest) == 2:
            pt_d = (int(dest[0]), int(dest[1]))
            cv2.circle(img_bgr, pt_d, 8, (0, 0, 230), -1)
            cv2.putText(
                img_bgr,
                f"P{paso} Destino",
                (pt_d[0] + 10, pt_d[1] + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 230),
                2,
            )

        if (
            isinstance(orig, list)
            and len(orig) == 2
            and isinstance(dest, list)
            and len(dest) == 2
        ):
            cv2.arrowedLine(
                img_bgr,
                (int(orig[0]), int(orig[1])),
                (int(dest[0]), int(dest[1])),
                (255, 165, 0),
                2,
                tipLength=0.04,
            )

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def iniciar_o_recargar_nodo(url_colab, modo_camara, url_ip_cam, modo_simulacion, tipo_robot, ip_robot):
    """
    Instancia CommunicationNode evitando bloqueos por input() y atrapando
    tanto Exception como SystemExit (sys.exit(1) de modulo4_control.py).
    """
    buf_salida = io.StringIO()
    try:
        modo_init = "test" if modo_camara == "ip" else modo_camara
        with contextlib.redirect_stdout(buf_salida), contextlib.redirect_stderr(buf_salida):
            nodo = CommunicationNode(
                url_colab=url_colab,
                modo_camara=modo_init,
                modo_simulacion=modo_simulacion,
                tipo_robot=tipo_robot,
                ip_robot=ip_robot,
            )
            if modo_camara == "ip":
                ip_limpia = url_ip_cam.strip()
                if ip_limpia and not ip_limpia.startswith("http://"):
                    ip_limpia = f"http://{ip_limpia}"
                nodo.mod1.modo_camara = "ip"
                nodo.mod1.url_ip = f"{ip_limpia}/video"

        st.session_state["nodo"] = nodo
        st.session_state["config_actual"] = {
            "url_colab": url_colab,
            "modo_camara": modo_camara,
            "modo_simulacion": modo_simulacion,
            "tipo_robot": tipo_robot,
            "ip_robot": ip_robot,
        }
        registrar_alerta(
            "success",
            f"CommunicationNode inicializado correctamente (Robot: {tipo_robot}, Cámara: {modo_camara}).",
        )
    except SystemExit as se:
        salida_consola = buf_salida.getvalue().strip()
        lineas = [ln.strip() for ln in salida_consola.splitlines() if ln.strip()]
        ultimo_msg = lineas[-1] if lineas else f"Proceso terminado con código {se.code}."
        detalle = (
            f"Inicialización interrumpida: {ultimo_msg} "
            f"(Verifica que RoboDK esté abierto antes de iniciar el nodo)."
        )
        st.session_state["nodo"] = None
        registrar_alerta("error", detalle)
    except Exception as e:
        st.session_state["nodo"] = None
        registrar_alerta("error", f"Error al inicializar CommunicationNode: {e}")


# =====================================================================
# INTERFAZ PRINCIPAL
# =====================================================================
inicializar_estado()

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
        value=os.environ.get("COLAB_URL", "http://100.72.106.122:8000"),
        help="Pega aquí la IP privada que imprime la Celda 5/9 de Google Colab.",
    )

    st.subheader("2. Captura (Módulo 1)")
    modo_camara = st.selectbox("Modo de Cámara", options=["test", "usb", "ip"], index=0)
    url_ip_cam = ""
    if modo_camara == "ip":
        url_ip_cam = st.text_input("IP Webcam (ej. 192.168.1.15:8080)", value="192.168.1.15:8080")
    duracion_audio = st.slider("Duración de grabación de voz (s)", min_value=3, max_value=15, value=10)

    st.subheader("3. Robot (Módulo 4)")
    modo_simulacion = st.toggle("Modo Simulación (RoboDK UI)", value=True)
    tipo_robot = st.selectbox("Tipo de Robot", options=["Niryo", "Dobot"], index=0)
    ip_robot = st.text_input("IP / Puerto del Robot Físico", value="192.168.0.100", disabled=modo_simulacion)

    st.divider()
    st.subheader("🛠️ Herramientas")

    if st.button("🔌 Inicializar / Aplicar Cambios", use_container_width=True):
        with st.spinner("Cargando Whisper y conectando con RoboDK..."):
            iniciar_o_recargar_nodo(
                url_colab, modo_camara, url_ip_cam, modo_simulacion, tipo_robot, ip_robot
            )

    if st.button("📡 Verificar Conexión Colab (/health)", use_container_width=True):
        if st.session_state["nodo"] is None:
            registrar_alerta("warning", "Primero presiona 'Inicializar / Aplicar Cambios'.")
        else:
            st.session_state["nodo"].url_colab = url_colab.rstrip("/")
            ok = st.session_state["nodo"].verificar_estado_modulo2()
            if ok:
                registrar_alerta("success", f"Módulo 2 (Colab) en línea y respondiendo en {url_colab}.")
            else:
                registrar_alerta(
                    "error",
                    f"No se pudo contactar al Módulo 2 en {url_colab}. Verifica Tailscale y la Celda 9.",
                )

    st.divider()
    ejecutar_btn = st.button("▶️ EJECUTAR CICLO COMPLETO", type="primary", use_container_width=True)
    solo_captura_btn = st.button("📷 Solo Capturar y Transcribir (M1)", use_container_width=True)
    mostrar_overlay = st.checkbox("Mostrar puntos VLM sobre la imagen", value=True)


# ---------------------------------------------------------------------
# LÓGICA DE EJECUCIÓN POR ETAPAS (ACTUALIZACIÓN PROGRESIVA DEL HMI)
# ---------------------------------------------------------------------
if solo_captura_btn:
    if st.session_state["nodo"] is None:
        registrar_alerta("warning", "Inicializa primero el CommunicationNode desde el menú izquierdo.")
    else:
        try:
            id_tx = str(uuid.uuid4())
            with st.spinner("Capturando audio/imagen y transcribiendo con Whisper..."):
                sobre_1_2 = st.session_state["nodo"].recolectar_desde_modulo1(
                    id_tx, duracion_audio=duracion_audio
                )
            ruta_img = sobre_1_2.payload["ruta_imagen"]
            res = sobre_1_2.payload["resolucion_nativa"]
            img_rgb = cv2.cvtColor(cv2.imread(ruta_img), cv2.COLOR_BGR2RGB)
            st.session_state["imagen_mostrar"] = img_rgb
            st.session_state["caption_imagen"] = f"Escena capturada ({res[0]}x{res[1]} px) | TX: {id_tx[:8]}"
            st.session_state["orden_transcrita"] = sobre_1_2.payload["instruccion"]
            registrar_alerta(
                "success",
                f"Captura local exitosa (TX: {id_tx[:8]}). Latencia Whisper: {sobre_1_2.payload['latencia_whisper_s']} s.",
            )
        except Exception as e:
            registrar_alerta("error", f"Fallo en Módulo 1: {e}")

if ejecutar_btn:
    if st.session_state["nodo"] is None:
        registrar_alerta("warning", "Inicializa primero el CommunicationNode desde el menú izquierdo.")
    else:
        nodo = st.session_state["nodo"]
        nodo.url_colab = url_colab.rstrip("/")
        id_tx = str(uuid.uuid4())
        try:
            with st.spinner("1/4 Capturando escena y transcribiendo orden (Módulo 1)..."):
                sobre_1_2 = nodo.recolectar_desde_modulo1(id_tx, duracion_audio=duracion_audio)

            ruta_img = sobre_1_2.payload["ruta_imagen"]
            res = sobre_1_2.payload["resolucion_nativa"]
            st.session_state["orden_transcrita"] = sobre_1_2.payload["instruccion"]
            st.session_state["imagen_mostrar"] = cv2.cvtColor(cv2.imread(ruta_img), cv2.COLOR_BGR2RGB)
            st.session_state["caption_imagen"] = f"Escena capturada ({res[0]}x{res[1]} px) | TX: {id_tx[:8]}"

            with st.spinner("2/4 Enviando a Qwen2.5-VL en Colab vía Tailscale (Módulo 2)..."):
                sobre_2_3 = nodo.transmitir_m1_a_m2(sobre_1_2)

            if mostrar_overlay:
                img_anotada = dibujar_puntos_vlm(ruta_img, sobre_2_3.payload)
                if img_anotada is not None:
                    st.session_state["imagen_mostrar"] = img_anotada
                    st.session_state["caption_imagen"] = (
                        f"Escena con puntos VLM ({res[0]}x{res[1]} px) | TX: {id_tx[:8]}"
                    )

            with st.spinner("3/4 Convirtiendo píxeles [u, v] a milímetros [X, Y] (Módulo 3)..."):
                sobre_3_4 = nodo.transmitir_m2_a_m3(sobre_2_3)
            st.session_state["plan_mm"] = sobre_3_4.payload

            with st.spinner("4/4 Ejecutando trayectorias en el robot (Módulo 4)..."):
                exito = nodo.transmitir_m3_a_m4(sobre_3_4)

            if exito:
                registrar_alerta("success", f"Ciclo completo ejecutado con éxito (TX: {id_tx[:8]}).")
            else:
                registrar_alerta(
                    "error",
                    f"Secuencia abortada en Módulo 4 (TX: {id_tx[:8]}): coordenada fuera de alcance.",
                )

        except Exception as e:
            registrar_alerta("error", f"Error en transacción {id_tx[:8]}: {e}")


# ---------------------------------------------------------------------
# ZONA SUPERIOR DERECHA: Imagen Capturada
# ---------------------------------------------------------------------
with st.container(border=True):
    st.subheader("📷 Imagen Capturada")
    if st.session_state["imagen_mostrar"] is not None:
        st.image(
            st.session_state["imagen_mostrar"],
            caption=st.session_state["caption_imagen"],
            use_container_width=True,
        )
    else:
        st.info(
            "Aún no se ha capturado ninguna imagen. Presiona 'Ejecutar Ciclo Completo' o 'Solo Capturar y Transcribir'."
        )

# ---------------------------------------------------------------------
# ZONA MEDIA DERECHA (ROSADO): "Orden Transcrita"
# ---------------------------------------------------------------------
st.markdown(
    f"""
    <div class="bloque-orden">
        <h4>🎤 "Orden Transcrita"</h4>
        <div class="texto-orden">{st.session_state["orden_transcrita"]}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state["plan_mm"] is not None:
    with st.expander("📐 Ver detalles del plan generado (JSON + Coordenadas en mm)"):
        st.json(st.session_state["plan_mm"])

# ---------------------------------------------------------------------
# ZONA INFERIOR: Alertas y Errores
# ---------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**🚨 Alertas y Errores**")

    tipo = st.session_state["alerta_tipo"]
    msg = st.session_state["alerta_mensaje"]
    if tipo == "success":
        st.success(msg)
    elif tipo == "warning":
        st.warning(msg)
    elif tipo == "error":
        st.error(msg)
    else:
        st.info(msg)

    if st.session_state["historial_alertas"]:
        with st.expander("Ver historial de eventos"):
            for item in st.session_state["historial_alertas"]:
                st.text(item)
