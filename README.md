# Control de robots articulados mediante lenguaje natural y visión utilizando un modelo de visión-lenguaje (VLM)

Sistema modular de **Traductor Cognitivo Multimodal** que permite controlar manipuladores robóticos articulados (**Niryo ONE — 6 GDL** y **Dobot Magician — 4 GDL**) mediante comandos de voz o texto en español e imágenes cenitales del espacio de trabajo.

El proyecto desacopla la percepción semántica de la cinemática del robot: un **Modelo de Visión-Lenguaje (VLM)** en la nube interpreta la escena y la intención del usuario, un **planificador determinista** valida la lógica y evita colisiones, una **homografía planar** convierte píxeles a milímetros y **RoboDK** resuelve la cinemática inversa de forma agnóstica al hardware.

> **Modelo VLM principal recomendado:** `Qwen/Qwen3-VL-4B-Instruct` (precisión nativa `bfloat16`, consumo pico de **9,13 GB de VRAM** en GPU Tesla T4, **100 %** de validez estructural y anclaje visual en el benchmark de 30 casos).

---

## 1. Arquitectura y Flujo de Datos

Ningún módulo funcional se comunica directamente con otro. Toda transferencia de datos pasa por el nodo orquestador (`communicationNode.py`, patrón *Mediador*) dentro de sobres tipados (`SobreComunicacion` con UUID v4) validados contra una tabla estricta de rutas permitidas (`RUTAS_PERMITIDAS`).

```mermaid
flowchart LR
    U[Voz / Texto + Imagen RGB] --> M1[Módulo 1<br/>Captura Local<br/>Faster-Whisper + OpenCV]
    M1 -->|Paquete Multimodal| ORQ((CommunicationNode<br/>Orquestador))
    HMI[HMI Streamlit<br/>Operación y Calibración] <--> ORQ
    ORQ -->|HTTP POST /inferir<br/>VPN Tailscale| M2[Módulo 2 - Colab GPU<br/>Qwen3-VL-4B +<br/>Planificador v1.1]
    M2 -->|JSON Universal u,v| ORQ
    ORQ -->|Plan en píxeles| M3[Módulo 3<br/>Homografía Planar<br/>OpenCV DLT]
    M3 -->|Plan métrico X,Y mm| ORQ
    ORQ -->|Validación SolveIK +<br/>MoveJ / MoveL| M4[Módulo 4<br/>RoboDK / PyNiryo<br/>Niryo 6GDL · Dobot 4GDL]
```

<p align="center">
  <img src="docs/img/arquitectura_general.jpeg" alt="Arquitectura modular general del sistema" width="100%">
</p>


### Contrato de datos entre etapas

| Transición | Tipo de mensaje | Entrada principal | Salida generada |
| :--- | :--- | :--- | :--- |
| **Módulo 1 → Módulo 2** | `CAPTURA_AUDIO_IMAGEN` | Audio WAV (44,1 kHz) o texto manual + fotograma RGB nativo | Imagen binaria + instrucción textual (`POST /inferir`) |
| **Módulo 2 → Módulo 3** | `PLAN_PIXELES_UV` | Respuesta JSON compacta del VLM (`0–1000`) | `plan_subtareas` validado con `origen_uv` y `destino_uv` en resolución nativa |
| **Módulo 3 → Módulo 4** | `PLAN_METRICO_MM` | Coordenadas `[u, v]` + perfil de robot activo | `plan_subtareas` enriquecido con `origen_robot_mm` y `destino_robot_mm` (`[X, Y]`) |
| **Módulo 4 → Actuador** | Primitivas RoboDK | Poses objetivo `(X, Y, Z, yaw)` | Verificación `SolveIK` + secuencia `MoveJ` / `MoveL` / Gripper / `Home` |

---

## 2. Descripción por Módulos

### Módulo 1 — Captura Multimodal Local (`modulo1_captura.py`)
* **Visión:** Adquiere fotogramas RGB en resolución nativa (sin reescalado previo) desde cámara USB, transmisión de cámara IP o imágenes estáticas de prueba (`test`).
* **Voz (100 % local / offline):** Graba audio monoaural a 44,1 kHz (`sounddevice` + `scipy`) y lo transcribe en CPU con **Faster-Whisper** (`small`, 244 M, cuantización `INT8` sobre CTranslate2, `beam_size=5`, idioma `es`). También admite modo `base` para menor latencia (< 1 s) y un **modo de orden manual por texto** que omite el micrófono y Whisper.

### Módulo 2 — Traductor Cognitivo VLM y Planificador Determinista (`NotebooksColab/`)
* **Servidor en la nube (Google Colab GPU):** Despliega `Qwen/Qwen3-VL-4B-Instruct` en precisión nativa `bfloat16` con atención SDPA sobre FastAPI + Uvicorn (puerto `8000`), protegido contra concurrencia con `threading.Lock` y expuesto únicamente por red privada **Tailscale VPN** (WireGuard).
* **Desacople percepción/planificación:** La imagen se preescala a `896×672` px (múltiplo de 32). El VLM emite únicamente un JSON minificado de una línea (`do_sample=False`, máx. 384 tokens, coordenadas `0–1000`). Luego, el **planificador determinista v1.1** en Python desnormaliza a la resolución nativa, verifica ocupación de la mesa, exige una separación mínima del 10 % alrededor de pivotes (`DIST_MIN_PIVOTE_REL = 0.10`) y genera 1 paso para traslados (`mover`) o 3 pasos seguros para intercambios (`intercambiar`).
* **Notebooks incluidos:**
  * `Modulo2NotebookColab_Qwen3VL_4B_Homologado.ipynb` *(Recomendado — modelo oficial)*
  * `Modulo2NotebookColab_Qwen25VL_3B_Homologado.ipynb` *(Referencia comparativa)*
  * `Modulo2NotebookColab_InternVL35_4B_Homologado.ipynb` *(Referencia comparativa)*

### Módulo 3 — Transformación Geométrica 2D-3D (`modulo3.py`, `calibracion_mesa.py`, `visor_calibracion/`)
* Proyecta coordenadas de píxeles `[u, v]` a coordenadas métricas `[X, Y]` (mm) sobre un plano de trabajo a cota `Z` constante mediante **homografía planar DLT** (`cv2.findHomography`).
* Utiliza 9 puntos coplanares guardados en `calibracion_modulo3.json` (error RMS de ajuste: **1,04 mm**; validación *Hold-out*: **2,02 mm**) con recarga en caliente (`threading.RLock`), respaldo automático (`.bak.json`) y desfases independientes por robot:
  * **Niryo ONE:** `ΔX = 135,0 mm`, `ΔY = 15,0 mm`
  * **Dobot Magician:** `ΔX = 115,0 mm`, `ΔY = 0,0 mm`

### Módulo 4 — Adaptador Cinemático y Simulación (`modulo4_control.py`)
* Resuelve cinemática inversa y trayectorias mediante la API de Python de **RoboDK** (`robolink`, `robomath`), prevalidando todos los orígenes y destinos con `SolveIK` tanto en `Z_seguro` como en `Z_mesa` antes de autorizar cualquier movimiento.
* **Niryo ONE (6 GDL):** Estación `VLM-RobotControl_Niryo.rdk` (`Z_seguro = 250 mm`, `Z_mesa = 30 mm`). Soporta simulación y una rama opcional de ejecución física vía `pyniryo` (TCP puerto `40001`, RoboDK `-NOUI`).
* **Dobot Magician (4 GDL):** Estación `VLM-RobotControl_Dobot.rdk` (`Z_seguro = 120 mm`, `Z_mesa = 25 mm`, verificación explícita de `JointLimits`). Habilitado exclusivamente en simulación.

### Orquestador e Interfaz HMI (`communicationNode.py`, `hmi_app.py`)
* **HMI en Streamlit** con dos vistas: **Operación** (selección de cámara, voz/texto, robot, modo ensayo sin movimiento, métricas de latencia e historial de alarmas con reconocimiento) y **Calibración** (visor interactivo en HTML5 Canvas con zoom/pan, lectura en vivo `[u, v] → [X, Y]`, diagnóstico RMS y aplicación en caliente).
* Incluye un **botón de paro cooperativo por software** (detiene la secuencia antes de la siguiente primitiva; *no sustituye un paro de emergencia físico ISO 13850*).

<p align="center">
  <img src="docs/img/hmi_operacion.png" alt="Interfaz HMI — Vista de Operación" width="100%">
  <br>
  <em>Vista de Operación de la HMI en Streamlit.</em>
</p>

<p align="center">
  <img src="docs/img/hmi_calibracion.jpg" alt="Interfaz HMI — Vista de Calibración Interactiva" width="100%">
  <br>
  <em>Vista de Calibración Interactiva con homografía planar.</em>
</p>

---

## 3. Estructura del Repositorio

Los scripts se ejecutan directamente desde el árbol de fuentes (`src/traductor_cognitivo/traductor_cognitivo/`):

```text
traductor-cognitivo-vlm/
├── docs/img/                                # Diagramas, capturas de HMI y gráficas de resultados
├── README.md
├── requirements.txt                         # Dependencias Python multiplataforma (Ubuntu / Windows)
├── iniciar_hmi.sh                           # Lanzador rápido de la HMI para Ubuntu/Linux
└── src/
    └── traductor_cognitivo/
        ├── package.xml                      # Metadatos del paquete ROS 2 (ament_python)
        ├── setup.py
        └── traductor_cognitivo/
            ├── __init__.py
            ├── hmi_app.py                   # Interfaz gráfica Streamlit (Operación y Calibración)
            ├── communicationNode.py         # Orquestador central (Mediador) y modo consola
            ├── modulo1_captura.py           # Adquisición de cámara y transcripción Faster-Whisper
            ├── modulo3.py                   # Transformación [u,v] -> [X,Y] mm por homografía
            ├── calibracion_mesa.py          # Lógica matemática y persistencia de calibración
            ├── calibracion_modulo3.json     # Puntos de calibración y desfases Niryo/Dobot
            ├── modulo4_control.py           # Adaptador cinemático RoboDK y soporte PyNiryo
            ├── registrador_experimentos.py  # Suite de evaluación experimental (SQLite + CSV)
            ├── calificar_anclaje.py         # Utilidad visual para auditar anclaje del VLM
            ├── VLM-RobotControl_Niryo.rdk   # Estación RoboDK para Niryo ONE (6 GDL)
            ├── VLM-RobotControl_Dobot.rdk   # Estación RoboDK para Dobot Magician (4 GDL)
            ├── visor_calibracion/           # Componente HTML5 Canvas para calibración interactiva
            ├── NotebooksColab/              # Cuadernos homologados del Módulo 2 (Colab GPU)
            ├── Images/                      # 5 escenarios oficiales (Escenario1.jpeg a Escenario5.jpeg)
            └── registro_experimentos/
                ├── catalogo_pruebas.csv     # Catálogo oficial de los 30 casos de prueba
                └── exportaciones/           # Tablas CSV consolidadas de resultados experimentales
```

---

## 4. Requisitos Previos

Antes de instalar el entorno local, asegúrate de contar con:

* **Python 3.10 – 3.12** (probado en Python 3.12 en Ubuntu 24.04).
* **Cuenta de Google Colab** ([colab.com](https://colab.research.google.com)) con acceso a GPU (funciona desde **Tesla T4** gratuita/Pro de 15 GB hasta **L4** o **A100**).
* **Cuenta gratuita de Tailscale** ([tailscale.com](https://tailscale.com)) para enlazar tu PC local con el servidor en Google Colab mediante VPN privada.
* **RoboDK** instalado localmente ([robodk.com](https://robodk.com) — la edición gratuita *Free/Limited* es suficiente para la simulación).
* **Hardware opcional:** micrófono (para entrada por voz), cámara USB o celular con app IP Webcam (para captura en vivo) y robot físico **Niryo ONE** en la misma red local.

---

## 5. Instalación del Entorno Local

### Paso 1: Clonar el repositorio (Ubuntu y Windows)

```bash
git clone https://github.com/Kanon18/traductor-cognitivo-vlm.git
cd traductor-cognitivo-vlm
```

### Paso 2: Instalar dependencias y entorno virtual

<details open>
<summary><strong>Opción A — Ubuntu / Linux (Bash)</strong></summary>

1. Instala las dependencias del sistema para audio, video y entornos virtuales:
   ```bash
   sudo apt update
   sudo apt install -y python3-venv ffmpeg portaudio19-dev
   ```
2. Instala y conecta **Tailscale** en tu PC:
   ```bash
   curl -fsSL https://tailscale.com | sh
   sudo tailscale up
   ```
3. Crea el entorno virtual e instala las librerías Python:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

</details>

<details>
<summary><strong>Opción B — Windows 10 / 11 (PowerShell)</strong></summary>

1. Instala **Python 3.11 o 3.12** marcando la casilla **"Add Python to PATH"**.
2. Instala **Tailscale para Windows** desde [tailscale.com/download](https://tailscale.com/download) e inicia sesión con tu cuenta.
3. Si PowerShell bloquea la activación de scripts, habilítala una sola vez:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```
4. Crea el entorno virtual e instala las librerías Python:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

</details>

---

## 6. Puesta en Marcha del Servidor VLM (Módulo 2 en Google Colab)

1. **Generar una clave de Tailscale:**
   * Ve a tu panel de Tailscale → *Settings* → *Keys* → **Generate auth key**.
   * Marca **Reusable** y **Ephemeral** (recomendado para sesiones temporales de Colab) y copia la clave (`tskey-auth-...`).
2. **Abrir el cuaderno en Google Colab:**
   * Sube y abre `src/traductor_cognitivo/traductor_cognitivo/NotebooksColab/Modulo2NotebookColab_Qwen3VL_4B_Homologado.ipynb`.
   * Ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU** (ej. **T4**).
   * Abre **Secrets** (ícono de llave en la barra lateral izquierda), crea un secreto llamado **`TS_AUTHKEY`** con tu clave de Tailscale y activa el interruptor **Acceso al cuaderno**.
3. **Ejecutar las celdas en orden estricto:**
   * Corre las celdas **`1 → 2 → 3 → 4 → 5 → 6 → 7 → 10`** *(omite las Celdas 8 y 9, que son solo para pruebas locales sin red)*.
   * La **Celda 5** imprimirá la URL privada de tu servidor (ejemplo: `http://100.x.y.z:8000`).
   * Espera a que la **Celda 10** muestre `✅ Servidor FastAPI activo`.
4. **Verificar conexión desde tu PC local:**
   ```bash
   curl http://100.x.y.z:8000/health
   ```
   Debe responder un JSON con `"status": "ok"`, `"modelo": "Qwen/Qwen3-VL-4B-Instruct"` y `"precision": "bfloat16"`.

---

## 7. Guía de Ejecución (Operación Normal)

### Paso 1: Abrir la estación en RoboDK
Abre **RoboDK** y carga la estación correspondiente al robot que deseas simular (ubicadas en `src/traductor_cognitivo/traductor_cognitivo/`):
* **Niryo ONE (6 GDL):** `VLM-RobotControl_Niryo.rdk`
* **Dobot Magician (4 GDL):** `VLM-RobotControl_Dobot.rdk`

### Paso 2: Iniciar la Interfaz HMI

* **En Ubuntu / Linux:**
  ```bash
  chmod +x iniciar_hmi.sh
  ./iniciar_hmi.sh
  ```
  *(O directamente con el `venv` activo: `streamlit run src/traductor_cognitivo/traductor_cognitivo/hmi_app.py`)*

* **En Windows (PowerShell con `venv` activo):**
  ```powershell
  streamlit run src\traductor_cognitivo\traductor_cognitivo\hmi_app.py
  ```

La interfaz se abrirá automáticamente en `http://localhost:8501`.

### Paso 3: Configurar y operar desde la HMI
1. **Conexión Módulo 2:** Pega la URL de Tailscale (`http://100.x.y.z:8000`) obtenida en la Celda 5 de Colab.
2. **Captura (Módulo 1):** Selecciona `test` (para probar con imagen estática), `usb` o `ip`. Puedes activar **Ingreso manual de orden (texto)** para escribir comandos sin usar micrófono.
3. **Robot (Módulo 4):** Deja activo **Modo Simulación (RoboDK UI)** y elige **Niryo** o **Dobot**.
4. **Inicializar y ejecutar:** Pulsa inicializar nodo y luego ejecuta el ciclo (puedes activar **Modo ensayo** para validar `SolveIK` sin animar el robot).

#### Guía rápida para formular órdenes claras
Para maximizar la precisión del anclaje visual, usa una estructura imperativa explícita (evitando pronombres ambiguos como *"mueve eso allá"*):
* **Traslado simple:** `[Verbo] + [Objeto + color/posición] + [Preposición + destino]`
  * *Ejemplo:* `"Mueve el cubo azul de la izquierda hacia el recuadro amarillo."`
* **Intercambio multipaso (3 subtareas):**
  * *Ejemplo:* `"Intercambia el cubo rojo superior con el cubo azul de la izquierda usando el centro como pivote."`

### Modo consola directa (Opcional, sin HMI)
Desde `src/traductor_cognitivo/traductor_cognitivo/` con el `venv` activo:
```bash
python communicationNode.py --robot Niryo --camara test --url-colab "http://100.x.y.z:8000" --orden "Mueve el cubo verde hacia el centro"
```
*(Agrega `--ensayo` para comprobar cinemática inversa sin mover el manipulador).*

---

## 8. Resumen de Resultados Experimentales y Reproducibilidad

El sistema fue evaluado bajo un protocolo modular encadenado sobre **5 escenarios** (`Images/Escenario1.jpeg` a `Escenario5.jpeg`) y **30 casos de prueba** (`17` traslados, `11` intercambios y `2` rechazos controlados). Los CSV consolidados ya se encuentran disponibles en `registro_experimentos/exportaciones/`.

| Indicador | Módulo | Resultado principal |
| :--- | :--- | :--- |
| **KPI 1 (Voz local)** | Faster-Whisper INT8 (CPU) | `small`: **99,51 %** exactitud (0,49 % WER) en 2,24 s · `base`: **98,94 %** en 0,76 s |
| **KPI 2 (VLM en T4)** | `Qwen3-VL-4B-Instruct` (`bfloat16`) | **100,00 %** JSON válido, sin colisión y anclaje visual (28/28) · **9,13 GB** VRAM pico |
| **KPI 3 (Homografía)** | OpenCV DLT (9 puntos, 1600×1200) | **1,04 mm** error RMS (máx. 1,92 mm) · **2,02 mm** RMS fuera de muestra (*Hold-out*) |
| **KPI 4 (Simulación)** | RoboDK (`SolveIK` + animación) | **Niryo ONE (6 GDL):** **96,67 %** éxito (0 colisiones) · **Dobot (4 GDL):** **30,00 %** (límite de envolvente en `Z_mesa`, 0 colisiones) |

<p align="center">
  <img src="docs/img/comparativa_vlm_kpi2.png" alt="Comparativa de modelos VLM en Tesla T4 (KPI 2)" width="100%">
  <br>
  <em>Comparativa de desempeño de los modelos VLM (KPI 2).</em>
</p>

<p align="center">
  <img src="docs/img/resultados_robodk_kpi4.png" alt="Tasa de éxito multiplataforma y latencias en RoboDK (KPI 4)" width="100%">
  <br>
  <em>Tasa de éxito multiplataforma y desglose de latencias en RoboDK (KPI 4).</em>
</p>

### Reproducir el benchmark con `registrador_experimentos.py`
Si deseas volver a correr las pruebas (puedes instalar las dependencias opcionales comentadas en `requirements.txt`, especialmente `psutil`), sitúate en `src/traductor_cognitivo/traductor_cognitivo/` con el `venv` activo:

```bash
# 1. Crear la base SQLite local a partir del catálogo oficial
python registrador_experimentos.py --importar-catalogo

# 2. Evaluar Módulo 2 sin necesidad de audios (usando las órdenes de referencia del catálogo)
python registrador_experimentos.py --eval-m2 --url-colab "http://100.x.y.z:8000" --modelo-vlm "Qwen3-VL-4B" --usar-referencia

# 3. Auditar la homografía del Módulo 3
python registrador_experimentos.py --eval-m3

# 4. Reproducir los planes guardados en RoboDK (agrega --ensayo para solo validar IK)
python registrador_experimentos.py --eval-m4 --robot Niryo --modelo-vlm "Qwen3-VL-4B" --ensayo

# 5. Exportar tablas y resúmenes a CSV
python registrador_experimentos.py --exportar
```

---

## 9. Solución de Problemas Frecuentes

| Problema | Causa probable | Solución |
| :--- | :--- | :--- |
| Error `metadata_errors` en `av.open()` al usar `faster-whisper` | Incompatibilidad de versión reciente de PyAV (`av`) | En Ubuntu instala los headers `sudo apt install libavdevice-dev libavfilter-dev libavformat-dev libavcodec-dev libswscale-dev libswresample-dev libavutil-dev` y luego ejecuta `pip install "av==11.0.0"`. |
| `ConnectionRefusedError` o *timeout* al conectar con Colab | Tailscale apagado en la PC local, sesión de Colab reiniciada (nueva IP) o Celda 10 sin ejecutar | Ejecuta `tailscale status`, verifica la IP impresa por la Celda 5 y prueba `curl http://100.x.y.z:8000/health`. |
| Advertencia de licencia gratuita en RoboDK | Edición *Free / Limited* instalada | No impide la simulación cinemática ni el control vía `pyniryo`; simplemente continúa la ejecución normal. |
| Muchos casos bloqueados por `ik_inalcanzable` en Dobot | Envolvente radial reducida del mecanismo de 4 GDL al bajar a `Z_mesa` (~315 mm) | Comportamiento esperado de seguridad. Ubica los objetos más cerca del centro frontal de la base o cambia al perfil **Niryo ONE**. |
| Aviso de resolución de calibración en Módulo 3 | El campo `resolucion_calibracion` está en `null` en `calibracion_modulo3.json` | Recalibra o guarda la calibración desde la pestaña **Calibración** de la HMI con tu cámara activa para fijar la resolución exacta. |

---

## Créditos y Licencias

Proyecto integrador desarrollado en la Facultad de Ingeniería en Electricidad y Computación (FIEC) — **ESPOL** (2026). Integra software de código abierto bajo licencias permisivas: **Faster-Whisper** (MIT), **Qwen3-VL-4B-Instruct** (Apache 2.0), **OpenCV** (Apache 2.0) y **Streamlit** (Apache 2.0).