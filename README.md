# Control de robots articulados mediante lenguaje natural y visión (VLM)

Repositorio funcional del sistema de **Traductor Cognitivo Multimodal** para el control de manipuladores robóticos articulados (Niryo ONE y Dobot Magician) a partir de comandos de voz e imágenes del entorno de trabajo.

## Arquitectura General

El proyecto sigue un enfoque modular desacoplado del hardware compuesto por cuatro módulos principales y una interfaz HMI:

* **Módulo 1 (Captura Multimodal):** Adquisición de imagen RGB y transcripción local de voz mediante `faster-whisper`.
* **Módulo 2 (Traductor Cognitivo VLM):** Inferencia en la nube con `Qwen2.5-VL-7B-Instruct` para generar planes de subtareas en formato JSON.
* **Módulo 3 (Transformador Geométrico):** Conversión de coordenadas en píxeles `[u, v]` a milímetros `[X, Y]` mediante homografía planar con OpenCV.
* **Módulo 4 (Control Cinemático):** Validación de alcance y ejecución de trayectorias mediante RoboDK y control físico.
* **HMI y Orquestador:** Interfaz gráfica en Streamlit (`hmi_app.py`) y nodo central de comunicación (`communicationNode.py`).

> **Estado del repositorio:** En proceso de depuración y reorganización de archivos. Las instrucciones detalladas de instalación y ejecución se añadirán próximamente.
