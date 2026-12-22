#!/usr/bin/env python3
"""
registrador_experimentos.py
===========================
Base de datos experimental (SQLite + exportación CSV) y ejecutor del protocolo
híbrido (pruebas modulares encadenadas por id_caso + ciclos completos E2E)
para el Capítulo 3 de la tesis.

Fase 1 (Módulo 1 - Solo Audio / Transcripción):
  - Graba los 30 audios .wav reutilizables usando CapturaMultimodal(modo_camara="test",
    modo_audio="mic", cargar_whisper=False), sin tocar ninguna cámara.
  - Permite escuchar ('p') o regrabar ('r') cada audio antes de aceptarlo.
  - Evalúa Faster-Whisper (tiny, base, small en INT8/CPU) a través de CapturaMultimodal,
    midiendo WER literal (S, I, D, N), latencia media ± desviación estándar, cold start,
    RAM y CPU, generando el resumen directo para la Tabla 8 (KPI 1).
"""

import argparse
import csv
import gc
import json
import mimetypes
import os
import re
import sqlite3
import statistics
import time
import unicodedata
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

try:
    import psutil
except ImportError:
    psutil = None

try:
    import resource
except ImportError:
    resource = None

# =====================================================================
# RUTAS DEL SISTEMA DE REGISTRO
# =====================================================================
DIRECTORIO_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_REGISTRO = os.path.join(DIRECTORIO_BASE, "registro_experimentos")
DIR_AUDIOS = os.path.join(DIR_REGISTRO, "audios")
DIR_PLANES = os.path.join(DIR_REGISTRO, "planes_json")
DIR_EVIDENCIAS = os.path.join(DIR_REGISTRO, "evidencias_rutas")
DIR_EXPORT = os.path.join(DIR_REGISTRO, "exportaciones")

RUTA_DB_DEFECTO = os.path.join(DIR_REGISTRO, "experimentos_tesis.db")
RUTA_CATALOGO_CSV = os.path.join(DIR_REGISTRO, "catalogo_pruebas.csv")

# Paleta Okabe-Ito idéntica a hmi_app.py (WCAG 1.4.1)
COLOR_ORIGEN_RGB = (0, 114, 178)     # azul
COLOR_DESTINO_RGB = (230, 159, 0)    # naranja
COLOR_FLECHA_RGB = (204, 121, 167)   # púrpura rojizo


def _asegurar_directorios() -> None:
    for d in (DIR_REGISTRO, DIR_AUDIOS, DIR_PLANES, DIR_EVIDENCIAS, DIR_EXPORT):
        os.makedirs(d, exist_ok=True)


def _limpiar_slug(texto: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (texto or "").strip()).strip("_") or "sin_id"


def _memoria_ram_mb() -> float:
    if psutil is not None:
        try:
            return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
        except Exception:
            pass
    if resource is not None:
        try:
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        except Exception:
            pass
    return 0.0


def _media_y_std(valores: List[float], decimales: int = 3) -> Tuple[Optional[float], Optional[float]]:
    limpios = [float(v) for v in valores if v is not None]
    if not limpios:
        return None, None
    media = sum(limpios) / len(limpios)
    std = statistics.stdev(limpios) if len(limpios) >= 2 else 0.0
    return round(media, decimales), round(std, decimales)


# =====================================================================
# CÁLCULO EXACTO DE WER (Ecuación 1.1: (S + I + D) / N * 100)
# =====================================================================
def normalizar_texto_wer(texto: str, quitar_tildes: bool = False) -> List[str]:
    txt = (texto or "").lower().strip()
    if quitar_tildes:
        txt = "".join(
            c for c in unicodedata.normalize("NFD", txt)
            if unicodedata.category(c) != "Mn"
        )
    txt = re.sub(r"[^\w\s]", " ", txt, flags=re.UNICODE)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt.split() if txt else []


def calcular_wer(referencia: str, hipotesis: str, quitar_tildes: bool = False) -> Dict[str, Any]:
    """
    Calcula distancia de edición a nivel de palabra (Levenshtein con trazado)
    devolviendo S (sustituciones), I (inserciones), D (omisiones), N (palabras ref.),
    wer_pct y exactitud_pct = max(0, 100 - wer_pct).
    """
    ref = normalizar_texto_wer(referencia, quitar_tildes=quitar_tildes)
    hyp = normalizar_texto_wer(hipotesis, quitar_tildes=quitar_tildes)
    n, m = len(ref), len(hyp)

    if n == 0:
        wer = 0.0 if m == 0 else 100.0
        return {
            "S": 0, "I": m, "D": 0, "N": 0,
            "wer_pct": round(wer, 2),
            "exactitud_pct": round(max(0.0, 100.0 - wer), 2),
        }

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        op[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        op[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                op[i][j] = "OK"
            else:
                sub = dp[i - 1][j - 1] + 1
                ins = dp[i][j - 1] + 1
                dele = dp[i - 1][j] + 1
                mejor = min(sub, ins, dele)
                dp[i][j] = mejor
                if mejor == sub:
                    op[i][j] = "S"
                elif mejor == dele:
                    op[i][j] = "D"
                else:
                    op[i][j] = "I"

    S = I = D = 0
    i, j = n, m
    while i > 0 or j > 0:
        cur = op[i][j]
        if cur == "OK":
            i -= 1
            j -= 1
        elif cur == "S":
            S += 1
            i -= 1
            j -= 1
        elif cur == "D":
            D += 1
            i -= 1
        elif cur == "I":
            I += 1
            j -= 1
        else:
            break

    wer_pct = ((S + I + D) / float(n)) * 100.0
    exactitud_pct = max(0.0, 100.0 - wer_pct)
    return {
        "S": S,
        "I": I,
        "D": D,
        "N": n,
        "wer_pct": round(wer_pct, 2),
        "exactitud_pct": round(exactitud_pct, 2),
    }


# =====================================================================
# DIBUJO Y GUARDADO DE IMAGEN CON RUTA VLM (TRAZABILIDAD VISUAL)
# =====================================================================
def _punto_uv(uv: Any) -> Optional[Tuple[int, int]]:
    if isinstance(uv, (list, tuple)) and len(uv) == 2:
        try:
            return int(round(float(uv[0]))), int(round(float(uv[1])))
        except (TypeError, ValueError):
            return None
    return None


def _acortar_segmento(p: Tuple[int, int], q: Tuple[int, int], d: int):
    vx, vy = q[0] - p[0], q[1] - p[1]
    n = (vx * vx + vy * vy) ** 0.5
    if n <= 2 * d + 4:
        return p, q, n
    ux, uy = vx / n, vy / n
    return (int(p[0] + ux * d), int(p[1] + uy * d)), (int(q[0] - ux * d), int(q[1] - uy * d)), n - 2 * d


def _texto_con_contorno(img, texto, pos, color, escala, grosor):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def guardar_imagen_ruta_evidencia(
    ruta_imagen_origen: str,
    plan: Optional[Dict[str, Any]],
    id_caso: str,
    modelo_vlm: str,
    id_tx: str,
    status_m2: str = "success",
    carpeta_salida: str = DIR_EVIDENCIAS,
) -> Optional[str]:
    if not ruta_imagen_origen or not os.path.isfile(ruta_imagen_origen):
        return None

    img_bgr = cv2.imread(ruta_imagen_origen)
    if img_bgr is None:
        return None

    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    alto, ancho = img.shape[:2]
    esc = max(max(ancho, alto) / 1280.0, 0.6)
    radio = max(int(9 * esc), 5)
    grosor = max(int(2 * esc), 1)
    fuente = max(0.55 * esc, 0.5)

    subtareas = (plan or {}).get("plan_subtareas", []) if isinstance(plan, dict) else []
    for item in subtareas:
        paso = item.get("paso", "")
        pt_o = _punto_uv(item.get("origen_uv"))
        pt_d = _punto_uv(item.get("destino_uv"))

        if pt_o and pt_d:
            a, b, largo = _acortar_segmento(pt_o, pt_d, radio + 5)
            punta = max(0.08, min(0.45, 16 * esc / max(largo, 1.0)))
            cv2.arrowedLine(img, a, b, (255, 255, 255), grosor + 3, cv2.LINE_AA, tipLength=punta)
            cv2.arrowedLine(img, a, b, COLOR_FLECHA_RGB, grosor + 1, cv2.LINE_AA, tipLength=punta)

        if pt_o:
            cv2.circle(img, pt_o, radio + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt_o, radio, COLOR_ORIGEN_RGB, -1, cv2.LINE_AA)
            _texto_con_contorno(img, f"P{paso} Origen", (pt_o[0] + radio + 4, pt_o[1] - 6), (255, 255, 255), fuente, grosor)

        if pt_d:
            cv2.rectangle(
                img,
                (pt_d[0] - radio - 2, pt_d[1] - radio - 2),
                (pt_d[0] + radio + 2, pt_d[1] + radio + 2),
                (255, 255, 255),
                -1,
            )
            cv2.rectangle(
                img,
                (pt_d[0] - radio, pt_d[1] - radio),
                (pt_d[0] + radio, pt_d[1] + radio),
                COLOR_DESTINO_RGB,
                -1,
            )
            _texto_con_contorno(img, f"P{paso} Destino", (pt_d[0] + radio + 4, pt_d[1] + radio + 14), (255, 255, 255), fuente, grosor)

    alto_banda = max(int(36 * esc), 26)
    cv2.rectangle(img, (0, 0), (ancho, alto_banda), (17, 24, 39), -1)
    sello = f"{id_caso} | TX:{id_tx[:8]} | {modelo_vlm} | {status_m2} | Pasos:{len(subtareas)}"
    cv2.putText(
        img,
        sello,
        (12, int(alto_banda * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.52 * esc, 0.45),
        (249, 250, 251),
        max(1, int(1.5 * esc)),
        cv2.LINE_AA,
    )

    os.makedirs(carpeta_salida, exist_ok=True)
    nombre_archivo = f"{_limpiar_slug(id_caso)}_{_limpiar_slug(modelo_vlm)}_{id_tx[:8]}_ruta.jpg"
    ruta_salida = os.path.join(carpeta_salida, nombre_archivo)
    cv2.imwrite(ruta_salida, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return ruta_salida


# =====================================================================
# BASE DE DATOS SQLITE
# =====================================================================
SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS casos_prueba (
    id_caso           TEXT PRIMARY KEY,
    escenario_id      TEXT NOT NULL,
    num_prueba        INTEGER NOT NULL,
    ruta_imagen       TEXT NOT NULL,
    ruta_audio_wav    TEXT,
    orden_referencia  TEXT NOT NULL,
    tipo_tarea        TEXT NOT NULL,     -- 'mover' | 'intercambiar' | 'rechazo_controlado'
    espera_rechazo    INTEGER DEFAULT 0, -- 0 = válida, 1 = orden negativa/ambigua
    notas             TEXT
);

CREATE TABLE IF NOT EXISTS pruebas_m1_stt (
    id_registro       INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT NOT NULL,
    id_caso           TEXT NOT NULL,
    repeticion        INTEGER DEFAULT 1,
    modelo_whisper    TEXT NOT NULL,
    compute_type      TEXT DEFAULT 'int8',
    archivo_wav       TEXT NOT NULL,
    orden_referencia  TEXT NOT NULL,
    orden_transcrita  TEXT NOT NULL,
    S                 INTEGER NOT NULL,
    I                 INTEGER NOT NULL,
    D                 INTEGER NOT NULL,
    N                 INTEGER NOT NULL,
    wer_pct           REAL NOT NULL,
    exactitud_pct     REAL NOT NULL,
    latencia_s        REAL NOT NULL,
    cold_start_s      REAL,
    ram_mb            REAL,
    cpu_pct           REAL,
    FOREIGN KEY (id_caso) REFERENCES casos_prueba(id_caso)
);

CREATE TABLE IF NOT EXISTS pruebas_m2_vlm (
    id_registro          INTEGER PRIMARY KEY AUTOINCREMENT,
    id_tx                TEXT UNIQUE NOT NULL,
    timestamp            TEXT NOT NULL,
    id_caso              TEXT NOT NULL,
    modelo_vlm           TEXT NOT NULL,
    precision            TEXT,
    gpu_colab            TEXT,
    resolucion_nativa    TEXT,
    resolucion_vit       TEXT,
    orden_usada          TEXT NOT NULL,
    origen_orden         TEXT NOT NULL,
    status_m2            TEXT NOT NULL,
    json_valido          INTEGER NOT NULL,
    sin_colision_logica  INTEGER NOT NULL,
    rechazo_correcto     INTEGER,
    n_subtareas          INTEGER DEFAULT 0,
    tokens_generados     INTEGER,
    truncado             INTEGER DEFAULT 0,
    vram_base_gb         REAL,
    vram_pico_gb         REAL,
    t_inferencia_s       REAL,
    t_red_s              REAL,
    t_roundtrip_s        REAL,
    anclaje_visual_ok    INTEGER,
    error_anclaje_px     REAL,
    ruta_json_plan       TEXT,
    ruta_img_anotada     TEXT,
    ruta_evidencia_colab TEXT,
    error_detalle        TEXT,
    FOREIGN KEY (id_caso) REFERENCES casos_prueba(id_caso)
);

CREATE TABLE IF NOT EXISTS pruebas_m3_homografia (
    id_registro       INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp         TEXT NOT NULL,
    lote_calibracion  TEXT NOT NULL,
    origen_archivo    TEXT NOT NULL,
    tipo_punto        TEXT NOT NULL,
    nro_punto         INTEGER NOT NULL,
    referencia        TEXT NOT NULL,
    u_px              REAL NOT NULL,
    v_px              REAL NOT NULL,
    x_medido_mm       REAL NOT NULL,
    y_medido_mm       REAL NOT NULL,
    x_calc_mm         REAL NOT NULL,
    y_calc_mm         REAL NOT NULL,
    error_mm          REAL NOT NULL,
    alerta_5mm        INTEGER NOT NULL,
    rms_global_mm     REAL,
    max_global_mm     REAL,
    desfase_niryo     TEXT,
    desfase_dobot     TEXT
);

CREATE TABLE IF NOT EXISTS pruebas_m4_simulacion (
    id_registro       INTEGER PRIMARY KEY AUTOINCREMENT,
    id_tx             TEXT NOT NULL,
    timestamp         TEXT NOT NULL,
    id_caso           TEXT NOT NULL,
    id_m2_origen      INTEGER,
    modo_ejecucion    TEXT NOT NULL,
    tipo_robot        TEXT NOT NULL,
    modelo_vlm        TEXT NOT NULL,
    tipo_tarea        TEXT,
    origen_orden      TEXT,
    ik_plan_ok        INTEGER NOT NULL,
    ik_fallo_en       TEXT,
    exito_simulacion  INTEGER NOT NULL,
    motivo_aborto     TEXT,
    t_whisper_s       REAL,
    t_vlm_s           REAL,
    t_red_s           REAL,
    t_m3_s            REAL,
    t_ik_s            REAL,
    t_robot_s         REAL,
    t_total_s         REAL,
    ruta_plan_mm_json TEXT,
    ruta_img_anotada  TEXT,
    observaciones     TEXT,
    FOREIGN KEY (id_caso) REFERENCES casos_prueba(id_caso),
    FOREIGN KEY (id_m2_origen) REFERENCES pruebas_m2_vlm(id_registro)
);
"""


class RegistradorExperimentos:
    def __init__(self, ruta_db: str = RUTA_DB_DEFECTO):
        _asegurar_directorios()
        self.ruta_db = ruta_db
        self.conn = sqlite3.connect(self.ruta_db)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def cerrar(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

    def _ahora(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # -----------------------------------------------------------------
    # CATÁLOGO MAESTRO DE 30 CASOS (5 ESCENARIOS x 6 PRUEBAS)
    # -----------------------------------------------------------------
    def generar_plantilla_catalogo_csv(self, ruta_csv: str = RUTA_CATALOGO_CSV, sobrescribir: bool = False) -> str:
        if os.path.isfile(ruta_csv) and not sobrescribir:
            print(f"ℹ️ Ya existe '{ruta_csv}'. Usa --sobrescribir si deseas regenerarlo.")
            return ruta_csv

        plantillas_escenarios = [
            ("E01", "Images/Escenario1.jpeg", [
                ("mover", 0, "Mueve el cubo rojo hacia el espacio libre del centro"),
                ("mover", 0, "Coloca el cubo azul en la parte derecha de la mesa"),
                ("mover", 0, "Lleva el cubo amarillo hacia el lado izquierdo"),
                ("mover", 0, "Agarra el cubo verde y colócalo en la esquina superior derecha"),
                ("mover", 0, "Mueve el cubo rojo hacia la zona libre inferior"),
                ("mover", 0, "Lleva el cubo azul hacia el centro de la mesa"),
            ]),
            ("E02", "Images/Escenario2.jpeg", [
                ("intercambiar", 0, "Intercambia el cubo rojo con el cubo azul usando un espacio libre como pivote"),
                ("intercambiar", 0, "Intercambia de posición el cubo amarillo con el cubo verde"),
                ("intercambiar", 0, "Cambia de lugar el cubo azul de la izquierda con el cubo rojo de la derecha"),
                ("mover", 0, "Mueve el cubo amarillo hacia la bandeja superior"),
                ("intercambiar", 0, "Intercambia el cubo verde con el cubo rojo usando el centro libre"),
                ("mover", 0, "Coloca el cubo azul en la zona libre inferior izquierda"),
            ]),
            ("E03", "Images/Escenario3.jpeg", [
                ("mover", 0, "Mueve el cubo rojo de la izquierda hacia el espacio libre central"),
                ("mover", 0, "Lleva el cubo rojo de la derecha hacia la zona libre superior"),
                ("intercambiar", 0, "Intercambia el cubo azul superior con el cubo amarillo inferior"),
                ("mover", 0, "Coloca el cubo verde cercano al centro en la parte derecha"),
                ("intercambiar", 0, "Intercambia el cubo rojo izquierdo con el cubo azul derecho"),
                ("mover", 0, "Agarra el cubo amarillo de la izquierda y déjalo en el espacio vacío inferior"),
            ]),
            ("E04", "Images/Escenario4.jpeg", [
                ("mover", 0, "Mueve el cubo rojo cercano al borde derecho hacia el centro"),
                ("mover", 0, "Lleva el cubo azul del extremo izquierdo hacia la zona central libre"),
                ("intercambiar", 0, "Intercambia el cubo amarillo exterior con el cubo verde interior"),
                ("mover", 0, "Coloca el cubo rojo rotado en el espacio libre superior"),
                ("mover", 0, "Mueve el cubo azul hacia la esquina lejana derecha"),
                ("intercambiar", 0, "Intercambia el cubo rojo superior con el cubo azul inferior"),
            ]),
            ("E05", "Images/Escenario5.jpeg", [
                ("mover", 0, "Mueve el cubo verde hacia la zona libre del centro"),
                ("intercambiar", 0, "Intercambia el cubo amarillo con el cubo azul usando un espacio libre"),
                ("mover", 0, "Coloca el cubo rojo en el espacio libre izquierdo"),
                ("intercambiar", 0, "Intercambia el cubo rojo con el cubo verde usando el centro vacío"),
                ("rechazo_controlado", 1, "Mueve el cubo morado hacia el centro de la mesa"),
                ("rechazo_controlado", 1, "Apila el cubo azul encima del cubo rojo"),
            ]),
        ]

        os.makedirs(os.path.dirname(os.path.abspath(ruta_csv)), exist_ok=True)
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id_caso", "escenario_id", "num_prueba", "ruta_imagen",
                "ruta_audio_wav", "orden_referencia", "tipo_tarea", "espera_rechazo", "notas"
            ])
            for esc_id, img_def, ordenes in plantillas_escenarios:
                for idx, (tipo, rech, orden_txt) in enumerate(ordenes, start=1):
                    id_caso = f"{esc_id}_P{idx:02d}"
                    ruta_wav = os.path.join("registro_experimentos", "audios", f"{id_caso}.wav")
                    writer.writerow([id_caso, esc_id, idx, img_def, ruta_wav, orden_txt, tipo, rech, ""])

        print(f"✅ Plantilla de catálogo (30 casos) creada en: {ruta_csv}")
        print("   Edita las rutas de tus 5 imágenes y tus 30 órdenes exactas, luego ejecuta --importar-catalogo.")
        self.importar_catalogo_csv(ruta_csv)
        return ruta_csv

    def importar_catalogo_csv(self, ruta_csv: str = RUTA_CATALOGO_CSV) -> int:
        if not os.path.isfile(ruta_csv):
            raise FileNotFoundError(f"No se encontró el catálogo en '{ruta_csv}'. Ejecuta --init-catalogo primero.")

        with open(ruta_csv, "r", encoding="utf-8-sig", newline="") as f:
            primera_linea = f.readline()
            f.seek(0)
            delimitador = ";" if primera_linea.count(";") > primera_linea.count(",") else ","
            reader = csv.DictReader(f, delimiter=delimitador)

            # Normalizar nombres de columnas (quitar espacios extra)
            if reader.fieldnames:
                reader.fieldnames = [c.strip() for c in reader.fieldnames]
            if not reader.fieldnames or "id_caso" not in reader.fieldnames:
                raise ValueError(
                    f"No se encontró la columna 'id_caso' en '{ruta_csv}'. "
                    f"Columnas detectadas (delimitador '{delimitador}'): {reader.fieldnames}"
                )

            n = 0
            for row in reader:
                id_caso = (row.get("id_caso") or "").strip()
                if not id_caso:
                    continue
                self.conn.execute(
                    """
                    INSERT INTO casos_prueba (
                        id_caso, escenario_id, num_prueba, ruta_imagen, ruta_audio_wav,
                        orden_referencia, tipo_tarea, espera_rechazo, notas
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id_caso) DO UPDATE SET
                        escenario_id=excluded.escenario_id,
                        num_prueba=excluded.num_prueba,
                        ruta_imagen=excluded.ruta_imagen,
                        ruta_audio_wav=excluded.ruta_audio_wav,
                        orden_referencia=excluded.orden_referencia,
                        tipo_tarea=excluded.tipo_tarea,
                        espera_rechazo=excluded.espera_rechazo,
                        notas=excluded.notas
                    """,
                    (
                        id_caso,
                        row["escenario_id"].strip(),
                        int(row["num_prueba"]),
                        row["ruta_imagen"].strip(),
                        (row.get("ruta_audio_wav") or "").strip(),
                        row["orden_referencia"].strip(),
                        row["tipo_tarea"].strip(),
                        int(row.get("espera_rechazo") or 0),
                        (row.get("notas") or "").strip(),
                    ),
                )
                n += 1
        self.conn.commit()
        print(f"✅ {n} casos sincronizados en la base de datos ({self.ruta_db}) [delimitador: '{delimitador}'].")
        return n

    def obtener_casos(self, ids_filtro: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if ids_filtro:
            marcadores = ",".join("?" for _ in ids_filtro)
            cur = self.conn.execute(
                f"SELECT * FROM casos_prueba WHERE id_caso IN ({marcadores}) ORDER BY id_caso",
                ids_filtro,
            )
        else:
            cur = self.conn.execute("SELECT * FROM casos_prueba ORDER BY id_caso")
        return [dict(r) for r in cur.fetchall()]

    def resolver_ruta(self, ruta: str) -> str:
        if not ruta:
            return ""
        if os.path.isabs(ruta) or os.path.isfile(ruta):
            return ruta
        cand = os.path.join(DIRECTORIO_BASE, ruta)
        return cand if os.path.isfile(cand) else ruta

    # -----------------------------------------------------------------
    # REGISTRO POR MÓDULO
    # -----------------------------------------------------------------
    def limpiar_m1_modelo(self, modelo_whisper: str) -> int:
        cur = self.conn.execute("DELETE FROM pruebas_m1_stt WHERE modelo_whisper = ?", (modelo_whisper,))
        self.conn.commit()
        return cur.rowcount

    def registrar_m1(self, datos: Dict[str, Any]) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO pruebas_m1_stt (
                timestamp, id_caso, repeticion, modelo_whisper, compute_type,
                archivo_wav, orden_referencia, orden_transcrita,
                S, I, D, N, wer_pct, exactitud_pct, latencia_s, cold_start_s, ram_mb, cpu_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self._ahora(),
                datos["id_caso"],
                datos.get("repeticion", 1),
                datos["modelo_whisper"],
                datos.get("compute_type", "int8"),
                datos["archivo_wav"],
                datos["orden_referencia"],
                datos["orden_transcrita"],
                datos["S"],
                datos["I"],
                datos["D"],
                datos["N"],
                datos["wer_pct"],
                datos["exactitud_pct"],
                datos["latencia_s"],
                datos.get("cold_start_s"),
                datos.get("ram_mb"),
                datos.get("cpu_pct"),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def calcular_resumen_m1(self) -> List[Dict[str, Any]]:
        """Calcula métricas agregadas de KPI 1 (incluyendo desviación estándar para Tabla 8)."""
        cur = self.conn.execute(
            "SELECT * FROM pruebas_m1_stt ORDER BY modelo_whisper, id_caso, repeticion"
        )
        por_modelo: Dict[str, List[Dict[str, Any]]] = {}
        for r in cur.fetchall():
            d = dict(r)
            por_modelo.setdefault(d["modelo_whisper"], []).append(d)

        orden_preferido = {"tiny": 0, "base": 1, "small": 2, "medium": 3, "large": 4}
        resumen = []
        for modelo in sorted(por_modelo.keys(), key=lambda x: (orden_preferido.get(x, 99), x)):
            filas = por_modelo[modelo]
            casos_unicos = len({f["id_caso"] for f in filas})
            wer_m, wer_s = _media_y_std([f["wer_pct"] for f in filas], 2)
            ex_m, ex_s = _media_y_std([f["exactitud_pct"] for f in filas], 2)
            lat_m, lat_s = _media_y_std([f["latencia_s"] for f in filas], 3)
            lat_max = round(max(float(f["latencia_s"]) for f in filas), 3)
            cs_vals = [f["cold_start_s"] for f in filas if f["cold_start_s"] is not None]
            cs_m, _ = _media_y_std(cs_vals, 3)
            ram_m, _ = _media_y_std([f["ram_mb"] for f in filas if f["ram_mb"] is not None], 1)
            cpu_m, _ = _media_y_std([f["cpu_pct"] for f in filas if f["cpu_pct"] is not None], 1)
            cumple_kpi1 = (
                wer_m is not None and lat_m is not None and wer_m <= 15.0 and lat_m <= 2.0
            )
            resumen.append({
                "modelo_whisper": modelo,
                "n_ordenes_unicas": casos_unicos,
                "n_ejecuciones_totales": len(filas),
                "wer_prom_pct": wer_m,
                "wer_std_pct": wer_s,
                "exactitud_prom_pct": ex_m,
                "exactitud_std_pct": ex_s,
                "latencia_prom_s": lat_m,
                "latencia_std_s": lat_s,
                "latencia_max_s": lat_max,
                "cold_start_s": cs_m,
                "ram_prom_mb": ram_m,
                "cpu_prom_pct": cpu_m,
                "cumple_kpi1": "SI" if cumple_kpi1 else "NO",
            })
        return resumen

    def registrar_m2(self, datos: Dict[str, Any]) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO pruebas_m2_vlm (
                id_tx, timestamp, id_caso, modelo_vlm, precision, gpu_colab,
                resolucion_nativa, resolucion_vit, orden_usada, origen_orden,
                status_m2, json_valido, sin_colision_logica, rechazo_correcto,
                n_subtareas, tokens_generados, truncado, vram_base_gb, vram_pico_gb,
                t_inferencia_s, t_red_s, t_roundtrip_s, anclaje_visual_ok, error_anclaje_px,
                ruta_json_plan, ruta_img_anotada, ruta_evidencia_colab, error_detalle
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datos["id_tx"],
                self._ahora(),
                datos["id_caso"],
                datos["modelo_vlm"],
                datos.get("precision"),
                datos.get("gpu_colab"),
                datos.get("resolucion_nativa"),
                datos.get("resolucion_vit"),
                datos["orden_usada"],
                datos["origen_orden"],
                datos["status_m2"],
                int(datos["json_valido"]),
                int(datos["sin_colision_logica"]),
                datos.get("rechazo_correcto"),
                int(datos.get("n_subtareas", 0)),
                datos.get("tokens_generados"),
                int(datos.get("truncado", 0)),
                datos.get("vram_base_gb"),
                datos.get("vram_pico_gb"),
                datos.get("t_inferencia_s"),
                datos.get("t_red_s"),
                datos.get("t_roundtrip_s"),
                datos.get("anclaje_visual_ok"),
                datos.get("error_anclaje_px"),
                datos.get("ruta_json_plan"),
                datos.get("ruta_img_anotada"),
                datos.get("ruta_evidencia_colab"),
                datos.get("error_detalle"),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def actualizar_anclaje_m2(self, id_registro: int, anclaje_ok: int, error_px: Optional[float] = None) -> None:
        self.conn.execute(
            "UPDATE pruebas_m2_vlm SET anclaje_visual_ok = ?, error_anclaje_px = ? WHERE id_registro = ?",
            (int(anclaje_ok), error_px, int(id_registro)),
        )
        self.conn.commit()

    def registrar_m3_punto(self, datos: Dict[str, Any]) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO pruebas_m3_homografia (
                timestamp, lote_calibracion, origen_archivo, tipo_punto, nro_punto,
                referencia, u_px, v_px, x_medido_mm, y_medido_mm,
                x_calc_mm, y_calc_mm, error_mm, alerta_5mm,
                rms_global_mm, max_global_mm, desfase_niryo, desfase_dobot
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self._ahora(),
                datos["lote_calibracion"],
                datos["origen_archivo"],
                datos["tipo_punto"],
                datos["nro_punto"],
                datos["referencia"],
                datos["u_px"],
                datos["v_px"],
                datos["x_medido_mm"],
                datos["y_medido_mm"],
                datos["x_calc_mm"],
                datos["y_calc_mm"],
                datos["error_mm"],
                int(datos["alerta_5mm"]),
                datos.get("rms_global_mm"),
                datos.get("max_global_mm"),
                datos.get("desfase_niryo"),
                datos.get("desfase_dobot"),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def registrar_m4(self, datos: Dict[str, Any]) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO pruebas_m4_simulacion (
                id_tx, timestamp, id_caso, id_m2_origen, modo_ejecucion,
                tipo_robot, modelo_vlm, tipo_tarea, origen_orden,
                ik_plan_ok, ik_fallo_en, exito_simulacion, motivo_aborto,
                t_whisper_s, t_vlm_s, t_red_s, t_m3_s, t_ik_s, t_robot_s, t_total_s,
                ruta_plan_mm_json, ruta_img_anotada, observaciones
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datos["id_tx"],
                self._ahora(),
                datos["id_caso"],
                datos.get("id_m2_origen"),
                datos["modo_ejecucion"],
                datos["tipo_robot"],
                datos["modelo_vlm"],
                datos.get("tipo_tarea"),
                datos.get("origen_orden"),
                int(datos["ik_plan_ok"]),
                datos.get("ik_fallo_en"),
                int(datos["exito_simulacion"]),
                datos.get("motivo_aborto"),
                datos.get("t_whisper_s"),
                datos.get("t_vlm_s"),
                datos.get("t_red_s"),
                datos.get("t_m3_s"),
                datos.get("t_ik_s"),
                datos.get("t_robot_s"),
                datos.get("t_total_s"),
                datos.get("ruta_plan_mm_json"),
                datos.get("ruta_img_anotada"),
                datos.get("observaciones"),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def obtener_ultima_transcripcion(self, id_caso: str, modelo_whisper: str = "small") -> Optional[str]:
        cur = self.conn.execute(
            """
            SELECT orden_transcrita FROM pruebas_m1_stt
            WHERE id_caso = ? AND modelo_whisper = ?
            ORDER BY id_registro DESC LIMIT 1
            """,
            (id_caso, modelo_whisper),
        )
        row = cur.fetchone()
        return row["orden_transcrita"] if row else None

    def obtener_ultimo_m2_por_caso(self, id_caso: str, modelo_vlm: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT * FROM pruebas_m2_vlm
            WHERE id_caso = ? AND modelo_vlm = ?
            ORDER BY id_registro DESC LIMIT 1
            """,
            (id_caso, modelo_vlm),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    # -----------------------------------------------------------------
    # EXPORTACIÓN AUTOMÁTICA A CSV (TABLAS CRUDAS + RESÚMENES KPI)
    # -----------------------------------------------------------------
    def exportar_todo(self, carpeta: str = DIR_EXPORT) -> List[str]:
        os.makedirs(carpeta, exist_ok=True)
        tablas = [
            "casos_prueba",
            "pruebas_m1_stt",
            "pruebas_m2_vlm",
            "pruebas_m3_homografia",
            "pruebas_m4_simulacion",
        ]
        exportados = []

        for tabla in tablas:
            cur = self.conn.execute(f"SELECT * FROM {tabla}")
            filas = cur.fetchall()
            cols = [d[0] for d in cur.description]
            ruta_csv = os.path.join(carpeta, f"{tabla}.csv")
            with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for row in filas:
                    w.writerow([row[c] for c in cols])
            exportados.append(ruta_csv)

        # Resumen Tabla 8 (KPI 1) con desviación estándar en Python
        resumen_m1 = self.calcular_resumen_m1()
        ruta_t8 = os.path.join(carpeta, "resumen_tabla8_kpi1_whisper.csv")
        cols_t8 = [
            "modelo_whisper", "n_ordenes_unicas", "n_ejecuciones_totales",
            "wer_prom_pct", "wer_std_pct", "exactitud_prom_pct", "exactitud_std_pct",
            "latencia_prom_s", "latencia_std_s", "latencia_max_s",
            "cold_start_s", "ram_prom_mb", "cpu_prom_pct", "cumple_kpi1",
        ]
        with open(ruta_t8, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols_t8)
            w.writeheader()
            for row in resumen_m1:
                w.writerow(row)
        exportados.append(ruta_t8)

        # Resúmenes Tablas 9-10 y 12
        consultas_resumen = {
            "resumen_tabla9_10_kpi2_vlm.csv": """
                SELECT m2.modelo_vlm,
                       COUNT(*) AS n_total,
                       SUM(CASE WHEN c.espera_rechazo = 0 THEN 1 ELSE 0 END) AS n_positivas,
                       ROUND(100.0 * AVG(CASE WHEN c.espera_rechazo = 0 THEN m2.json_valido END), 2) AS json_valido_pct,
                       ROUND(100.0 * AVG(CASE WHEN c.espera_rechazo = 0 THEN m2.sin_colision_logica END), 2) AS plan_sin_colision_pct,
                       ROUND(100.0 * AVG(CASE WHEN m2.anclaje_visual_ok IS NOT NULL THEN m2.anclaje_visual_ok END), 2) AS anclaje_visual_pct,
                       ROUND(AVG(m2.t_inferencia_s), 2) AS t_inf_prom_s,
                       ROUND(AVG(m2.vram_base_gb), 2) AS vram_base_gb,
                       ROUND(MAX(m2.vram_pico_gb), 2) AS vram_pico_max_gb,
                       ROUND(AVG(m2.tokens_generados), 1) AS tokens_prom
                FROM pruebas_m2_vlm m2
                JOIN casos_prueba c ON c.id_caso = m2.id_caso
                GROUP BY m2.modelo_vlm
            """,
            "resumen_tabla12_kpi4_simulacion.csv": """
                SELECT m4.tipo_robot,
                       m4.modo_ejecucion,
                       c.escenario_id,
                       COUNT(*) AS n_iteraciones,
                       SUM(m4.ik_plan_ok) AS ik_ok,
                       SUM(m4.exito_simulacion) AS exitos,
                       ROUND(100.0 * AVG(m4.exito_simulacion), 2) AS tasa_exito_pct,
                       ROUND(AVG(m4.t_whisper_s), 3) AS t_m1_s,
                       ROUND(AVG(m4.t_vlm_s), 2) AS t_m2_s,
                       ROUND(AVG(m4.t_red_s), 2) AS t_red_s,
                       ROUND(AVG(m4.t_m3_s), 4) AS t_m3_s,
                       ROUND(AVG(m4.t_ik_s), 3) AS t_ik_s,
                       ROUND(AVG(m4.t_robot_s), 2) AS t_robot_s,
                       ROUND(AVG(m4.t_total_s), 2) AS t_total_s
                FROM pruebas_m4_simulacion m4
                JOIN casos_prueba c ON c.id_caso = m4.id_caso
                GROUP BY m4.tipo_robot, m4.modo_ejecucion, c.escenario_id
                ORDER BY m4.modo_ejecucion, m4.tipo_robot, c.escenario_id
            """,
        }

        for nombre_csv, sql in consultas_resumen.items():
            cur = self.conn.execute(sql)
            filas = cur.fetchall()
            cols = [d[0] for d in cur.description]
            ruta_csv = os.path.join(carpeta, nombre_csv)
            with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for row in filas:
                    w.writerow([row[c] for c in cols])
            exportados.append(ruta_csv)

        print(f"✅ Exportación completada en '{carpeta}' ({len(exportados)} archivos CSV).")
        return exportados


# =====================================================================
# FASE 1: GRABACIÓN Y BENCHMARK DEL MÓDULO 1 (SOLO AUDIO, SIN CÁMARA)
# =====================================================================
def ejecutar_grabacion_audios(
    reg: RegistradorExperimentos,
    duracion: int = 8,
    fs: int = 44100,
    sobrescribir: bool = False,
    casos_filtro: Optional[List[str]] = None,
):
    """
    Graba el banco de 30 archivos .wav usando CapturaMultimodal con cámara desactivada
    (modo_camara='test') y micrófono activo (modo_audio='mic'). Permite escuchar ('p')
    o regrabar ('r') cada orden antes de continuar.
    """
    import sounddevice as sd
    from scipy.io.wavfile import read as wav_read
    from modulo1_captura import CapturaMultimodal

    mod1 = CapturaMultimodal(modo_camara="test", modo_audio="mic", cargar_whisper=False)
    casos = reg.obtener_casos(casos_filtro)

    print(f"\n🎤 BANCO DE AUDIOS REUTILIZABLES ({len(casos)} casos | {duracion}s por defecto a {fs} Hz)")
    print("   Controles: ENTER=grabar | número(ej. 6 o 12)=cambiar duración | s=saltar | q=salir")

    for c in casos:
        ruta_wav = os.path.join(DIR_AUDIOS, f"{c['id_caso']}.wav")
        if os.path.isfile(ruta_wav) and not sobrescribir:
            print(f"  ⏭️  {c['id_caso']} ya existe en {ruta_wav} (se omite; usa --sobrescribir para regrabar).")
            continue

        salir = False
        while True:
            print("\n" + "-" * 65)
            print(f"Caso: {c['id_caso']} | Escenario: {c['escenario_id']} | Tipo: {c['tipo_tarea']}")
            print(f"Lee en voz alta: \"{c['orden_referencia']}\"")
            resp = input(f"ENTER para grabar ({duracion}s), número para otra duración, 's' saltar, 'q' salir: ").strip().lower()
            if resp == "q":
                salir = True
                break
            if resp == "s":
                break

            dur_actual = duracion
            if resp.isdigit() and 2 <= int(resp) <= 20:
                dur_actual = int(resp)

            mod1.grabar_audio(duracion=dur_actual, fs=fs, nombre_archivo=ruta_wav)

            # Confirmación rápida: escuchar, regrabar o aceptar
            while True:
                post = input("  [ENTER]=aceptar | 'p'=reproducir audio | 'r'=regrabar | 'q'=salir: ").strip().lower()
                if post == "p":
                    try:
                        sr_r, data_r = wav_read(ruta_wav)
                        print("  🔊 Reproduciendo grabación...")
                        sd.play(data_r, sr_r)
                        sd.wait()
                    except Exception as e_play:
                        print(f"  ⚠️ No se pudo reproducir el audio: {e_play}")
                elif post == "r":
                    break  # vuelve a grabar este mismo id_caso
                elif post == "q":
                    salir = True
                    break
                else:
                    ruta_rel = os.path.relpath(ruta_wav, DIRECTORIO_BASE)
                    reg.conn.execute(
                        "UPDATE casos_prueba SET ruta_audio_wav = ? WHERE id_caso = ?",
                        (ruta_rel, c["id_caso"]),
                    )
                    reg.conn.commit()
                    print(f"  ✅ Aceptado y registrado en BD: {ruta_rel}")
                    post = "ok"
                    break

            if salir or post == "ok":
                break

        if salir:
            print("🛑 Grabación pausada por el usuario. Lo grabado hasta aquí quedó guardado.")
            break


def imprimir_resumen_m1(reg: RegistradorExperimentos) -> None:
    resumen = reg.calcular_resumen_m1()
    if not resumen:
        print("ℹ️ Aún no hay resultados registrados en pruebas_m1_stt.")
        return

    print("\n" + "=" * 102)
    print(" 📊 RESUMEN KPI 1 — FASTER-WHISPER (INT8 EN CPU) | META: WER <= 15.0% y Latencia <= 2.000 s")
    print("=" * 102)
    cab = (
        f"{'Modelo':8s} | {'Ord':>3s} | {'Ejec':>4s} | {'WER prom±std (%)':>17s} | "
        f"{'Exactitud (%)':>13s} | {'Lat prom±std (s)':>17s} | {'Max(s)':>6s} | {'Cold(s)':>7s} | {'RAM(MB)':>7s} | {'KPI1':>4s}"
    )
    print(cab)
    print("-" * 102)
    for r in resumen:
        wer_str = f"{r['wer_prom_pct']:6.2f} ± {r['wer_std_pct']:5.2f}"
        lat_str = f"{r['latencia_prom_s']:6.3f} ± {r['latencia_std_s']:5.3f}"
        cs_str = f"{r['cold_start_s']:7.3f}" if r["cold_start_s"] is not None else "    -  "
        ram_str = f"{r['ram_prom_mb']:7.1f}" if r["ram_prom_mb"] is not None else "    -  "
        print(
            f"{r['modelo_whisper']:8s} | {r['n_ordenes_unicas']:3d} | {r['n_ejecuciones_totales']:4d} | "
            f"{wer_str:>17s} | {r['exactitud_prom_pct']:13.2f} | {lat_str:>17s} | "
            f"{r['latencia_max_s']:6.3f} | {cs_str} | {ram_str} | {r['cumple_kpi1']:>4s}"
        )
    print("=" * 102)


def ejecutar_benchmark_m1(
    reg: RegistradorExperimentos,
    modelos: List[str],
    repeticiones: int = 3,
    casos_filtro: Optional[List[str]] = None,
    reemplazar_previos: bool = False,
):
    """
    Evalúa las variantes de Faster-Whisper (ej. tiny, base, small) usando directamente
    CapturaMultimodal(modo_camara='test', modo_audio='test') de modulo1_captura.py.
    """
    from modulo1_captura import CapturaMultimodal

    casos = reg.obtener_casos(casos_filtro)
    audios_faltantes = [
        c["id_caso"] for c in casos
        if not os.path.isfile(reg.resolver_ruta(c.get("ruta_audio_wav") or ""))
    ]
    if len(audios_faltantes) == len(casos):
        print("❌ Ninguno de los casos tiene archivo .wav grabado todavía. Ejecuta primero --grabar-audios.")
        return
    if audios_faltantes:
        print(f"⚠️ Faltan {len(audios_faltantes)} audios ({', '.join(audios_faltantes[:5])}...); se evaluarán los existentes.")

    for nombre_modelo in modelos:
        if reemplazar_previos:
            borrados = reg.limpiar_m1_modelo(nombre_modelo)
            if borrados:
                print(f"🧹 Eliminados {borrados} registros previos de '{nombre_modelo}'.")

        print(f"\n{'=' * 70}\n🎙️ BENCHMARK MÓDULO 1 — Faster-Whisper ({nombre_modelo}, INT8 en CPU)\n{'=' * 70}")
        gc.collect()
        t_load0 = time.perf_counter()
        mod1 = CapturaMultimodal(
            modo_camara="test",
            modo_audio="test",
            modelo_whisper=nombre_modelo,
            cargar_whisper=True,
        )
        cold_start_s = round(time.perf_counter() - t_load0, 3)
        print(f"⏱️ Cold start ({nombre_modelo}): {cold_start_s} s | RAM residente: {_memoria_ram_mb()} MB")

        for c in casos:
            ruta_wav = reg.resolver_ruta(c.get("ruta_audio_wav") or "")
            if not os.path.isfile(ruta_wav):
                continue

            for rep in range(1, repeticiones + 1):
                if psutil is not None:
                    psutil.cpu_percent(interval=None)
                t0 = time.perf_counter()
                texto = mod1.transcribir_voz(ruta_wav)
                latencia_s = round(time.perf_counter() - t0, 4)
                cpu_pct = round(psutil.cpu_percent(interval=None), 1) if psutil is not None else None
                ram_mb = _memoria_ram_mb()

                w = calcular_wer(c["orden_referencia"], texto)
                reg.registrar_m1({
                    "id_caso": c["id_caso"],
                    "repeticion": rep,
                    "modelo_whisper": nombre_modelo,
                    "compute_type": "int8",
                    "archivo_wav": os.path.relpath(ruta_wav, DIRECTORIO_BASE),
                    "orden_referencia": c["orden_referencia"],
                    "orden_transcrita": texto,
                    "S": w["S"],
                    "I": w["I"],
                    "D": w["D"],
                    "N": w["N"],
                    "wer_pct": w["wer_pct"],
                    "exactitud_pct": w["exactitud_pct"],
                    "latencia_s": latencia_s,
                    "cold_start_s": cold_start_s if rep == 1 else None,
                    "ram_mb": ram_mb,
                    "cpu_pct": cpu_pct,
                })
                print(
                    f"  [{nombre_modelo:5s} | {c['id_caso']} | r{rep}] "
                    f"WER={w['wer_pct']:5.1f}% (S={w['S']} I={w['I']} D={w['D']}/N={w['N']}) | "
                    f"t={latencia_s:.3f}s | \"{texto}\""
                )

        del mod1
        gc.collect()

    imprimir_resumen_m1(reg)


# =====================================================================
# FASES POSTERIORES (M2, M3, M4 Y E2E — SE MANTIENEN LISTAS PARA SIGUIENTES PASOS)
# =====================================================================
def ejecutar_benchmark_m2(
    reg: RegistradorExperimentos,
    url_colab: str,
    etiqueta_modelo: str,
    usar_transcripcion: Optional[str] = "small",
    casos_filtro: Optional[List[str]] = None,
    timeout_inf: int = 150,
):
    url = url_colab.rstrip("/")
    try:
        r_h = requests.get(f"{url}/health", timeout=10)
        r_h.raise_for_status()
        salud = r_h.json()
        print(f"✅ Módulo 2 en línea: {salud}")
    except Exception as e:
        raise ConnectionError(f"No se pudo conectar a {url}/health: {e}") from e

    casos = reg.obtener_casos(casos_filtro)
    print(f"\n🧠 BENCHMARK MÓDULO 2 — Modelo: {etiqueta_modelo} ({len(casos)} casos)")

    for c in casos:
        ruta_img = reg.resolver_ruta(c["ruta_imagen"])
        if not os.path.isfile(ruta_img):
            print(f"⚠️ {c['id_caso']}: no existe la imagen '{ruta_img}'. Se omite.")
            continue

        orden_txt = None
        origen_orden = "referencia"
        if usar_transcripcion:
            orden_txt = reg.obtener_ultima_transcripcion(c["id_caso"], modelo_whisper=usar_transcripcion)
            if orden_txt:
                origen_orden = f"whisper_{usar_transcripcion}"
        if not orden_txt:
            orden_txt = c["orden_referencia"]

        id_tx = str(uuid.uuid4())
        id_prueba_srv = f"{c['id_caso']}_{id_tx[:8]}"
        mime = mimetypes.guess_type(ruta_img)[0] or "image/jpeg"

        img_cv = cv2.imread(ruta_img)
        h_nat, w_nat = img_cv.shape[:2] if img_cv is not None else (0, 0)

        t0 = time.perf_counter()
        try:
            with open(ruta_img, "rb") as f_img:
                resp = requests.post(
                    f"{url}/inferir",
                    files={"imagen": (os.path.basename(ruta_img), f_img, mime)},
                    data={"instruccion": orden_txt, "id_prueba": id_prueba_srv},
                    timeout=(10, timeout_inf),
                )
            round_trip = round(time.perf_counter() - t0, 3)
        except Exception as e:
            round_trip = round(time.perf_counter() - t0, 3)
            reg.registrar_m2({
                "id_tx": id_tx,
                "id_caso": c["id_caso"],
                "modelo_vlm": etiqueta_modelo,
                "precision": salud.get("precision"),
                "gpu_colab": salud.get("gpu"),
                "resolucion_nativa": f"{w_nat}x{h_nat}",
                "orden_usada": orden_txt,
                "origen_orden": origen_orden,
                "status_m2": "error_http",
                "json_valido": 0,
                "sin_colision_logica": 0,
                "t_roundtrip_s": round_trip,
                "error_detalle": str(e),
            })
            print(f"❌ [{c['id_caso']}] Error de red/timeout: {e}")
            continue

        if resp.status_code != 200:
            reg.registrar_m2({
                "id_tx": id_tx,
                "id_caso": c["id_caso"],
                "modelo_vlm": etiqueta_modelo,
                "precision": salud.get("precision"),
                "gpu_colab": salud.get("gpu"),
                "resolucion_nativa": f"{w_nat}x{h_nat}",
                "orden_usada": orden_txt,
                "origen_orden": origen_orden,
                "status_m2": f"http_{resp.status_code}",
                "json_valido": 0,
                "sin_colision_logica": 0,
                "t_roundtrip_s": round_trip,
                "error_detalle": resp.text[:400],
            })
            print(f"❌ [{c['id_caso']}] HTTP {resp.status_code}")
            continue

        cuerpo = resp.json()
        status = cuerpo.get("status", "desconocido")
        plan_uv = cuerpo.get("json_robot")
        t_inf = cuerpo.get("t_inferencia_s")
        t_red = round(round_trip - float(t_inf), 3) if t_inf is not None else None
        errores_plan = cuerpo.get("errores") or []

        json_valido = 1 if (plan_uv is not None and status != "error_json") else 0
        sin_colision = 1 if status == "success" else 0
        espera_rechazo = int(c.get("espera_rechazo") or 0)
        rechazo_ok = None
        if espera_rechazo == 1:
            rechazo_ok = 1 if status in ("orden_rechazada", "plan_invalido") else 0

        ruta_json = None
        if plan_uv is not None:
            if "resolucion_nativa" not in plan_uv and w_nat > 0:
                plan_uv["resolucion_nativa"] = [w_nat, h_nat]
            nombre_json = f"{_limpiar_slug(c['id_caso'])}_{_limpiar_slug(etiqueta_modelo)}_{id_tx[:8]}_uv.json"
            ruta_json = os.path.join(DIR_PLANES, nombre_json)
            with open(ruta_json, "w", encoding="utf-8") as fj:
                json.dump(plan_uv, fj, indent=2, ensure_ascii=False)

        ruta_ev = guardar_imagen_ruta_evidencia(
            ruta_imagen_origen=ruta_img,
            plan=plan_uv,
            id_caso=c["id_caso"],
            modelo_vlm=etiqueta_modelo,
            id_tx=id_tx,
            status_m2=status,
        )

        res_vit = cuerpo.get("resolucion_grid_vit") or salud.get("resolucion_vit")
        res_vit_txt = f"{res_vit[0]}x{res_vit[1]}" if isinstance(res_vit, list) and len(res_vit) == 2 else str(res_vit or "")

        reg.registrar_m2({
            "id_tx": id_tx,
            "id_caso": c["id_caso"],
            "modelo_vlm": etiqueta_modelo,
            "precision": cuerpo.get("precision") or salud.get("precision"),
            "gpu_colab": cuerpo.get("gpu") or salud.get("gpu"),
            "resolucion_nativa": f"{w_nat}x{h_nat}",
            "resolucion_vit": res_vit_txt,
            "orden_usada": orden_txt,
            "origen_orden": origen_orden,
            "status_m2": status,
            "json_valido": json_valido,
            "sin_colision_logica": sin_colision,
            "rechazo_correcto": rechazo_ok,
            "n_subtareas": len((plan_uv or {}).get("plan_subtareas", [])),
            "tokens_generados": cuerpo.get("tokens_generados"),
            "truncado": 1 if cuerpo.get("truncado") else 0,
            "vram_base_gb": cuerpo.get("vram_base_gb") or salud.get("vram_base_gb"),
            "vram_pico_gb": cuerpo.get("pico_vram_gb"),
            "t_inferencia_s": t_inf,
            "t_red_s": t_red,
            "t_roundtrip_s": round_trip,
            "ruta_json_plan": os.path.relpath(ruta_json, DIRECTORIO_BASE) if ruta_json else None,
            "ruta_img_anotada": os.path.relpath(ruta_ev, DIRECTORIO_BASE) if ruta_ev else None,
            "ruta_evidencia_colab": cuerpo.get("ruta_evidencia_colab"),
            "error_detalle": " | ".join(errores_plan) if errores_plan else (
                (plan_uv or {}).get("motivo_error") if status == "orden_rechazada" else None
            ),
        })
        print(
            f"  [{c['id_caso']} | {etiqueta_modelo}] status={status} | "
            f"pasos={len((plan_uv or {}).get('plan_subtareas', []))} | "
            f"t_inf={t_inf}s | red={t_red}s | pico_VRAM={cuerpo.get('pico_vram_gb')} GB | "
            f"img={os.path.basename(ruta_ev) if ruta_ev else '-'}"
        )


def ejecutar_auditoria_m3(reg: RegistradorExperimentos, ruta_validacion_ext: Optional[str] = None):
    import calibracion_mesa as cal_mesa

    datos = cal_mesa.cargar_datos_calibracion()
    diag = cal_mesa.calcular_homografia_y_diagnostico(datos["puntos"])
    if not diag["ok"]:
        raise ValueError(f"Calibración inválida en Módulo 3: {diag['error_msg']}")

    lote = datetime.now().strftime("CAL_%Y%m%d_%H%M%S")
    d_niryo = json.dumps(datos["desfases_robot"].get("Niryo"))
    d_dobot = json.dumps(datos["desfases_robot"].get("Dobot"))

    print(f"\n📐 AUDITORÍA MÓDULO 3 — {datos['origen_archivo']} | RMS={diag['error_rms_mm']} mm | Máx={diag['error_max_mm']} mm")
    for det in diag["detalle_puntos"]:
        reg.registrar_m3_punto({
            "lote_calibracion": lote,
            "origen_archivo": datos["origen_archivo"],
            "tipo_punto": "calibracion",
            "nro_punto": det["nro"],
            "referencia": det["referencia"],
            "u_px": det["u"],
            "v_px": det["v"],
            "x_medido_mm": det["x_medido"],
            "y_medido_mm": det["y_medido"],
            "x_calc_mm": det["x_calc"],
            "y_calc_mm": det["y_calc"],
            "error_mm": det["error_mm"],
            "alerta_5mm": 1 if det["alerta"] else 0,
            "rms_global_mm": diag["error_rms_mm"],
            "max_global_mm": diag["error_max_mm"],
            "desfase_niryo": d_niryo,
            "desfase_dobot": d_dobot,
        })
        print(f"  #{det['nro']} {det['referencia']:16s} | err = {det['error_mm']:.2f} mm")

    if ruta_validacion_ext and os.path.isfile(ruta_validacion_ext):
        with open(ruta_validacion_ext, "r", encoding="utf-8") as fv:
            pts_val = json.load(fv)
        errores_val = []
        for idx, p in enumerate(pts_val, start=1):
            ev = cal_mesa.evaluar_pixel(diag["H"], p["u"], p["v"], datos["desfases_robot"])
            err = round(float(np.hypot(p["x_frente"] - ev["x_frente_mm"], p["y_frente"] - ev["y_frente_mm"])), 2)
            errores_val.append(err)
            reg.registrar_m3_punto({
                "lote_calibracion": lote,
                "origen_archivo": os.path.basename(ruta_validacion_ext),
                "tipo_punto": "validacion_independiente",
                "nro_punto": idx,
                "referencia": p.get("referencia", f"Val_{idx}"),
                "u_px": float(p["u"]),
                "v_px": float(p["v"]),
                "x_medido_mm": float(p["x_frente"]),
                "y_medido_mm": float(p["y_frente"]),
                "x_calc_mm": ev["x_frente_mm"],
                "y_calc_mm": ev["y_frente_mm"],
                "error_mm": err,
                "alerta_5mm": 1 if err > cal_mesa.UMBRAL_ERROR_ALERTA_MM else 0,
                "rms_global_mm": None,
                "max_global_mm": None,
                "desfase_niryo": d_niryo,
                "desfase_dobot": d_dobot,
            })
            print(f"  [VAL #{idx}] {p.get('referencia', f'Val_{idx}'):14s} | err = {err:.2f} mm")
        if errores_val:
            rms_val = round(float(np.sqrt(np.mean(np.square(errores_val)))), 2)
            print(f"  -> Validación independiente: RMS = {rms_val} mm | Máx = {max(errores_val):.2f} mm")


def ejecutar_replay_m4_simulacion(
    reg: RegistradorExperimentos,
    tipo_robot: str,
    modelo_vlm: str,
    casos_filtro: Optional[List[str]] = None,
    ensayo: bool = False,
    pausar_cada_caso: bool = False,
):
    import modulo3
    from modulo4_control import ModuloControlRobot

    modulo3.recargar_calibracion()
    casos = reg.obtener_casos(casos_filtro)
    print(f"\n🤖 REPLAY MODULAR M3->M4 EN SIMULACIÓN | Robot: {tipo_robot} | Planes de: {modelo_vlm} ({len(casos)} casos)")

    mod4 = ModuloControlRobot(modo_simulacion=True, tipo_robot=tipo_robot)
    try:
        for c in casos:
            m2 = reg.obtener_ultimo_m2_por_caso(c["id_caso"], modelo_vlm=modelo_vlm)
            if m2 is None:
                print(f"⚠️ {c['id_caso']}: no hay registro previo en pruebas_m2_vlm para '{modelo_vlm}'. Se omite.")
                continue

            if m2["status_m2"] != "success" or not m2.get("ruta_json_plan"):
                es_rechazo_ok = int(c.get("espera_rechazo") or 0) == 1 and m2["status_m2"] in ("orden_rechazada", "plan_invalido")
                reg.registrar_m4({
                    "id_tx": m2["id_tx"],
                    "id_caso": c["id_caso"],
                    "id_m2_origen": m2["id_registro"],
                    "modo_ejecucion": "modular_replay",
                    "tipo_robot": tipo_robot,
                    "modelo_vlm": modelo_vlm,
                    "tipo_tarea": c["tipo_tarea"],
                    "origen_orden": m2["origen_orden"],
                    "ik_plan_ok": 0,
                    "ik_fallo_en": None,
                    "exito_simulacion": 1 if es_rechazo_ok else 0,
                    "motivo_aborto": f"m2_{m2['status_m2']}",
                    "t_vlm_s": m2.get("t_inferencia_s"),
                    "t_red_s": m2.get("t_red_s"),
                    "ruta_img_anotada": m2.get("ruta_img_anotada"),
                    "observaciones": "Rechazo controlado correcto en M2" if es_rechazo_ok else f"Abortado antes de M3/M4: {m2.get('error_detalle')}",
                })
                print(f"  [{c['id_caso']} | {tipo_robot}] M2={m2['status_m2']} (rechazo_ok={es_rechazo_ok})")
                continue

            ruta_uv = reg.resolver_ruta(m2["ruta_json_plan"])
            with open(ruta_uv, "r", encoding="utf-8") as fj:
                plan_uv = json.load(fj)

            if pausar_cada_caso:
                input(f"\n[{c['id_caso']} | {tipo_robot}] Resetea escena en RoboDK si corresponde y presiona ENTER...")

            t_m3_0 = time.perf_counter()
            plan_mm = modulo3.convertir_plan(plan_uv, estricto=False, tipo_robot=tipo_robot)
            t_m3_s = round(time.perf_counter() - t_m3_0, 4)

            nombre_mm = f"{_limpiar_slug(c['id_caso'])}_{_limpiar_slug(modelo_vlm)}_{_limpiar_slug(tipo_robot)}_{m2['id_tx'][:8]}_mm.json"
            ruta_mm = os.path.join(DIR_PLANES, nombre_mm)
            with open(ruta_mm, "w", encoding="utf-8") as fmm:
                json.dump(plan_mm, fmm, indent=2, ensure_ascii=False)

            subtareas = plan_mm.get("plan_subtareas", [])
            t_ik_0 = time.perf_counter()
            fallos_ik = []
            for st in subtareas:
                paso = st.get("paso", "?")
                yaw = float(st.get("angulo_yaw_grados", 0.0))
                for etq, clv in (("origen", "origen_robot_mm"), ("destino", "destino_robot_mm")):
                    x, y = st[clv]
                    res = mod4.validar_punto(x, y, yaw)
                    if not res["ok"]:
                        fallos_ik.append(f"P{paso}_{etq}({res['fallo_en']})")
            t_ik_s = round(time.perf_counter() - t_ik_0, 4)
            ik_ok = 1 if not fallos_ik else 0

            exito = 0
            motivo = ""
            t_robot_s = 0.0

            if ik_ok and not ensayo:
                t_rob_0 = time.perf_counter()
                exito_seq = True
                for st in subtareas:
                    ox, oy = st["origen_robot_mm"]
                    dx, dy = st["destino_robot_mm"]
                    yaw = float(st.get("angulo_yaw_grados", 0.0))
                    if not mod4.agarrar(ox, oy, yaw_grados=yaw):
                        exito_seq = False
                        motivo = f"agarrar_{mod4.motivo_aborto}"
                        break
                    if not mod4.soltar(dx, dy, yaw_grados=yaw):
                        exito_seq = False
                        motivo = f"soltar_{mod4.motivo_aborto}"
                        break
                    if not mod4.ir_a_home():
                        exito_seq = False
                        motivo = f"home_{mod4.motivo_aborto}"
                        break
                t_robot_s = round(time.perf_counter() - t_rob_0, 3)
                exito = 1 if exito_seq else 0
            elif ik_ok and ensayo:
                exito = 1
                motivo = "ensayo_ik_ok"
            else:
                motivo = "ik_inalcanzable"

            cur_w = reg.conn.execute(
                "SELECT AVG(latencia_s) AS t FROM pruebas_m1_stt WHERE id_caso = ? AND modelo_whisper = 'small'",
                (c["id_caso"],),
            ).fetchone()
            t_w_ref = round(float(cur_w["t"]), 3) if cur_w and cur_w["t"] is not None else 0.0
            t_total_est = round(
                t_w_ref + float(m2.get("t_roundtrip_s") or 0.0) + t_m3_s + t_ik_s + t_robot_s, 3
            )

            reg.registrar_m4({
                "id_tx": m2["id_tx"],
                "id_caso": c["id_caso"],
                "id_m2_origen": m2["id_registro"],
                "modo_ejecucion": "modular_replay",
                "tipo_robot": tipo_robot,
                "modelo_vlm": modelo_vlm,
                "tipo_tarea": c["tipo_tarea"],
                "origen_orden": m2["origen_orden"],
                "ik_plan_ok": ik_ok,
                "ik_fallo_en": "; ".join(fallos_ik) if fallos_ik else None,
                "exito_simulacion": exito,
                "motivo_aborto": motivo or None,
                "t_whisper_s": t_w_ref,
                "t_vlm_s": m2.get("t_inferencia_s"),
                "t_red_s": m2.get("t_red_s"),
                "t_m3_s": t_m3_s,
                "t_ik_s": t_ik_s,
                "t_robot_s": t_robot_s,
                "t_total_s": t_total_est,
                "ruta_plan_mm_json": os.path.relpath(ruta_mm, DIRECTORIO_BASE),
                "ruta_img_anotada": m2.get("ruta_img_anotada"),
            })
            print(
                f"  [{c['id_caso']} | {tipo_robot}] IK={'OK' if ik_ok else 'FALLO'} | "
                f"Sim={'EXITO' if exito else 'FALLO'} ({motivo or 'ok'}) | "
                f"t_m3={t_m3_s}s t_ik={t_ik_s}s t_rob={t_robot_s}s"
            )
    finally:
        mod4.cerrar()


def ejecutar_ciclos_e2e(
    reg: RegistradorExperimentos,
    url_colab: str,
    tipo_robot: str,
    etiqueta_modelo: str,
    casos_filtro: List[str],
    pausar_cada_caso: bool = True,
):
    import modulo1_captura
    from communicationNode import CommunicationNode

    casos = reg.obtener_casos(casos_filtro)
    print(f"\n🔄 CICLOS COMPLETOS END-TO-END | Robot: {tipo_robot} | Modelo: {etiqueta_modelo} ({len(casos)} casos)")

    nodo = CommunicationNode(
        url_colab=url_colab,
        modo_camara="test",
        modo_simulacion=True,
        tipo_robot=tipo_robot,
    )
    try:
        if not nodo.verificar_estado_modulo2():
            raise ConnectionError(f"Módulo 2 inalcanzable en {url_colab}")

        for c in casos:
            ruta_img = reg.resolver_ruta(c["ruta_imagen"])
            ruta_wav = reg.resolver_ruta(c.get("ruta_audio_wav") or "")
            if not os.path.isfile(ruta_img) or not os.path.isfile(ruta_wav):
                print(f"⚠️ {c['id_caso']}: falta imagen ('{ruta_img}') o audio ('{ruta_wav}'). Se omite.")
                continue

            if pausar_cada_caso:
                input(f"\n[E2E {c['id_caso']} | {tipo_robot}] Resetea escena en RoboDK y presiona ENTER...")

            modulo1_captura.RUTA_TEST_IMAGEN = ruta_img
            modulo1_captura.RUTA_TEST_AUDIO = ruta_wav

            id_tx = str(uuid.uuid4())
            nodo.reset_metricas()
            t_total0 = time.perf_counter()
            exito = False
            plan_mm = None
            plan_uv = None
            ik_ok = 0

            try:
                sobre_1_2 = nodo.recolectar_desde_modulo1(id_tx)
                sobre_2_3 = nodo.transmitir_m1_a_m2(sobre_1_2)
                plan_uv = sobre_2_3.payload
                sobre_3_4 = nodo.transmitir_m2_a_m3(sobre_2_3)
                plan_mm = sobre_3_4.payload
                exito = nodo.transmitir_m3_a_m4(sobre_3_4, ensayo=False)
                ik_ok = 1 if ("Plan rechazado ANTES de mover el robot" not in (nodo.ultimo_error or "")) else 0
            except Exception as e:
                nodo.ultimo_error = str(e)
            t_total_s = round(time.perf_counter() - t_total0, 3)

            ruta_ev = guardar_imagen_ruta_evidencia(
                ruta_imagen_origen=ruta_img,
                plan=plan_uv,
                id_caso=f"E2E_{c['id_caso']}_{tipo_robot}",
                modelo_vlm=etiqueta_modelo,
                id_tx=id_tx,
                status_m2="success" if plan_uv else "error",
            )
            ruta_mm = None
            if plan_mm is not None:
                nombre_mm = f"E2E_{_limpiar_slug(c['id_caso'])}_{_limpiar_slug(tipo_robot)}_{id_tx[:8]}_mm.json"
                ruta_mm = os.path.join(DIR_PLANES, nombre_mm)
                with open(ruta_mm, "w", encoding="utf-8") as fmm:
                    json.dump(plan_mm, fmm, indent=2, ensure_ascii=False)

            m = nodo.metricas
            reg.registrar_m4({
                "id_tx": id_tx,
                "id_caso": c["id_caso"],
                "id_m2_origen": None,
                "modo_ejecucion": "ciclo_completo_e2e",
                "tipo_robot": tipo_robot,
                "modelo_vlm": etiqueta_modelo,
                "tipo_tarea": c["tipo_tarea"],
                "origen_orden": "voz_wav_reutilizado",
                "ik_plan_ok": ik_ok,
                "ik_fallo_en": nodo.ultimo_error if not ik_ok else None,
                "exito_simulacion": 1 if exito else 0,
                "motivo_aborto": None if exito else (nodo.ultimo_error or "error"),
                "t_whisper_s": m.get("latencia_whisper_s"),
                "t_vlm_s": m.get("inferencia_vlm_s"),
                "t_red_s": m.get("red_s"),
                "t_m3_s": m.get("modulo3_s"),
                "t_ik_s": m.get("validacion_plan_s"),
                "t_robot_s": m.get("robot_s"),
                "t_total_s": t_total_s,
                "ruta_plan_mm_json": os.path.relpath(ruta_mm, DIRECTORIO_BASE) if ruta_mm else None,
                "ruta_img_anotada": os.path.relpath(ruta_ev, DIRECTORIO_BASE) if ruta_ev else None,
            })
            print(f"  [E2E {c['id_caso']} | {tipo_robot}] exito={exito} | total={t_total_s}s | metricas={m}")
    finally:
        nodo.cerrar()


# =====================================================================
# CLI
# =====================================================================
def main():
    p = argparse.ArgumentParser(description="Registrador experimental SQLite/CSV para Tesis (Cap. 3)")
    p.add_argument("--db", default=RUTA_DB_DEFECTO, help="Ruta del archivo SQLite")
    p.add_argument("--init-catalogo", action="store_true", help="Crea plantilla catalogo_pruebas.csv (5x6=30 casos)")
    p.add_argument("--importar-catalogo", action="store_true", help="Sincroniza catalogo_pruebas.csv en SQLite")
    p.add_argument("--sobrescribir", action="store_true", help="Permite sobrescribir catálogo, audios o corridas previas")
    p.add_argument("--grabar-audios", action="store_true", help="Graba los .wav reutilizables por id_caso (solo micro)")
    p.add_argument("--duracion-audio", type=int, default=8, help="Duración por defecto de grabación de voz (s)")
    p.add_argument("--eval-m1", action="store_true", help="Ejecuta benchmark de Faster-Whisper (KPI 1)")
    p.add_argument("--resumen-m1", action="store_true", help="Imprime la tabla resumen de KPI 1 en consola")
    p.add_argument("--modelos-whisper", nargs="+", default=["tiny", "base", "small"])
    p.add_argument("--repeticiones", type=int, default=3)
    p.add_argument("--eval-m2", action="store_true", help="Ejecuta benchmark del Módulo 2 en Colab (KPI 2)")
    p.add_argument("--url-colab", default=os.environ.get("COLAB_URL", "http://100.68.131.58:8000"))
    p.add_argument("--modelo-vlm", default="Qwen3-VL-4B")
    p.add_argument("--usar-referencia", action="store_true", help="En --eval-m2 usa texto de referencia en lugar de Whisper small")
    p.add_argument("--eval-m3", action="store_true", help="Registra diagnóstico de calibracion_modulo3.json (KPI 3)")
    p.add_argument("--puntos-validacion", default=None, help="JSON opcional con puntos independientes para M3")
    p.add_argument("--eval-m4", action="store_true", help="Ejecuta replay modular M3->M4 en RoboDK (KPI 4)")
    p.add_argument("--eval-e2e", action="store_true", help="Ejecuta ciclos completos de inicio a fin en RoboDK")
    p.add_argument("--robot", choices=["Niryo", "Dobot"], default="Niryo")
    p.add_argument("--ensayo", action="store_true", help="En --eval-m4 valida IK sin mover el robot")
    p.add_argument("--pausa", action="store_true", help="Pausa antes de cada caso para resetear escena en RoboDK")
    p.add_argument("--casos", nargs="+", default=None, help="Lista de id_caso específicos (ej. E01_P01 E02_P01)")
    p.add_argument("--exportar", action="store_true", help="Exporta todas las tablas y resúmenes KPI a CSV")

    args = p.parse_args()
    reg = RegistradorExperimentos(ruta_db=args.db)
    try:
        if args.init_catalogo:
            reg.generar_plantilla_catalogo_csv(sobrescribir=args.sobrescribir)
        if args.importar_catalogo:
            reg.importar_catalogo_csv()
        if args.grabar_audios:
            ejecutar_grabacion_audios(
                reg,
                duracion=args.duracion_audio,
                sobrescribir=args.sobrescribir,
                casos_filtro=args.casos,
            )
        if args.eval_m1:
            ejecutar_benchmark_m1(
                reg,
                modelos=args.modelos_whisper,
                repeticiones=args.repeticiones,
                casos_filtro=args.casos,
                reemplazar_previos=args.sobrescribir,
            )
        if args.resumen_m1:
            imprimir_resumen_m1(reg)
        if args.eval_m2:
            ejecutar_benchmark_m2(
                reg,
                url_colab=args.url_colab,
                etiqueta_modelo=args.modelo_vlm,
                usar_transcripcion=None if args.usar_referencia else "small",
                casos_filtro=args.casos,
            )
        if args.eval_m3:
            ejecutar_auditoria_m3(reg, ruta_validacion_ext=args.puntos_validacion)
        if args.eval_m4:
            ejecutar_replay_m4_simulacion(
                reg,
                tipo_robot=args.robot,
                modelo_vlm=args.modelo_vlm,
                casos_filtro=args.casos,
                ensayo=args.ensayo,
                pausar_cada_caso=args.pausa,
            )
        if args.eval_e2e:
            casos_e2e = args.casos or ["E01_P01", "E02_P01", "E03_P01", "E04_P01", "E05_P01"]
            ejecutar_ciclos_e2e(
                reg,
                url_colab=args.url_colab,
                tipo_robot=args.robot,
                etiqueta_modelo=args.modelo_vlm,
                casos_filtro=casos_e2e,
                pausar_cada_caso=args.pausa,
            )
        if args.exportar:
            reg.exportar_todo()
    finally:
        reg.cerrar()


if __name__ == "__main__":
    main()
