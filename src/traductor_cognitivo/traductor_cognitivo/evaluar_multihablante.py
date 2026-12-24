#!/usr/bin/env python3
"""
Evaluador multi-hablante para el Módulo 1 (Faster-Whisper: tiny, base, small).

Qué hace:
1. Lee los archivos .zip descargados en registro_experimentos/Audios_zip/ SIN modificar
   los originales ni alterar experimentos_tesis.db.
2. Anonimiza automáticamente cada participante externo como H01..H09 (orden alfabético
   determinista de los .zip) y reserva H00 para los 30 audios originales del autor en
   registro_experimentos/audios/ (10 hablantes totales = 300 audios únicos).
3. Descomprime y valida cada WAV (16 kHz, 16 bits, mono) en
   registro_experimentos/audios_multihablante/H01..H09/.
4. Guarda el mapa de correspondencia privada SOLO en
   registro_experimentos/audios_multihablante/_mapa_privado_NO_PUBLICAR.csv
   (ningún CSV de exportación contiene nombres reales).
5. Evalúa tiny, base y small (INT8 en CPU, beam_size=5, language='es') usando
   CapturaMultimodal de modulo1_captura.py, con guardado progresivo (reanudable).
6. Exporta tablas consolidadas en registro_experimentos/exportaciones_multihablante/.

Uso típico (desde ~/tesis_ws/src/traductor_cognitivo/traductor_cognitivo/):
    python evaluar_multihablante.py
    python evaluar_multihablante.py --solo-preparar
    python evaluar_multihablante.py --modelos tiny base small --repeticiones 1
"""

import argparse
import csv
import gc
import glob
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
import wave
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
try:
    import psutil
except ImportError:
    psutil = None

# Catálogo de respaldo (30 órdenes oficiales de casos_prueba.csv)
CASOS_RESPALDO = {
  "E01_P01": {
    "escenario_id": "E01",
    "orden_referencia": "Mueve el cubo azul de la izquierda hacia el recuadro azul.",
    "tipo_tarea": "mover"
  },
  "E01_P02": {
    "escenario_id": "E01",
    "orden_referencia": "Coloca el cubo rojo superior dentro del recuadro azul.",
    "tipo_tarea": "mover"
  },
  "E01_P03": {
    "escenario_id": "E01",
    "orden_referencia": "Lleva el cubo rojo inferior hacia el recuadro azul de la derecha.",
    "tipo_tarea": "mover"
  },
  "E01_P04": {
    "escenario_id": "E01",
    "orden_referencia": "Agarra el cubo azul y colócalo en el espacio libre del centro.",
    "tipo_tarea": "mover"
  },
  "E01_P05": {
    "escenario_id": "E01",
    "orden_referencia": "Intercambia el cubo azul de la izquierda con el cubo rojo inferior usando el centro como pivote.",
    "tipo_tarea": "intercambiar"
  },
  "E01_P06": {
    "escenario_id": "E01",
    "orden_referencia": "Intercambia de posición el cubo rojo superior con el cubo rojo inferior usando un espacio libre.",
    "tipo_tarea": "intercambiar"
  },
  "E02_P01": {
    "escenario_id": "E02",
    "orden_referencia": "Mueve el cubo verde hacia el espacio libre del centro de la mesa.",
    "tipo_tarea": "mover"
  },
  "E02_P02": {
    "escenario_id": "E02",
    "orden_referencia": "Coloca el cubo amarillo en la zona libre superior derecha.",
    "tipo_tarea": "mover"
  },
  "E02_P03": {
    "escenario_id": "E02",
    "orden_referencia": "Lleva el cubo azul hacia el centro inferior de la mesa.",
    "tipo_tarea": "mover"
  },
  "E02_P04": {
    "escenario_id": "E02",
    "orden_referencia": "Intercambia el cubo verde con el cubo amarillo usando el centro como pivote.",
    "tipo_tarea": "intercambiar"
  },
  "E02_P05": {
    "escenario_id": "E02",
    "orden_referencia": "Intercambia de posición el cubo azul de la izquierda con el cubo rojo superior.",
    "tipo_tarea": "intercambiar"
  },
  "E02_P06": {
    "escenario_id": "E02",
    "orden_referencia": "Intercambia el cubo verde inferior con el cubo azul usando un punto medio libre.",
    "tipo_tarea": "intercambiar"
  },
  "E03_P01": {
    "escenario_id": "E03",
    "orden_referencia": "Mueve el cubo amarillo hacia la zona de entrega.",
    "tipo_tarea": "mover"
  },
  "E03_P02": {
    "escenario_id": "E03",
    "orden_referencia": "Coloca el cubo azul de la izquierda dentro de la zona de entrega.",
    "tipo_tarea": "mover"
  },
  "E03_P03": {
    "escenario_id": "E03",
    "orden_referencia": "Lleva el cubo rojo superior hacia la zona de entrega.",
    "tipo_tarea": "mover"
  },
  "E03_P04": {
    "escenario_id": "E03",
    "orden_referencia": "Agarra el cubo amarillo y colócalo en el espacio libre central.",
    "tipo_tarea": "mover"
  },
  "E03_P05": {
    "escenario_id": "E03",
    "orden_referencia": "Intercambia el cubo azul con el cubo amarillo usando un espacio libre como pivote.",
    "tipo_tarea": "intercambiar"
  },
  "E03_P06": {
    "escenario_id": "E03",
    "orden_referencia": "Intercambia de posición el cubo rojo superior con el cubo amarillo de la derecha.",
    "tipo_tarea": "intercambiar"
  },
  "E04_P01": {
    "escenario_id": "E04",
    "orden_referencia": "Mueve la botella plástica hacia el espacio libre del centro.",
    "tipo_tarea": "mover"
  },
  "E04_P02": {
    "escenario_id": "E04",
    "orden_referencia": "Lleva la botella plástica hacia la zona libre superior derecha.",
    "tipo_tarea": "mover"
  },
  "E04_P03": {
    "escenario_id": "E04",
    "orden_referencia": "Coloca el cubo rojo inferior en el centro de la mesa.",
    "tipo_tarea": "mover"
  },
  "E04_P04": {
    "escenario_id": "E04",
    "orden_referencia": "Intercambia la botella plástica con el cubo amarillo usando un espacio vacío como pivote.",
    "tipo_tarea": "intercambiar"
  },
  "E04_P05": {
    "escenario_id": "E04",
    "orden_referencia": "Intercambia el cubo rojo inferior con el cubo amarillo de la derecha usando el centro libre.",
    "tipo_tarea": "intercambiar"
  },
  "E04_P06": {
    "escenario_id": "E04",
    "orden_referencia": "Mueve el cubo azul hacia el centro de la mesa.",
    "tipo_tarea": "rechazo_controlado"
  },
  "E05_P01": {
    "escenario_id": "E05",
    "orden_referencia": "Mueve el cubo rojo inferior hacia el espacio libre del centro.",
    "tipo_tarea": "mover"
  },
  "E05_P02": {
    "escenario_id": "E05",
    "orden_referencia": "Coloca el cubo azul de la izquierda en la zona libre superior derecha.",
    "tipo_tarea": "mover"
  },
  "E05_P03": {
    "escenario_id": "E05",
    "orden_referencia": "Lleva el cubo amarillo hacia el centro inferior de la mesa.",
    "tipo_tarea": "mover"
  },
  "E05_P04": {
    "escenario_id": "E05",
    "orden_referencia": "Intercambia de posición el cubo amarillo de la derecha con el cubo azul izquierdo.",
    "tipo_tarea": "intercambiar"
  },
  "E05_P05": {
    "escenario_id": "E05",
    "orden_referencia": "Intercambia el cubo rojo superior con el cubo rojo inferior usando el centro como pivote.",
    "tipo_tarea": "intercambiar"
  },
  "E05_P06": {
    "escenario_id": "E05",
    "orden_referencia": "Apila el cubo azul encima del cubo amarillo.",
    "tipo_tarea": "rechazo_controlado"
  }
}


def normalizar_palabras(texto: str) -> list:
    """Normaliza a minúsculas, conserva tildes/ñ y elimina signos de puntuación."""
    t = unicodedata.normalize("NFC", (texto or "").lower())
    t = re.sub(r"[^\w\sáéíóúüñ]", " ", t)
    return [w for w in t.split() if w]


def calcular_wer_detallado(referencia: str, hipotesis: str) -> dict:
    """Calcula S, I, D, N, WER (%) y exactitud (%) mediante Levenshtein a nivel de palabra."""
    r = normalizar_palabras(referencia)
    h = normalizar_palabras(hipotesis)
    n, m = len(r), len(h)

    # DP con tupla (costo, S, I, D)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, 0, i)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, j, 0)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                c_sub = dp[i - 1][j - 1]
                c_del = dp[i - 1][j]
                c_ins = dp[i][j - 1]
                opciones = [
                    (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3]),
                    (c_del[0] + 1, c_del[1], c_del[2], c_del[3] + 1),
                    (c_ins[0] + 1, c_ins[1], c_ins[2] + 1, c_ins[3]),
                ]
                dp[i][j] = min(opciones, key=lambda x: x[0])

    dist, s, ins, d = dp[n][m]
    wer_pct = (dist / n * 100.0) if n > 0 else 0.0
    exact_pct = max(0.0, 100.0 - wer_pct)
    return {
        "S": int(s),
        "I": int(ins),
        "D": int(d),
        "N": int(n),
        "wer_pct": round(wer_pct, 2),
        "exactitud_pct": round(exact_pct, 2),
    }


def inspeccionar_wav(ruta_wav: str) -> dict:
    """Lee parámetros básicos del encabezado WAV sin cargar librerías externas."""
    try:
        with wave.open(ruta_wav, "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth() * 8
            sr = wf.getframerate()
            frames = wf.getnframes()
            dur = frames / float(sr) if sr > 0 else 0.0
        return {
            "wav_ok": True,
            "canales": ch,
            "bits": sw,
            "sample_rate_hz": sr,
            "duracion_wav_s": round(dur, 2),
        }
    except Exception as e:
        return {
            "wav_ok": False,
            "canales": None,
            "bits": None,
            "sample_rate_hz": None,
            "duracion_wav_s": None,
            "error_wav": str(e),
        }


def cargar_catalogo_referencia(ruta_catalogo: str = None) -> dict:
    """Carga las 30 órdenes de referencia desde CSV si existe, o usa el respaldo embebido."""
    candidatos = [
        ruta_catalogo,
        "registro_experimentos/catalogo_pruebas.csv",
        "registro_experimentos/exportaciones/casos_prueba.csv",
        "casos_prueba.csv",
    ]
    for path in candidatos:
        if path and os.path.isfile(path):
            df = pd.read_csv(path)
            if "id_caso" in df.columns and "orden_referencia" in df.columns:
                out = {}
                for _, r in df.iterrows():
                    cid = str(r["id_caso"]).strip()
                    out[cid] = {
                        "escenario_id": str(r.get("escenario_id", cid[:3])).strip(),
                        "orden_referencia": str(r["orden_referencia"]).strip(),
                        "tipo_tarea": str(r.get("tipo_tarea", "")).strip(),
                    }
                if len(out) >= 30:
                    return out
    return CASOS_RESPALDO


def extraer_id_caso(nombre_archivo: str) -> str:
    """Extrae E01_P01..E05_P06 desde cualquier nombre de archivo WAV."""
    m = re.search(r"(E0[1-5]_P0[1-6])", nombre_archivo, re.IGNORECASE)
    return m.group(1).upper() if m else None


def preparar_hablantes(
    dir_zips: str,
    dir_destino: str,
    dir_audios_h00: str,
    catalogo: dict,
    incluir_h00: bool = True,
) -> tuple:
    """
    Descomprime y anonimiza los .zip externos como H01..H0N y registra H00 (autor).
    Retorna (df_manifest, df_metadatos_anonimos, df_mapa_privado).
    """
    os.makedirs(dir_destino, exist_ok=True)
    zips = sorted(glob.glob(os.path.join(dir_zips, "*.zip")))

    filas_manifest = []
    filas_meta = []
    filas_mapa = []

    # 1. H00 (audios originales del autor, sin mover ni copiar si ya existen)
    if incluir_h00:
        if os.path.isdir(dir_audios_h00):
            encontrados_h00 = 0
            for cid in sorted(catalogo.keys()):
                wav_path = os.path.join(dir_audios_h00, f"{cid}.wav")
                if os.path.isfile(wav_path):
                    info_w = inspeccionar_wav(wav_path)
                    filas_manifest.append({
                        "hablante_id": "H00",
                        "grupo_hablante": "autor_base",
                        "id_caso": cid,
                        "escenario_id": catalogo[cid]["escenario_id"],
                        "tipo_tarea": catalogo[cid]["tipo_tarea"],
                        "orden_referencia": catalogo[cid]["orden_referencia"],
                        "ruta_wav": wav_path,
                        "duracion_wav_s": info_w["duracion_wav_s"],
                        "sample_rate_hz": info_w["sample_rate_hz"],
                        "canales": info_w["canales"],
                        "bits": info_w["bits"],
                        "wav_ok": info_w["wav_ok"],
                        "rms": np.nan,
                        "pico": np.nan,
                        "avisos_grabacion": "",
                    })
                    encontrados_h00 += 1
            filas_meta.append({
                "hablante_id": "H00",
                "grupo_hablante": "autor_base",
                "n_audios": encontrados_h00,
                "dispositivo": "Ubuntu_PC",
                "microfono": "integrado",
                "entorno_ruido": "silencioso",
                "procesamiento_audio": "nativo_sounddevice",
                "rango_edad": "no_indica",
                "genero": "masculino",
                "acento_region": "Guayaquil",
                "orden_presentacion": "secuencial",
                "con_avisos": 0,
            })
            filas_mapa.append({
                "hablante_id": "H00",
                "grupo_hablante": "autor_base",
                "origen_zip_o_carpeta": dir_audios_h00,
                "n_audios_extraidos": encontrados_h00,
            })
            print(f"  [H00 | autor_base] {encontrados_h00}/30 audios en {dir_audios_h00}")
        else:
            print(f"  ⚠️ No se encontró carpeta de H00 ({dir_audios_h00}); se omitirá H00.")

    # 2. H01..H0N (participantes externos desde Audios_zip/)
    if not zips:
        print(f"⚠️ No se encontraron archivos .zip en {dir_zips}")

    for idx, zip_path in enumerate(zips, start=1):
        hid = f"H{idx:02d}"
        carpeta_h = os.path.join(dir_destino, hid)
        os.makedirs(carpeta_h, exist_ok=True)

        meta_json = {}
        cat_rows_by_case = {}
        wavs_extraidos = 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                base = os.path.basename(member.filename)
                low = base.lower()

                if low.endswith(".json") and "metadatos" in low:
                    try:
                        meta_json = json.loads(zf.read(member).decode("utf-8-sig"))
                    except Exception:
                        meta_json = {}
                elif low.endswith(".csv") and "catalogo" in low:
                    try:
                        raw_csv = zf.read(member).decode("utf-8-sig")
                        reader = csv.DictReader(raw_csv.splitlines())
                        for r in reader:
                            cid = (r.get("id_caso") or "").strip().upper()
                            if cid:
                                cat_rows_by_case[cid] = r
                    except Exception:
                        pass
                elif low.endswith(".wav"):
                    cid = extraer_id_caso(base)
                    if not cid or cid not in catalogo:
                        continue
                    dest_wav = os.path.join(carpeta_h, f"{hid}_{cid}.wav")
                    with zf.open(member, "r") as src, open(dest_wav, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    wavs_extraidos += 1

        # Mapear clips del JSON si existen
        clips_meta = {}
        for cl in meta_json.get("clips", []):
            cid = str(cl.get("id_caso", "")).strip().upper()
            if cid:
                clips_meta[cid] = cl

        # Registrar cada audio extraído en orden E01_P01..E05_P06
        con_avisos = 0
        for cid in sorted(catalogo.keys()):
            dest_wav = os.path.join(carpeta_h, f"{hid}_{cid}.wav")
            if not os.path.isfile(dest_wav):
                continue
            info_w = inspeccionar_wav(dest_wav)
            cl_m = clips_meta.get(cid, {})
            cat_m = cat_rows_by_case.get(cid, {})

            rms_val = cl_m.get("rms", cat_m.get("rms", np.nan))
            pico_val = cl_m.get("pico", cat_m.get("pico", np.nan))
            avisos_raw = cl_m.get("avisos", cat_m.get("avisos", ""))
            if isinstance(avisos_raw, list):
                avisos_str = "|".join(str(x) for x in avisos_raw if x)
            else:
                avisos_str = str(avisos_raw or "").strip()
            if avisos_str:
                con_avisos += 1

            try:
                rms_val = float(rms_val) if rms_val not in ("", None) else np.nan
            except Exception:
                rms_val = np.nan
            try:
                pico_val = float(pico_val) if pico_val not in ("", None) else np.nan
            except Exception:
                pico_val = np.nan

            filas_manifest.append({
                "hablante_id": hid,
                "grupo_hablante": "externo",
                "id_caso": cid,
                "escenario_id": catalogo[cid]["escenario_id"],
                "tipo_tarea": catalogo[cid]["tipo_tarea"],
                "orden_referencia": catalogo[cid]["orden_referencia"],
                "ruta_wav": dest_wav,
                "duracion_wav_s": info_w["duracion_wav_s"],
                "sample_rate_hz": info_w["sample_rate_hz"],
                "canales": info_w["canales"],
                "bits": info_w["bits"],
                "wav_ok": info_w["wav_ok"],
                "rms": rms_val,
                "pico": pico_val,
                "avisos_grabacion": avisos_str,
            })

        filas_meta.append({
            "hablante_id": hid,
            "grupo_hablante": "externo",
            "n_audios": wavs_extraidos,
            "dispositivo": meta_json.get("dispositivo", "desconocido"),
            "microfono": meta_json.get("microfono", "desconocido"),
            "entorno_ruido": meta_json.get("entorno_ruido", "desconocido"),
            "procesamiento_audio": meta_json.get("procesamiento_audio", "desconocido"),
            "rango_edad": meta_json.get("rango_edad", "no_indica"),
            "genero": meta_json.get("genero", "no_indica"),
            "acento_region": meta_json.get("acento_region", ""),
            "orden_presentacion": meta_json.get("orden_presentacion", ""),
            "con_avisos": con_avisos,
        })
        filas_mapa.append({
            "hablante_id": hid,
            "grupo_hablante": "externo",
            "origen_zip_o_carpeta": os.path.basename(zip_path),
            "n_audios_extraidos": wavs_extraidos,
        })
        print(
            f"  [{hid} | externo] {wavs_extraidos}/30 audios <- {os.path.basename(zip_path)} "
            f"(disp={meta_json.get('dispositivo', '?')}, ruido={meta_json.get('entorno_ruido', '?')}, avisos={con_avisos})"
        )

    df_manifest = pd.DataFrame(filas_manifest)
    df_meta = pd.DataFrame(filas_meta)
    df_mapa = pd.DataFrame(filas_mapa)

    # Guardar mapa privado (solo referencia local del investigador, NO incluir en anexos)
    ruta_mapa = os.path.join(dir_destino, "_mapa_privado_NO_PUBLICAR.csv")
    df_mapa.to_csv(ruta_mapa, index=False, encoding="utf-8")
    print(f"🔒 Mapa privado guardado en: {ruta_mapa} (no compartir ni publicar)")

    return df_manifest, df_meta, df_mapa


def cargar_wav_como_float32_16k(ruta_wav: str) -> np.ndarray:
    """Respaldo seguro en caso de que PyAV falle con algún encabezado WAV."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    sr, data = wavfile.read(ruta_wav)
    if data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    else:
        audio = data.astype(np.float32)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def instanciar_whisper(modelo_nombre: str):
    """Usa CapturaMultimodal de modulo1_captura.py si está disponible; si no, WhisperModel directo."""
    try:
        from modulo1_captura import CapturaMultimodal
        mod = CapturaMultimodal(
            modo_camara="test",
            modo_audio="test",
            modelo_whisper=modelo_nombre,
            cargar_whisper=True,
        )
        return mod, "CapturaMultimodal"
    except Exception:
        from faster_whisper import WhisperModel
        wm = WhisperModel(modelo_nombre, device="cpu", compute_type="int8")
        return wm, "WhisperModel"


def transcribir_audio(engine, engine_tipo: str, ruta_wav: str) -> str:
    """Ejecuta transcripción homologada (beam_size=5, language='es') con respaldo scipy si falla PyAV."""
    if engine_tipo == "CapturaMultimodal":
        try:
            return (engine.transcribir_voz(ruta_wav) or "").strip()
        except TypeError:
            # Respaldo ante conflicto de PyAV (metadata_errors)
            audio = cargar_wav_como_float32_16k(ruta_wav)
            segs, _ = engine.modelo_voz.transcribe(audio, beam_size=5, language="es")
            return "".join(s.text + " " for s in segs).strip()
    else:
        try:
            segs, _ = engine.transcribe(ruta_wav, beam_size=5, language="es")
            return "".join(s.text + " " for s in segs).strip()
        except TypeError:
            audio = cargar_wav_como_float32_16k(ruta_wav)
            segs, _ = engine.transcribe(audio, beam_size=5, language="es")
            return "".join(s.text + " " for s in segs).strip()


def generar_resumenes(df_det: pd.DataFrame, df_meta: pd.DataFrame, dir_export: str):
    """Calcula y exporta las tablas consolidadas por modelo y por hablante."""
    os.makedirs(dir_export, exist_ok=True)
    if df_det.empty:
        print("⚠️ No hay registros evaluados para resumir.")
        return

    # 1. Resumen por modelo (para todos los hablantes y separado solo externos)
    bloques = [
        ("todos_10_hablantes", df_det),
        ("solo_externos_H01_H09", df_det[df_det["grupo_hablante"] == "externo"]),
        ("solo_autor_H00", df_det[df_det["grupo_hablante"] == "autor_base"]),
    ]
    filas_mod = []
    for nombre_bloque, sub_b in bloques:
        if sub_b.empty:
            continue
        for mod, g in sub_b.groupby("modelo_whisper"):
            wer_corpus = (g["S"].sum() + g["I"].sum() + g["D"].sum()) / g["N"].sum() * 100.0 if g["N"].sum() > 0 else 0.0
            wer_prom = g["wer_pct"].mean()
            lat_prom = g["latencia_s"].mean()
            cumple = "SI" if (wer_prom <= 15.0 and lat_prom <= 2.0) else "NO"
            cold_vals = g["cold_start_s"].dropna()
            filas_mod.append({
                "subconjunto": nombre_bloque,
                "modelo_whisper": mod,
                "n_hablantes": int(g["hablante_id"].nunique()),
                "n_ejecuciones": int(len(g)),
                "ordenes_wer_cero_pct": round((g["wer_pct"] == 0).mean() * 100.0, 2),
                "wer_prom_pct": round(wer_prom, 2),
                "wer_std_pct": round(g["wer_pct"].std(ddof=1), 2) if len(g) > 1 else 0.0,
                "wer_corpus_pct": round(wer_corpus, 2),
                "exactitud_prom_pct": round(g["exactitud_pct"].mean(), 2),
                "latencia_prom_s": round(lat_prom, 3),
                "latencia_std_s": round(g["latencia_s"].std(ddof=1), 3) if len(g) > 1 else 0.0,
                "latencia_max_s": round(g["latencia_s"].max(), 3),
                "cold_start_s": round(float(cold_vals.iloc[0]), 3) if len(cold_vals) > 0 else np.nan,
                "ram_prom_mb": round(g["ram_mb"].mean(), 1),
                "cpu_prom_pct": round(g["cpu_pct"].mean(), 1),
                "cumple_kpi1": cumple,
            })
    df_res_mod = pd.DataFrame(filas_mod)
    orden_m = {"tiny": 0, "base": 1, "small": 2}
    df_res_mod["_ord"] = df_res_mod["modelo_whisper"].map(lambda x: orden_m.get(x, 99))
    df_res_mod = df_res_mod.sort_values(["subconjunto", "_ord"]).drop(columns=["_ord"])

    ruta_res_mod = os.path.join(dir_export, "resumen_m1_multihablante_por_modelo.csv")
    df_res_mod.to_csv(ruta_res_mod, index=False, encoding="utf-8")

    # 2. Resumen por hablante y modelo (anonimizado H00..H09)
    filas_hab = []
    meta_idx = df_meta.set_index("hablante_id").to_dict(orient="index") if not df_meta.empty else {}
    for (hid, mod), g in df_det.groupby(["hablante_id", "modelo_whisper"]):
        m = meta_idx.get(hid, {})
        wer_corpus = (g["S"].sum() + g["I"].sum() + g["D"].sum()) / g["N"].sum() * 100.0 if g["N"].sum() > 0 else 0.0
        filas_hab.append({
            "hablante_id": hid,
            "grupo_hablante": g["grupo_hablante"].iloc[0],
            "modelo_whisper": mod,
            "n_ejecuciones": int(len(g)),
            "ordenes_wer_cero": int((g["wer_pct"] == 0).sum()),
            "wer_prom_pct": round(g["wer_pct"].mean(), 2),
            "wer_std_pct": round(g["wer_pct"].std(ddof=1), 2) if len(g) > 1 else 0.0,
            "wer_corpus_pct": round(wer_corpus, 2),
            "exactitud_prom_pct": round(g["exactitud_pct"].mean(), 2),
            "latencia_prom_s": round(g["latencia_s"].mean(), 3),
            "latencia_std_s": round(g["latencia_s"].std(ddof=1), 3) if len(g) > 1 else 0.0,
            "dispositivo": m.get("dispositivo", ""),
            "microfono": m.get("microfono", ""),
            "entorno_ruido": m.get("entorno_ruido", ""),
            "genero": m.get("genero", ""),
            "rango_edad": m.get("rango_edad", ""),
        })
    df_res_hab = pd.DataFrame(filas_hab)
    df_res_hab["_ord"] = df_res_hab["modelo_whisper"].map(lambda x: orden_m.get(x, 99))
    df_res_hab = df_res_hab.sort_values(["hablante_id", "_ord"]).drop(columns=["_ord"])

    ruta_res_hab = os.path.join(dir_export, "resumen_m1_multihablante_por_hablante.csv")
    df_res_hab.to_csv(ruta_res_hab, index=False, encoding="utf-8")

    # 3. Exportar metadatos anónimos
    ruta_meta = os.path.join(dir_export, "metadatos_hablantes_anonimos.csv")
    df_meta.to_csv(ruta_meta, index=False, encoding="utf-8")

    print("\n" + "=" * 105)
    print("📊 RESUMEN MULTI-HABLANTE MÓDULO 1 (FASTER-WHISPER INT8 EN CPU)")
    print("=" * 105)
    cols_show = [
        "subconjunto", "modelo_whisper", "n_hablantes", "n_ejecuciones",
        "wer_prom_pct", "wer_std_pct", "exactitud_prom_pct",
        "latencia_prom_s", "latencia_std_s", "latencia_max_s", "cumple_kpi1",
    ]
    print(df_res_mod[cols_show].to_string(index=False))
    print("\n💾 Exportaciones listas en:", dir_export)
    print("  - pruebas_m1_multihablante.csv")
    print("  - resumen_m1_multihablante_por_modelo.csv")
    print("  - resumen_m1_multihablante_por_hablante.csv")
    print("  - metadatos_hablantes_anonimos.csv")


def main():
    parser = argparse.ArgumentParser(description="Evaluación multi-hablante Módulo 1 (Faster-Whisper).")
    parser.add_argument("--dir-zips", default="registro_experimentos/Audios_zip", help="Carpeta con los .zip de voluntarios.")
    parser.add_argument("--dir-destino", default="registro_experimentos/audios_multihablante", help="Carpeta destino anonimizada H01..H0N.")
    parser.add_argument("--dir-audios-h00", default="registro_experimentos/audios", help="Carpeta de los 30 WAV originales del autor (H00).")
    parser.add_argument("--dir-export", default="registro_experimentos/exportaciones_multihablante", help="Carpeta para exportar CSVs.")
    parser.add_argument("--modelos", nargs="+", default=["tiny", "base", "small"], choices=["tiny", "base", "small"], help="Variantes de Whisper a evaluar.")
    parser.add_argument("--repeticiones", type=int, default=1, help="Repeticiones por audio y modelo (1 recomendado; Whisper es determinista).")
    parser.add_argument("--sin-h00", action="store_true", help="Evaluar únicamente los participantes externos (H01..H0N).")
    parser.add_argument("--solo-preparar", action="store_true", help="Solo descomprimir, anonimizar y auditar los WAV sin correr Whisper.")
    parser.add_argument("--sobrescribir", action="store_true", help="Ignorar progreso previo en pruebas_m1_multihablante.csv y empezar de cero.")
    args = parser.parse_args()

    print("=" * 90)
    print("🎙️  PREPARACIÓN Y AUDITORÍA DE AUDIOS MULTI-HABLANTE (ANONIMIZADOS H00..H0N)")
    print("=" * 90)
    catalogo = cargar_catalogo_referencia()
    df_manifest, df_meta, _ = preparar_hablantes(
        dir_zips=args.dir_zips,
        dir_destino=args.dir_destino,
        dir_audios_h00=args.dir_audios_h00,
        catalogo=catalogo,
        incluir_h00=not args.sin_h00,
    )

    if df_manifest.empty:
        print("❌ No se encontraron audios WAV válidos para evaluar.")
        sys.exit(1)

    malos = df_manifest[~df_manifest["wav_ok"]]
    print(f"\n✅ Total hablantes: {df_manifest['hablante_id'].nunique()} | Total audios: {len(df_manifest)} | WAV corruptos: {len(malos)}")
    if len(malos) > 0:
        print("⚠️ Audios con error de lectura WAV:")
        print(malos[["hablante_id", "id_caso", "ruta_wav"]].to_string(index=False))

    os.makedirs(args.dir_export, exist_ok=True)
    df_meta.to_csv(os.path.join(args.dir_export, "metadatos_hablantes_anonimos.csv"), index=False, encoding="utf-8")

    if args.solo_preparar:
        print("\n✅ Modo --solo-preparar finalizado. Revisa metadatos_hablantes_anonimos.csv.")
        return

    ruta_det = os.path.join(args.dir_export, "pruebas_m1_multihablante.csv")
    hechos = set()
    filas_previas = []

    if os.path.isfile(ruta_det) and not args.sobrescribir:
        df_prev = pd.read_csv(ruta_det)
        filas_previas = df_prev.to_dict(orient="records")
        for r in filas_previas:
            hechos.add((str(r["hablante_id"]), str(r["modelo_whisper"]), str(r["id_caso"]), int(r["repeticion"])))
        print(f"♻️  Reanudando desde progreso previo: {len(hechos)} ejecuciones ya registradas.")

    df_validos = df_manifest[df_manifest["wav_ok"]].reset_index(drop=True)
    proceso = psutil.Process(os.getpid()) if psutil else None
    filas_todas = list(filas_previas)

    for modelo_nombre in args.modelos:
        pendientes_modelo = [
            (row, rep)
            for _, row in df_validos.iterrows()
            for rep in range(1, args.repeticiones + 1)
            if (str(row["hablante_id"]), modelo_nombre, str(row["id_caso"]), rep) not in hechos
        ]
        if not pendientes_modelo:
            print(f"\n✅ Modelo '{modelo_nombre}' ya completado previamente. Saltando.")
            continue

        print("\n" + "=" * 90)
        print(f"🧠 CARGANDO FASTER-WHISPER '{modelo_nombre}' (INT8, CPU) | Pendientes: {len(pendientes_modelo)}")
        print("=" * 90)
        t0_carga = time.perf_counter()
        engine, engine_tipo = instanciar_whisper(modelo_nombre)
        cold_start_s = round(time.perf_counter() - t0_carga, 3)
        ram_base_mb = (proceso.memory_info().rss / (1024 * 1024)) if proceso else float('nan')
        print(f"⏱️  Motor: {engine_tipo} | Cold start: {cold_start_s:.3f} s | RAM: {ram_base_mb:.1f} MB")

        t_inicio_mod = time.perf_counter()
        primero_del_modelo = True
        for idx_p, (row, rep) in enumerate(pendientes_modelo, start=1):
            if psutil:
                psutil.cpu_percent(interval=None)
            t0 = time.perf_counter()
            texto = transcribir_audio(engine, engine_tipo, row["ruta_wav"])
            lat_s = time.perf_counter() - t0
            cpu_pct = psutil.cpu_percent(interval=None) if psutil else float('nan')
            ram_mb = (proceso.memory_info().rss / (1024 * 1024)) if proceso else float('nan')

            m_wer = calcular_wer_detallado(row["orden_referencia"], texto)
            reg = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "hablante_id": row["hablante_id"],
                "grupo_hablante": row["grupo_hablante"],
                "id_caso": row["id_caso"],
                "escenario_id": row["escenario_id"],
                "tipo_tarea": row["tipo_tarea"],
                "repeticion": rep,
                "modelo_whisper": modelo_nombre,
                "compute_type": "int8",
                "duracion_wav_s": row["duracion_wav_s"],
                "orden_referencia": row["orden_referencia"],
                "orden_transcrita": texto,
                "S": m_wer["S"],
                "I": m_wer["I"],
                "D": m_wer["D"],
                "N": m_wer["N"],
                "wer_pct": m_wer["wer_pct"],
                "exactitud_pct": m_wer["exactitud_pct"],
                "latencia_s": round(lat_s, 4),
                "cold_start_s": cold_start_s if primero_del_modelo else np.nan,
                "ram_mb": round(ram_mb, 2),
                "cpu_pct": round(cpu_pct, 1),
            }
            primero_del_modelo = False
            filas_todas.append(reg)
            hechos.add((str(row["hablante_id"]), modelo_nombre, str(row["id_caso"]), rep))

            if idx_p % 15 == 0 or idx_p == len(pendientes_modelo):
                pd.DataFrame(filas_todas).to_csv(ruta_det, index=False, encoding="utf-8")
                trans = time.perf_counter() - t_inicio_mod
                eta = (trans / idx_p) * (len(pendientes_modelo) - idx_p)
                print(
                    f"  [{modelo_nombre}] {idx_p:3d}/{len(pendientes_modelo)} "
                    f"| último={row['hablante_id']}_{row['id_caso']} "
                    f"| lat={lat_s:.3f}s | WER={m_wer['wer_pct']:.1f}% | ETA={eta/60:.1f} min"
                )

        del engine
        gc.collect()

    df_final = pd.DataFrame(filas_todas)
    df_final.to_csv(ruta_det, index=False, encoding="utf-8")
    generar_resumenes(df_final, df_meta, args.dir_export)


if __name__ == "__main__":
    main()
