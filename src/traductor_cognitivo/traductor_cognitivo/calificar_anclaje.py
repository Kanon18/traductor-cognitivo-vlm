#!/usr/bin/env python3
"""
calificar_anclaje.py
Visor interactivo para calificar anclaje_visual_ok (1 / 0) en pruebas_m2_vlm.
Teclas (con la ventana de imagen activa):
  1 = Anclaje correcto
  0 = Anclaje incorrecto
  s = Saltar (dejar NULL)
  q = Pausar y salir (lo calificado ya quedó guardado)
"""
import argparse
import os
import sqlite3
import cv2

RUTA_DB = "registro_experimentos/experimentos_tesis.db"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description="Calificador interactivo de anclaje visual (Módulo 2)")
    p.add_argument("--modelo", default=None, help="Filtrar por modelo_vlm (ej. Qwen3-VL-4B)")
    p.add_argument("--todos", action="store_true", help="Incluir también registros ya calificados")
    p.add_argument("--incluir-rechazos", action="store_true", help="Incluir casos con espera_rechazo=1")
    args = p.parse_args()

    conn = sqlite3.connect(RUTA_DB)
    conn.row_factory = sqlite3.Row

    filtros = []
    params = []
    if not args.todos:
        filtros.append("m2.anclaje_visual_ok IS NULL")
    if not args.incluir_rechazos:
        filtros.append("c.espera_rechazo = 0")
    if args.modelo:
        filtros.append("m2.modelo_vlm = ?")
        params.append(args.modelo)

    where_sql = ("WHERE " + " AND ".join(filtros)) if filtros else ""
    filas = conn.execute(
        f"""
        SELECT m2.id_registro, m2.id_caso, m2.modelo_vlm, m2.status_m2,
               m2.orden_usada, m2.ruta_img_anotada, m2.anclaje_visual_ok,
               c.tipo_tarea, c.espera_rechazo
        FROM pruebas_m2_vlm m2
        JOIN casos_prueba c ON c.id_caso = m2.id_caso
        {where_sql}
        ORDER BY m2.modelo_vlm, m2.id_caso, m2.id_registro
        """,
        params,
    ).fetchall()

    total = len(filas)
    if total == 0:
        print("✅ No hay registros pendientes por calificar con esos filtros.")
        conn.close()
        return

    print("=" * 72)
    print(f"🖼️  CALIFICADOR DE ANCLAJE VISUAL — {total} registro(s) por revisar")
    print("   Teclas en la ventana de imagen: [1]=OK | [0]=MAL | [s]=Saltar | [q]=Salir")
    print("=" * 72)

    ventana = "Calificar Anclaje Visual (1=OK, 0=MAL, s=Saltar, q=Salir)"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ventana, 1200, 820)

    calificados = 0
    try:
        for idx, r in enumerate(filas, 1):
            print(
                f"\n[{idx}/{total}] id={r['id_registro']} | {r['modelo_vlm']} | "
                f"{r['id_caso']} ({r['tipo_tarea']}) | status={r['status_m2']}"
            )
            print(f"  Orden: {r['orden_usada']}")

            ruta_img = r["ruta_img_anotada"] or ""
            if ruta_img and not os.path.isabs(ruta_img):
                ruta_img = os.path.join(BASE_DIR, ruta_img)

            if not ruta_img or not os.path.isfile(ruta_img):
                print(f"  ⚠️ Imagen no encontrada: {ruta_img}")
                resp = input("  Calificación manual [1=OK / 0=MAL / s=Saltar / q=Salir]: ").strip().lower()
            else:
                img = cv2.imread(ruta_img)
                if img is None:
                    print(f"  ⚠️ No se pudo leer la imagen: {ruta_img}")
                    resp = input("  Calificación manual [1=OK / 0=MAL / s=Saltar / q=Salir]: ").strip().lower()
                else:
                    h, w = img.shape[:2]
                    barra = cv2.copyMakeBorder(img, 0, 52, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
                    txt = f"[{idx}/{total}] {r['modelo_vlm']} | {r['id_caso']} | {r['status_m2']} | Orden: {r['orden_usada']}"
                    cv2.putText(barra, txt[:115], (12, h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow(ventana, barra)
                    resp = ""
                    while resp not in ("1", "0", "s", "q"):
                        k = cv2.waitKey(0) & 0xFF
                        if k == ord("1"):
                            resp = "1"
                        elif k == ord("0"):
                            resp = "0"
                        elif k in (ord("s"), ord("S"), 32):
                            resp = "s"
                        elif k in (ord("q"), ord("Q"), 27):
                            resp = "q"

            if resp == "q":
                print("\n⏹️ Sesión pausada. Todo lo calificado hasta aquí ya está guardado.")
                break
            elif resp in ("1", "0"):
                val = int(resp)
                conn.execute(
                    "UPDATE pruebas_m2_vlm SET anclaje_visual_ok = ? WHERE id_registro = ?",
                    (val, r["id_registro"]),
                )
                conn.commit()
                calificados += 1
                print(f"  -> Guardado: anclaje_visual_ok = {val}")
            else:
                print("  -> Saltado (se mantiene NULL)")
    finally:
        cv2.destroyAllWindows()
        conn.close()

    print(f"\n✅ Finalizado. Registros calificados en esta sesión: {calificados}")
    print("👉 Ahora ejecuta: python registrador_experimentos.py --exportar")


if __name__ == "__main__":
    main()
