import os
import re
import sys
import time
import socket
import ipaddress
import threading
from typing import Optional, Tuple
from robodk import robolink, robomath

# Buscar recursivamente todas las subcarpetas con librerías .so dentro de ~/RoboDK
robodk_root = os.path.expanduser("~/RoboDK")
rutas_so = set()
for carpeta_base in ("lib", "bin"):
    ruta = os.path.join(robodk_root, carpeta_base)
    if os.path.isdir(ruta):
        for dirpath, _, filenames in os.walk(ruta):
            if any(".so" in f for f in filenames):
                rutas_so.add(dirpath)

ld_actual = os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = ":".join(sorted(rutas_so)) + (f":{ld_actual}" if ld_actual else "")


# Importaciones condicionales para hardware físico
try:
    from pyniryo import NiryoRobot
except ImportError:
    NiryoRobot = None

try:
    from pyniryo import RobotAxis  # Necesario para el movimiento lineal cartesiano (shift_linear_pose)
except ImportError:
    RobotAxis = None


# =====================================================================
# CONSTANTES COMPARTIDAS (fuente única: communicationNode.py y hmi_app.py las importan)
# =====================================================================
IP_ROBOT_DEFECTO = "192.168.0.113"
PUERTO_NIRYO = 40001            # Puerto TCP que usa pyniryo para hablar con el Niryo ONE
VELOCIDAD_PCT_DEFECTO = 30      # Velocidad máxima del brazo (%) para las primeras pruebas físicas
HOME_NIRYO_JOINTS_RAD = [0.010, 0.128, -0.126, 0.072, -1.618, 1.217]  # Posición articular de reposo Niryo (rad)
HOME_DOBOT_JOINTS_DEG = [0.0, 10.0, 15.0, 0.0]                        # Posición articular de reposo Dobot en RoboDK (deg)

# Carpeta donde residen los scripts y las estaciones .rdk del proyecto
DIRECTORIO_SCRIPTS = os.path.dirname(os.path.abspath(__file__))

# Correspondencia de estaciones RoboDK para modo simulación (ubicadas en DIRECTORIO_SCRIPTS)
ESTACIONES_SIMULACION = {
    "Niryo": "VLM-RobotControl_Niryo.rdk",
    "Dobot": "VLM-RobotControl_Dobot.rdk",
}

NOMBRES_ROBOT_ROBODK = {
    "Niryo": "Niryo One",
    "Dobot": "Dobot Magician",
}


# =====================================================================
# VALIDACIONES DE ENTRADA (IP y conectividad)
# =====================================================================
_RE_HOST = re.compile(
    r"^(?=.{1,253}$)[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)


def validar_ip(valor: str) -> Tuple[bool, str]:
    """Valida que 'valor' sea una IP (v4/v6) o un nombre de host con formato correcto."""
    valor = (valor or "").strip()
    if not valor:
        return False, "La IP / host del robot está vacía."
    try:
        ipaddress.ip_address(valor)
        return True, ""
    except ValueError:
        pass
    # Un 'host' formado solo por dígitos y puntos (p. ej. 192.168.0.300) es una IP mal escrita
    if _RE_HOST.match(valor) and not valor.replace(".", "").isdigit():
        return True, ""
    return False, f"'{valor}' no es una IP válida ni un nombre de host válido."


def verificar_conexion_niryo(ip: str, puerto: int = PUERTO_NIRYO, timeout: float = 3.0) -> Tuple[bool, str]:
    """Prueba rápida de socket TCP para fallar pronto (en vez de quedar colgado dentro de NiryoRobot(ip))."""
    try:
        with socket.create_connection((ip, puerto), timeout=timeout):
            return True, ""
    except OSError as e:
        return False, (
            f"No hay respuesta del Niryo ONE en {ip}:{puerto} ({e}). "
            f"Verifica que esté encendido y que la PC esté en la misma red."
        )


class ModuloControlRobot:
    def __init__(self, modo_simulacion=False, tipo_robot="Niryo", ip_robot=IP_ROBOT_DEFECTO,
                 velocidad_pct=VELOCIDAD_PCT_DEFECTO):
        self.modo_simulacion = modo_simulacion
        self.tipo_robot = tipo_robot
        self.velocidad_pct = velocidad_pct

        # Estado interno (se declara antes de conectar para que cerrar() funcione aunque falle el arranque)
        self.RDK = None
        self.robot = None
        self.robot_fisico = None
        self.gripper = None
        self.frame_referencia = 0
        self.nombre_robot = ""
        self.z_seguro = 0
        self.z_mesa = 0
        self.dof = 6
        self.pitch_deg = 180.0
        self.home_joints_rad = None
        self.home_joints_deg = None
        self.pieza_en_pinza = False     # True mientras el gripper sostiene una pieza
        self.motivo_aborto = ""         # "alcance" | "movimiento" | "parada" | "" (último fallo de agarrar/soltar)
        self._pos_actual = None         # Última posición (x, y, z) comandada en coordenadas de RoboDK

        try:
            self._inicializar(ip_robot)
        except Exception:
            # Si el arranque falla a medias (RoboDK ya abierto, socket del robot, etc.), liberamos todo
            self.cerrar()
            raise

    # -----------------------------------------------------------------
    # CARGA AUTOMÁTICA DE ESTACIÓN EN SIMULACIÓN
    # -----------------------------------------------------------------
    def _cargar_estacion_simulacion(self):
        """
        En modo simulación, abre o activa automáticamente el archivo .rdk correspondiente
        al robot seleccionado, buscándolo en la misma carpeta donde residen los scripts.
        """
        nombre_archivo = ESTACIONES_SIMULACION.get(self.tipo_robot)
        if not nombre_archivo:
            return

        ruta_estacion = os.path.join(DIRECTORIO_SCRIPTS, nombre_archivo)
        nombre_estacion = os.path.splitext(nombre_archivo)[0]

        # 1. Comprobar si la estación activa ya corresponde al robot solicitado
        try:
            estacion_activa = self.RDK.ActiveStation()
            if (estacion_activa.Valid()
                    and estacion_activa.Name() == nombre_estacion
                    and self.RDK.Item(self.nombre_robot, robolink.ITEM_TYPE_ROBOT).Valid()):
                print(f"✅ Estación '{nombre_archivo}' ya activa en RoboDK.")
                return
        except Exception:
            pass

        # 2. Comprobar si la estación ya está abierta en otra pestaña de RoboDK y activarla
        try:
            for st in self.RDK.getOpenStations():
                if st.Valid() and st.Name() == nombre_estacion:
                    self.RDK.setActiveStation(st)
                    if self.RDK.Item(self.nombre_robot, robolink.ITEM_TYPE_ROBOT).Valid():
                        print(f"✅ Estación '{nombre_archivo}' reactivada en RoboDK.")
                        return
        except Exception:
            pass

        # 3. Cargar el archivo .rdk desde la carpeta local de los scripts
        if not os.path.isfile(ruta_estacion):
            raise FileNotFoundError(
                f"No se encontró la estación de simulación '{nombre_archivo}' en '{DIRECTORIO_SCRIPTS}'. "
                f"Coloca el archivo .rdk junto a los scripts o abre la estación manualmente."
            )

        print(f"📂 Cargando estación de simulación: {ruta_estacion}")
        self.RDK.AddFile(ruta_estacion)

        # Garantizar que la estación recién abierta quede como activa
        try:
            for st in self.RDK.getOpenStations():
                if st.Valid() and st.Name() == nombre_estacion:
                    self.RDK.setActiveStation(st)
                    break
        except Exception:
            pass

        time.sleep(0.3)

    # -----------------------------------------------------------------
    # ARRANQUE
    # -----------------------------------------------------------------
    def _inicializar(self, ip_robot):
        # 0. Perfil cinemático del robot (falla rápido antes de abrir RoboDK si no aplica)
        if self.tipo_robot == "Niryo":
            self.nombre_robot = NOMBRES_ROBOT_ROBODK["Niryo"]
            self.z_seguro = 250
            self.z_mesa = 140  # 30 #150
            self.dof = 6
            self.pitch_deg = 180.0
            self.home_joints_rad = list(HOME_NIRYO_JOINTS_RAD)
            self.home_joints_deg = None

        elif self.tipo_robot == "Dobot":
            if not self.modo_simulacion:
                raise NotImplementedError(
                    "El Dobot Magician está habilitado únicamente en modo simulación (RoboDK) por el momento. "
                    "Activa 'Modo Simulación' para trabajar con Dobot."
                )
            self.nombre_robot = NOMBRES_ROBOT_ROBODK["Dobot"]
            self.z_seguro = 120   # Altura segura sobre los cubos (mm); en reposo [0,0,0,0] el TCP está en Z=190 mm
            self.z_mesa = 25      # Altura de agarre sobre la mesa (mm, ajustar según altura del cubo en la estación)
            self.dof = 4
            self.pitch_deg = 180.0  # Coincide con Rot[180, 0, -180] en RoboDK (TCP apuntando verticalmente hacia abajo)
            self.home_joints_rad = None
            self.home_joints_deg = list(HOME_DOBOT_JOINTS_DEG)

        else:
            raise ValueError(
                f"Tipo de robot no soportado: '{self.tipo_robot}'. Opciones válidas: 'Niryo', 'Dobot'."
            )

        # 1. Ajuste de los parámetros de inicio de RoboDK
        if self.modo_simulacion:
            self.RDK = robolink.Robolink()
        else:
            print("Iniciando motor cinemático RoboDK en segundo plano (-NOUI)...")
            self.RDK = robolink.Robolink(args=["-NEWINSTANCE", "-NOUI", "-SKIPINI", "-EXIT_LAST_COM"])

        # Verificar la conexión ya establecida por Robolink() sin reiniciar el socket
        if not self.RDK._is_connected():
            print("Error: El motor de RoboDK no pudo iniciarse.")
            raise RuntimeError("El motor de RoboDK no pudo iniciarse.")

        # 2. Carga de estación (simulación) o modelo .robot (físico -NOUI)
        if self.modo_simulacion:
            self._cargar_estacion_simulacion()
        else:
            if self.tipo_robot == "Niryo":
                self.RDK.AddFile(os.path.expanduser("~/RoboDK/Robots/Niryo-One.robot"))
                # Si prefieres cargar tu estación completa (con el gripper incluido):
                # self.RDK.AddFile(os.path.join(DIRECTORIO_SCRIPTS, ESTACIONES_SIMULACION["Niryo"]))

        self.robot = self.RDK.Item(self.nombre_robot, robolink.ITEM_TYPE_ROBOT)
        if not self.robot.Valid():
            if self.modo_simulacion:
                nombre_rdk = ESTACIONES_SIMULACION.get(self.tipo_robot, "la estación .rdk")
                raise RuntimeError(
                    f"No se encontró el robot '{self.nombre_robot}' dentro de la estación '{nombre_rdk}'. "
                    f"Verifica el nombre del robot en el árbol de RoboDK."
                )
            raise RuntimeError(
                f"No se pudo cargar el robot '{self.nombre_robot}' desde ~/RoboDK/Robots/Niryo-One.robot."
            )

        childs = self.robot.Childs()
        self.gripper = None
        for child in childs:
            if child.Type() == robolink.ITEM_TYPE_TOOL:
                self.gripper = child
                break

        self.frame_referencia = self.RDK.Item(f"{self.nombre_robot} Base", robolink.ITEM_TYPE_FRAME)
        if not self.frame_referencia.Valid():
            self.frame_referencia = 0

        # === CONEXIÓN AL HARDWARE FÍSICO ===
        if not self.modo_simulacion:
            print(f"\nIniciando conexión física con {self.tipo_robot} en la IP/Puerto: {ip_robot}")
            if self.tipo_robot == "Niryo":
                if NiryoRobot is None:
                    print("Error fatal: La librería 'pyniryo' no está instalada.")
                    raise RuntimeError("La librería 'pyniryo' no está instalada.")

                ok, mensaje = verificar_conexion_niryo(ip_robot)
                if not ok:
                    print(f"Error: {mensaje}")
                    raise RuntimeError(mensaje)

                self.robot_fisico = NiryoRobot(ip_robot)
                self.robot_fisico.calibrate_auto()

                # Detecta la herramienta conectada (necesario para usar el gripper)
                try:
                    self.robot_fisico.update_tool()
                except Exception as e:
                    print(f"⚠️ No se pudo ejecutar update_tool(): {e}")

                # Velocidad reducida para las pruebas físicas
                try:
                    self.robot_fisico.set_arm_max_velocity(self.velocidad_pct)
                    print(f"   Velocidad máxima del brazo: {self.velocidad_pct}%")
                except Exception as e:
                    print(f"⚠️ No se pudo fijar la velocidad del brazo: {e}")

                print("✅ Niryo ONE conectado y calibrado exitosamente en red física.")

            elif self.tipo_robot == "Dobot":
                # Bloque reservado para futura integración física con pydobot(port=ip_robot)
                raise NotImplementedError(
                    "La conexión física con Dobot Magician aún no está implementada."
                )

        # Aseguramos que RoboDK se mantenga en modo simulación matemáticamente
        self.RDK.setRunMode(robolink.RUNMODE_SIMULATE)

    def cerrar(self):
        """Libera la conexión con el robot físico y, si es nuestra, la instancia de RoboDK en segundo plano."""
        if self.robot_fisico is not None:
            try:
                self.robot_fisico.close_connection()
                print(f"Conexión con {self.nombre_robot or self.tipo_robot} cerrada.")
            except Exception as e:
                print(f"⚠️ Error al cerrar la conexión con {self.nombre_robot or self.tipo_robot}: {e}")
            self.robot_fisico = None

        if self.RDK is not None:
            try:
                if self.modo_simulacion:
                    # En modo simulación solo nos desconectamos para dejar visible la ventana de RoboDK
                    self.RDK.Disconnect()
                else:
                    print("Cerrando motor de cálculo en segundo plano.")
                    self.RDK.CloseRoboDK()
            except Exception as e:
                print(f"⚠️ Error al cerrar RoboDK: {e}")
            self.RDK = None

    # -----------------------------------------------------------------
    # CINEMÁTICA
    # -----------------------------------------------------------------
    def _robodk_a_niryo_rad(self, angulos_grados):
        """
        Convierte los 6 ángulos articulares en grados de RoboDK a radianes
        aplicando la convención de signos físicos del Niryo ONE.
        J1(+), J2(-), J3(-), J4(+), J5(-), J6(+)
        """
        signos = [1, -1, -1, 1, -1, 1]
        return [s * a * robomath.pi / 180.0 for s, a in zip(signos, angulos_grados[:6])]

    def _niryo_rad_a_robodk(self, angulos_rad):
        """
        Convierte los 6 ángulos articulares en radianes del Niryo ONE físico
        a grados en la convención de signos de RoboDK.
        J1(+), J2(-), J3(-), J4(+), J5(-), J6(+)
        """
        signos = [1, -1, -1, 1, -1, 1]
        return [s * r * 180.0 / robomath.pi for s, r in zip(signos, angulos_rad[:6])]

    def _robodk_a_rad(self, angulos_grados):
        """Convierte los ángulos articulares de RoboDK (deg) a radianes según el robot activo."""
        if self.tipo_robot == "Niryo":
            return self._robodk_a_niryo_rad(angulos_grados)
        return [a * robomath.pi / 180.0 for a in angulos_grados[:self.dof]]

    def _pose(self, x, y, z, yaw_grados=0):
        pitch_rad = self.pitch_deg * robomath.pi / 180.0
        yaw_rad = yaw_grados * robomath.pi / 180.0
        return robomath.transl(x, y, z) * robomath.rotz(yaw_rad) * robomath.roty(pitch_rad)

    def validar_alcance_y_obtener_angulos(self, pose_objetivo):
        """Calcula la IK. Si es alcanzable, devuelve los ángulos en grados. Si no, devuelve False."""
        joints = self.robot.SolveIK(pose_objetivo)
        if joints is None:
            return False
        try:
            angulos = joints.list()
        except Exception:
            return False
        if len(angulos) < self.dof:
            return False

        # Verificación adicional de límites articulares para Dobot (4 DOF) en simulación
        if self.tipo_robot == "Dobot":
            try:
                lim_inf, lim_sup, _ = self.robot.JointLimits()
                inf_list = lim_inf.list()
                sup_list = lim_sup.list()
                if len(inf_list) >= self.dof and len(sup_list) >= self.dof:
                    tol = 0.5
                    for a, lo, hi in zip(angulos[:self.dof], inf_list[:self.dof], sup_list[:self.dof]):
                        if a < lo - tol or a > hi + tol:
                            return False
            except Exception:
                pass

        return angulos

    def validar_punto(self, x, y, yaw_grados=0):
        """
        Comprueba SIN MOVER el robot que un punto (x, y) es alcanzable tanto a z_seguro como a z_mesa.
        Devuelve un dict: {"ok": bool, "fallo_en": "z_seguro"|"z_mesa"|None,
                           "joints_seguro_rad": [...]|None, "joints_mesa_rad": [...]|None}
        """
        resultado = {"ok": False, "fallo_en": None, "joints_seguro_rad": None, "joints_mesa_rad": None}
        for nombre, z in (("seguro", self.z_seguro), ("mesa", self.z_mesa)):
            angulos = self.validar_alcance_y_obtener_angulos(self._pose(x, y, z, yaw_grados))
            if not angulos:
                resultado["fallo_en"] = f"z_{nombre}"
                return resultado
            resultado[f"joints_{nombre}_rad"] = [round(r, 3) for r in self._robodk_a_rad(angulos)]
        resultado["ok"] = True
        return resultado

    # -----------------------------------------------------------------
    # MOVIMIENTOS
    # -----------------------------------------------------------------
    def ir_a(self, x, y, z, yaw_grados=0):
        pose_objetivo = self._pose(x, y, z, yaw_grados)

        # 1. Calculamos la matemática en RoboDK
        angulos_calculados = self.validar_alcance_y_obtener_angulos(pose_objetivo)

        if not angulos_calculados:
            print(f"Error: Coordenada inalcanzable X:{x}, Y:{y}, Z:{z}")
            self.motivo_aborto = "alcance"
            return False

        # 2. Ejecución bifurcada
        try:
            if self.modo_simulacion:
                time.sleep(0.1)
                self.robot.MoveJ(pose_objetivo)
            else:
                self.robot.setJoints(angulos_calculados)
                angulos_rad = self._robodk_a_niryo_rad(angulos_calculados)
                print(f"  -> [MoveJ físico] Joints (rad): {[round(r, 3) for r in angulos_rad]}")
                self.robot_fisico.move_joints(angulos_rad)
        except Exception as e:
            print(f"❌ Fallo al ejecutar el movimiento articular: {e}")
            self.motivo_aborto = "movimiento"
            return False

        self._pos_actual = (x, y, z)
        return True

    def mover_lineal(self, x, y, z, yaw_grados=0):
        pose_objetivo = self._pose(x, y, z, yaw_grados)

        angulos_calculados = self.validar_alcance_y_obtener_angulos(pose_objetivo)
        if not angulos_calculados:
            print(f"Error: Coordenada lineal inalcanzable X:{x}, Y:{y}, Z:{z}")
            self.motivo_aborto = "alcance"
            return False

        try:
            if self.modo_simulacion:
                time.sleep(0.1)
                self.robot.MoveL(pose_objetivo)
            else:
                # ---------------------------------------------------------------
                # NUEVO: movimiento lineal cartesiano real (pyniryo shift_linear_pose).
                # Solo se usa para desplazamientos verticales (bajar/subir sobre el mismo X, Y),
                # que es lo que hacen agarrar() y soltar(). El desplazamiento en Z es la
                # diferencia respecto a la última posición comandada en RoboDK.
                # ---------------------------------------------------------------
                """
                if self._pos_actual is None:
                    raise RuntimeError("No hay una posición previa conocida; ejecuta ir_a() antes de mover_lineal().")
                dx = x - self._pos_actual[0]
                dy = y - self._pos_actual[1]
                dz = z - self._pos_actual[2]
                if abs(dx) > 1.0 or abs(dy) > 1.0:
                    raise RuntimeError(
                        f"mover_lineal físico solo admite desplazamientos verticales (dx={dx:.1f}, dy={dy:.1f} mm)."
                    )
                if RobotAxis is None:
                    raise RuntimeError("Tu versión de pyniryo no expone RobotAxis (shift_linear_pose).")

                self.robot.setJoints(angulos_calculados)  # mantiene sincronizado el modelo de RoboDK
                print(f"  -> [MoveL físico lineal] Δz = {dz:.1f} mm (shift_linear_pose, eje Z)")
                self.robot_fisico.shift_linear_pose(RobotAxis.Z, dz / 1000.0)
                """
                # ---------------------------------------------------------------
                # ORIGINAL (comentado): movimiento "lineal" interpolado en el espacio articular.
                # Si el comando NUEVO falla, comenta el bloque NUEVO de arriba y descomenta estas líneas:
                # ---------------------------------------------------------------
                self.robot.setJoints(angulos_calculados)
                angulos_rad = self._robodk_a_niryo_rad(angulos_calculados)
                print(f"  -> [MoveL físico] Joints (rad): {[round(r, 3) for r in angulos_rad]}")
                self.robot_fisico.move_joints(angulos_rad)
        except Exception as e:
            print(f"❌ Fallo en el movimiento lineal: {e}")
            print("   Para volver al método anterior, comenta el bloque NUEVO en mover_lineal() "
                  "y descomenta el bloque ORIGINAL (move_joints).")
            self.motivo_aborto = "movimiento"
            return False

        self._pos_actual = (x, y, z)
        return True

    def accionar_gripper(self, abrir=True):
        estado = "ABRIENDO (Soltando)" if abrir else "CERRANDO (Agarrando)"
        print(f"--- {estado} GRIPPER ---")
        time.sleep(0.5)

        try:
            if self.modo_simulacion:
                if self.gripper and self.gripper.Valid():
                    if not abrir:
                        self.gripper.AttachClosest('', 100)
                    else:
                        self.gripper.DetachAll(self.frame_referencia)
                time.sleep(1)
            else:
                if self.tipo_robot == "Niryo":
                    if abrir:
                        self.robot_fisico.open_gripper(500)
                    else:
                        self.robot_fisico.close_gripper(500)
                elif self.tipo_robot == "Dobot":
                    estado_ventosa = 0 if abrir else 1
                    self.robot_fisico.suck(estado_ventosa)
                elif self.tipo_robot in ["Kawasaki", "Industrial"]:
                    PIN_GRIPPER = 1
                    valor = 0 if abrir else 1
                    self.robot.setDO(PIN_GRIPPER, valor)
                    time.sleep(1)
        except Exception as e:
            print(f"❌ Fallo al accionar el gripper: {e}")
            return False
        return True

    # -----------------------------------------------------------------
    # SECUENCIAS DE ALTO NIVEL
    # -----------------------------------------------------------------
    def _parada(self, detener: Optional[threading.Event]) -> bool:
        """True si el operador pidió detener la secuencia (se revisa antes de cada movimiento)."""
        if detener is not None and detener.is_set():
            print("⛔ Parada solicitada por el operador: se detiene antes del siguiente movimiento.")
            self.motivo_aborto = "parada"
            return True
        return False

    def agarrar(self, x, y, yaw_grados=0, detener: Optional[threading.Event] = None):
        self.motivo_aborto = ""
        print(f"Iniciando agarre en X:{x}, Y:{y}")
        if self._parada(detener) or not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
        if self._parada(detener) or not self.mover_lineal(x, y, self.z_mesa, yaw_grados):
            return False
        if not self.accionar_gripper(abrir=False):
            self.motivo_aborto = "movimiento"
            return False
        self.pieza_en_pinza = True
        if self._parada(detener) or not self.mover_lineal(x, y, self.z_seguro, yaw_grados):
            return False
        return True

    def soltar(self, x, y, yaw_grados=0, detener: Optional[threading.Event] = None):
        self.motivo_aborto = ""
        print(f"Iniciando depósito en X:{x}, Y:{y}")
        if self._parada(detener) or not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
        if self._parada(detener) or not self.mover_lineal(x, y, self.z_mesa, yaw_grados):
            return False
        if not self.accionar_gripper(abrir=True):
            self.motivo_aborto = "movimiento"
            return False
        self.pieza_en_pinza = False
        if self._parada(detener) or not self.mover_lineal(x, y, self.z_seguro, yaw_grados):
            return False
        return True

    def ir_a_home(self, detener: Optional[threading.Event] = None):
        """Mueve el robot a su posición articular de reposo (Home)."""
        self.motivo_aborto = ""
        if self._parada(detener):
            return False

        if self.tipo_robot == "Niryo":
            if not self.home_joints_rad:
                print("⚠️ No hay posición Home configurada para Niryo.")
                return False
            angulos_robodk_deg = self._niryo_rad_a_robodk(self.home_joints_rad)
        elif self.tipo_robot == "Dobot":
            if not self.home_joints_deg:
                print("⚠️ No hay posición Home configurada para Dobot.")
                return False
            angulos_robodk_deg = list(self.home_joints_deg)
        else:
            print("⚠️ No hay posición Home configurada para este robot.")
            return False

        print(f"🏠 Moviendo {self.nombre_robot} a posición Home...")

        try:
            if self.modo_simulacion:
                time.sleep(0.1)
                self.robot.MoveJ(angulos_robodk_deg)
            else:
                self.robot.setJoints(angulos_robodk_deg)
                print(f"  -> [Home físico] Joints (rad): {[round(r, 3) for r in self.home_joints_rad]}")
                self.robot_fisico.move_joints(self.home_joints_rad)
        except Exception as e:
            print(f"❌ Fallo al mover a posición Home: {e}")
            self.motivo_aborto = "movimiento"
            return False

        self._pos_actual = None
        return True


if __name__ == "__main__":

    # 1. Definir MODO de trabajo y robot de prueba
    modo_sim_activado = True   # True = simulación RoboDK | False = control físico (solo Niryo por ahora)
    tipo_robot_prueba = "Dobot"  # "Niryo" o "Dobot"
    ip_ingresada = IP_ROBOT_DEFECTO

    if not modo_sim_activado:
        print("\n--- INICIO DE ENTORNO FÍSICO ---")
        entrada_ip = input(f"Ingresa la IP del Robot {tipo_robot_prueba} (presiona ENTER para usar {ip_ingresada}): ").strip()
        if entrada_ip != "":
            ip_ingresada = entrada_ip

    # Inicializa controlador
    controlador = ModuloControlRobot(
        modo_simulacion=modo_sim_activado,
        tipo_robot=tipo_robot_prueba,
        ip_robot=ip_ingresada,
    )

    try:
        # 2. Coordenadas "Inline" emuladas (provenientes de la salida del VLM JSON y Módulo 3)
        x_cubo = 200.0
        y_cubo = 80.0
        x_bandeja = 200.0
        y_bandeja = -80.0
        yaw_rotacion = 0

        # 3. Ciclo de Ejecución de la Acción
        print(f"\nEjecutando Tarea en {controlador.nombre_robot} "
              f"(Pick en {x_cubo},{y_cubo} -> Place en {x_bandeja},{y_bandeja})")

        exito = controlador.agarrar(x_cubo, y_cubo, yaw_grados=yaw_rotacion)

        if exito:
            if controlador.soltar(x_bandeja, y_bandeja, yaw_grados=yaw_rotacion):
                controlador.ir_a_home()
                print("\nSecuencia de Módulo 4 finalizada correctamente.")
            else:
                print("\nFallo durante el depósito. Secuencia abortada.")
        else:
            print("\nFallo en el alcance de la coordenada. Secuencia abortada.")
    finally:
        # Cierre de la instancia en segundo plano y de la conexión con el robot
        controlador.cerrar()
