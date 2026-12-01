import os
import sys
import time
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


class ModuloControlRobot:
    def __init__(self, modo_simulacion=False, tipo_robot="Niryo", ip_robot="192.168.0.107"):
        self.modo_simulacion = modo_simulacion
        self.tipo_robot = tipo_robot

        # 1. Ajuste de los parámetros de inicio de RoboDK
        if self.modo_simulacion:
            self.RDK = robolink.Robolink()
        else:
            print("Iniciando motor cinemático RoboDK en segundo plano (-NOUI)...")
            self.RDK = robolink.Robolink(args=["-NEWINSTANCE", "-NOUI", "-SKIPINI", "-EXIT_LAST_COM"])

        # Verificar la conexión ya establecida por Robolink() sin reiniciar el socket
        if not self.RDK._is_connected():
            print("Error: El motor de RoboDK no pudo iniciarse.")
            sys.exit(1)

        if not self.modo_simulacion:
            self.RDK.AddFile(os.path.expanduser("~/RoboDK/Robots/Niryo-One.robot"))
            # Si prefieres cargar tu estación completa (con el gripper incluido):
            # self.RDK.AddFile("/ruta/completa/a/VLM-RobotControl.rdk")

        if self.tipo_robot == "Niryo":
            self.nombre_robot = 'Niryo One'
            self.z_seguro = 250
            self.z_mesa = 140 #30 #150
            self.dof = 6

        self.robot = self.RDK.Item(self.nombre_robot, robolink.ITEM_TYPE_ROBOT)

        childs = self.robot.Childs()
        self.gripper = None
        for child in childs:
            if child.Type() == robolink.ITEM_TYPE_TOOL:
                self.gripper = child
                break

        self.frame_referencia = self.RDK.Item('Niryo One Base', robolink.ITEM_TYPE_FRAME)
        if not self.frame_referencia.Valid():
            self.frame_referencia = 0

        # === CONEXIÓN AL HARDWARE FÍSICO ===
        if not self.modo_simulacion:
            print(f"\nIniciando conexión física con {self.tipo_robot} en la IP/Puerto: {ip_robot}")
            if self.tipo_robot == "Niryo":
                if NiryoRobot is None:
                    print("Error fatal: La librería 'pyniryo' no está instalada.")
                    sys.exit(1)
                self.robot_fisico = NiryoRobot(ip_robot)
                self.robot_fisico.calibrate_auto()
                print("✅ Niryo ONE conectado y calibrado exitosamente en red física.")

            elif self.tipo_robot == "Dobot":
                # Aquí iría la inicialización con pydobot(port=ip_robot)
                pass

        # Aseguramos que RoboDK se mantenga en modo simulación matemáticamente
        self.RDK.setRunMode(robolink.RUNMODE_SIMULATE)

    def _robodk_a_niryo_rad(self, angulos_grados):
        """
        Convierte los 6 ángulos articulares en grados de RoboDK a radianes
        aplicando la convención de signos físicos del Niryo ONE.
        J1(+), J2(-), J3(-), J4(+), J5(-), J6(+)
        """
        signos = [1, -1, -1, 1, -1, 1]
        return [s * a * robomath.pi / 180.0 for s, a in zip(signos, angulos_grados[:6])]

    def validar_alcance_y_obtener_angulos(self, pose_objetivo):
        """Calcula la IK. Si es alcanzable, devuelve los ángulos en grados. Si no, devuelve False."""
        joints = self.robot.SolveIK(pose_objetivo)
        angulos = joints.list()
        if len(angulos) < self.dof:
            return False
        return angulos

    def ir_a(self, x, y, z, yaw_grados=0):
        pitch_rad = 180 * robomath.pi / 180
        yaw_rad = yaw_grados * robomath.pi / 180
        pose_objetivo = robomath.transl(x, y, z) * robomath.rotz(yaw_rad) * robomath.roty(pitch_rad)

        # 1. Calculamos la matemática en RoboDK
        angulos_calculados = self.validar_alcance_y_obtener_angulos(pose_objetivo)

        if angulos_calculados:
            # 2. Ejecución bifurcada
            if self.modo_simulacion:
                time.sleep(0.1)
                self.robot.MoveJ(pose_objetivo)
            else:
                self.robot.setJoints(angulos_calculados)
                angulos_rad = self._robodk_a_niryo_rad(angulos_calculados)
                print(f"  -> [MoveJ físico] Joints (rad): {[round(r, 3) for r in angulos_rad]}")
                self.robot_fisico.move_joints(angulos_rad)
            return True
        else:
            print(f"Error: Coordenada inalcanzable X:{x}, Y:{y}, Z:{z}")
            return False

    def mover_lineal(self, x, y, z, yaw_grados=0):
        pitch_rad = 180 * robomath.pi / 180
        yaw_rad = yaw_grados * robomath.pi / 180
        pose_objetivo = robomath.transl(x, y, z) * robomath.rotz(yaw_rad) * robomath.roty(pitch_rad)

        angulos_calculados = self.validar_alcance_y_obtener_angulos(pose_objetivo)
        if angulos_calculados:
            if self.modo_simulacion:
                time.sleep(0.1)
                self.robot.MoveL(pose_objetivo)
            else:
                self.robot.setJoints(angulos_calculados)
                angulos_rad = self._robodk_a_niryo_rad(angulos_calculados)
                print(f"  -> [MoveL físico] Joints (rad): {[round(r, 3) for r in angulos_rad]}")
                self.robot_fisico.move_joints(angulos_rad)
        else:
            print(f"Error: Coordenada lineal inalcanzable X:{x}, Y:{y}, Z:{z}")

    def accionar_gripper(self, abrir=True):
        estado = "ABRIENDO (Soltando)" if abrir else "CERRANDO (Agarrando)"
        print(f"--- {estado} GRIPPER ---")
        time.sleep(0.5)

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

    def agarrar(self, x, y, yaw_grados=0):
        print(f"Iniciando agarre en X:{x}, Y:{y}")
        if not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
        self.mover_lineal(x, y, self.z_mesa, yaw_grados)
        self.accionar_gripper(abrir=False)
        self.mover_lineal(x, y, self.z_seguro, yaw_grados)
        return True

    def soltar(self, x, y, yaw_grados=0):
        print(f"Iniciando depósito en X:{x}, Y:{y}")
        if not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
        self.mover_lineal(x, y, self.z_mesa, yaw_grados)
        self.accionar_gripper(abrir=True)
        self.mover_lineal(x, y, self.z_seguro, yaw_grados)
        return True


if __name__ == "__main__":

    # 1. Definir MODO de trabajo y solicitar IP si aplica
    modo_sim_activado = False  # Setear a True para simulación, o False para control real
    ip_ingresada = "192.168.0.107"

    if not modo_sim_activado:
        print("\n--- INICIO DE ENTORNO FÍSICO ---")
        entrada_ip = input(f"Ingresa la IP del Robot Niryo (presiona ENTER para usar {ip_ingresada}): ").strip()
        if entrada_ip != "":
            ip_ingresada = entrada_ip

    # Inicializa controlador
    controlador = ModuloControlRobot(modo_simulacion=modo_sim_activado, tipo_robot="Niryo", ip_robot=ip_ingresada)

    # 2. Coordenadas "Inline" emuladas (provenientes de la salida del VLM JSON y Módulo 3)
    x_cubo = 217.78
    y_cubo = 156.54
    x_bandeja = 150.0
    y_bandeja = 10.0
    yaw_rotacion = 0

    # 3. Ciclo de Ejecución de la Acción
    print(f"\nEjecutando Tarea (Pick en {x_cubo},{y_cubo} -> Place en {x_bandeja},{y_bandeja})")

    exito = controlador.agarrar(x_cubo, y_cubo, yaw_grados=yaw_rotacion)

    if exito:
        controlador.soltar(x_bandeja, y_bandeja, yaw_grados=yaw_rotacion)
        print("\nSecuencia de Módulo 4 finalizada correctamente.")
    else:
        print("\nFallo en el alcance de la coordenada. Secuencia abortada.")

    # Cierre de la instancia en segundo plano
    if not modo_sim_activado:
        print("Cerrando motor de cálculo en segundo plano.")
        controlador.RDK.CloseRoboDK()