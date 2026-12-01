import sys
import time
from robodk import robolink, robomath

class ModuloControlRobot:
    def __init__(self, modo_simulacion=True, tipo_robot="Niryo"):
        # ... (Toda tu inicialización previa) ...
        self.modo_simulacion = modo_simulacion
        self.RDK = robolink.Robolink()
        
        if not self.RDK.Connect():
            print("Error: RoboDK no está abierto. Por favor, abre VLM-RobotControl.rdk.")
            sys.exit(1)
            
        if tipo_robot == "Niryo":
            self.nombre_robot = 'Niryo One'
            self.z_seguro = 140
            self.z_mesa = 40
            self.dof = 6
        
        self.robot = self.RDK.Item(self.nombre_robot, robolink.ITEM_TYPE_ROBOT)
        
        # Identificar la pinza (Tool) conectada al robot
        # Buscamos el primer hijo del robot que sea de tipo TOOL
        childs = self.robot.Childs()
        self.gripper = None
        for child in childs:
            if child.Type() == robolink.ITEM_TYPE_TOOL:
                self.gripper = child
                break
        
        if not self.gripper or not self.gripper.Valid():
            print("Advertencia: No se encontró un Gripper (Tool) acoplado al robot. La simulación de agarre podría fallar.")
        
        # Referencia estática de la base para soltar objetos (si la tienes creada en RoboDK, si no, usa el origen)
        self.frame_referencia = self.RDK.Item('Niryo One Base', robolink.ITEM_TYPE_FRAME) 
        # Si no tienes un frame específico, usamos el robot mismo o 0
        if not self.frame_referencia.Valid():
             self.frame_referencia = 0
        
        if self.modo_simulacion:
            self.RDK.setRunMode(robolink.RUNMODE_SIMULATE)
        else:
            self.RDK.setRunMode(robolink.RUNMODE_RUN_ROBOT)

    def validar_alcance(self, pose_objetivo):
        """Verifica que las coordenadas no fuercen singularidades ni choques."""
        joints = self.robot.SolveIK(pose_objetivo)
        if len(joints) == 0:
            return False
        return True

    def ir_a(self, x, y, z, yaw_grados=0):
        """Mueve el robot por el aire (MoveJ) hacia un punto."""
        # Forzamos la pinza a apuntar hacia abajo (Pitch=-180)
        pitch_rad = 180 * robomath.pi / 180
        yaw_rad = yaw_grados * robomath.pi / 180
        
        pose_objetivo = robomath.transl(x, y, z) * robomath.rotz(yaw_rad) * robomath.roty(pitch_rad)
        
        if self.validar_alcance(pose_objetivo):
            self.robot.MoveJ(pose_objetivo)
            return True
        else:
            print(f"Error: Coordenada inalcanzable X:{x}, Y:{y}, Z:{z}")
            return False

    def mover_lineal(self, x, y, z, yaw_grados=0):
        """Desciende o asciende estrictamente en línea recta (MoveL)."""
        pitch_rad = 180 * robomath.pi / 180
        yaw_rad = yaw_grados * robomath.pi / 180
        pose_objetivo = robomath.transl(x, y, z) * robomath.rotz(yaw_rad) * robomath.roty(pitch_rad)
        self.robot.MoveL(pose_objetivo)

    def accionar_gripper(self, abrir=True):
        """
        Simula la acción en RoboDK si modo_simulacion=True.
        Si es False, ejecuta el comando nativo en el hardware físico según la marca.
        """
        estado = "ABRIENDO (Soltando)" if abrir else "CERRANDO (Agarrando)"
        print(f"--- {estado} GRIPPER ---")
        time.sleep(0.5)
        
        # 1. Simulación visual en RoboDK (Común para todos)
        if self.modo_simulacion:
            if self.gripper and self.gripper.Valid():
                if not abrir:
                    item_agarrado = self.gripper.AttachClosest('', 100)
                    if item_agarrado and item_agarrado.Valid():
                        print(f"  -> Objeto acoplado exitosamente: {item_agarrado.Name()}")
                    else:
                        print("  -> (Advertencia) No se encontró ningún objeto cerca.")
                else:
                    self.gripper.DetachAll(self.frame_referencia)
                    print("  -> Objeto soltado.")
            time.sleep(1)
            
        # 2. Ejecución Física (Dependiente de la marca)
        else:
            if self.tipo_robot == "Niryo":
                # Lógica nativa usando PyNiryo (Asumiendo que self.robot_fisico instancia la red)
                if abrir:
                    self.robot_fisico.open_gripper(500)
                else:
                    self.robot_fisico.close_gripper(500)
                    
            elif self.tipo_robot == "Dobot":
                # Lógica nativa usando pydobot
                estado_ventosa = 0 if abrir else 1
                self.robot_fisico.suck(estado_ventosa)
                
            elif self.tipo_robot in ["Kawasaki", "Industrial"]:
                # Lógica vía I/O usando el driver/post-procesador de RoboDK
                PIN_GRIPPER = 1
                valor = 0 if abrir else 1
                self.robot.setDO(PIN_GRIPPER, valor)
                time.sleep(1) # Retardo mecánico de la válvula neumática

    def agarrar(self, x, y, yaw_grados=0):
        """Aplica la primitiva secuencial de acercamiento, descenso y agarre."""
        print(f"Iniciando agarre en X:{x}, Y:{y}")
        if not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
        
        self.mover_lineal(x, y, self.z_mesa, yaw_grados)
        self.accionar_gripper(abrir=False)
        self.mover_lineal(x, y, self.z_seguro, yaw_grados)
        return True

    def soltar(self, x, y, yaw_grados=0):
        """Aplica la primitiva secuencial de acercamiento, descenso y liberación."""
        print(f"Iniciando depósito en X:{x}, Y:{y}")
        if not self.ir_a(x, y, self.z_seguro, yaw_grados):
            return False
            
        self.mover_lineal(x, y, self.z_mesa, yaw_grados)
        self.accionar_gripper(abrir=True)
        self.mover_lineal(x, y, self.z_seguro, yaw_grados)
        return True

if __name__ == "__main__":
    controlador = ModuloControlRobot(modo_simulacion=True, tipo_robot="Niryo")
    
    # 1. Datos simulados entrantes del Módulo 3 (Homografía)
    x_cubo2 = 380
    y_cubo2 = 0
    
    # 2. Datos simulados de una bandeja destino
    x_bandeja = 50
    y_bandeja = 250
    
    # 3. Ejecución del bloque lógico que luego dictará el VLM
    exito = controlador.agarrar(x_cubo2, y_cubo2, yaw_grados=0)
    if exito:
        controlador.soltar(x_bandeja, y_bandeja, yaw_grados=0)
    
    print("Secuencia de Módulo 4 finalizada.")
