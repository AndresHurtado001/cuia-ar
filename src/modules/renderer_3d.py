import os
import numpy as np
import pygfx as gfx
import pylinalg as la
from rendercanvas.offscreen import RenderCanvas


class ModeloGLTF:
    def __init__(self, ruta_modelo=None):
        self.model_obj = None
        self.gltf = None
        self.current_action = None
        self.indice_animacion = None
        if ruta_modelo:
            self.cargar(ruta_modelo)

    def cargar(self, ruta_modelo):
        if not os.path.exists(ruta_modelo):
            return False
        if self.model_obj:
            self.model_obj.remove()
        self.gltf = gfx.load_gltf(ruta_modelo)
        self.seleccionar_escena()
        return True

    def seleccionar_escena(self, indice=None):
        if self.gltf:
            if indice is None:
                self.model_obj = self.gltf.scene if self.gltf.scene is not None else self.gltf.scenes[0]
            else:
                self.model_obj = self.gltf.scenes[indice]

    def escalar(self, escala):
        if isinstance(escala, tuple):
            self.model_obj.local.scale = (escala[0], escala[1], escala[2])
        else:
            self.model_obj.local.scale = (escala, escala, escala)

    def rotar(self, rotacion):
        q = la.quat_from_euler(rotacion)
        self.model_obj.local.rotation = la.quat_mul(q, self.model_obj.local.rotation)

    def trasladar(self, posicion):
        self.model_obj.local.position = posicion

    def flotar(self):
        deltaZ = -self.model_obj.get_world_bounding_box()[0][2]
        pos = np.array(self.model_obj.local.position)
        pos[2] += deltaZ
        self.trasladar(pos)

    def animaciones(self):
        if not self.gltf or not self.gltf.animations:
            return []
        nombres = []
        for i, animation in enumerate(self.gltf.animations):
            nombre = animation.name if animation.name else f"Anim_{i}"
            nombres.append(nombre)
        return nombres

    def animar(self, nombre):
        if not self.gltf or not self.gltf.animations:
            return False
        for i, animation in enumerate(self.gltf.animations):
            nombre_animacion = animation.name if animation.name else f"Anim_{i}"
            if nombre_animacion == nombre:
                self.indice_animacion = i
                self.current_action = animation
                return True
        return False


class EscenaPYGFX:
    def __init__(self, fov, ancho, alto):
        self.mixer = gfx.AnimationMixer()
        self.clock = gfx.Clock()
        self.scene = gfx.Scene()
        self.scene.background = None
        self.canvas = RenderCanvas(size=(ancho, alto))
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.camera = gfx.PerspectiveCamera(fov, aspect=ancho / alto, width=ancho, height=alto, depth_range=(0.1, 1000))

    def iluminar(self, intensidad=1.0):
        ambient_light = gfx.AmbientLight(intensidad)
        self.scene.add(ambient_light)

    def agregar_modelo(self, modelo):
        self.scene.add(modelo.model_obj)
        if modelo.indice_animacion is not None:
            action = self.mixer.clip_action(modelo.current_action)
            action.play()
            self.mixer.update(0.0)

    def ilumina_modelo(self, modelo, intensidad=0.5):
        radio = modelo.model_obj.get_world_bounding_sphere()[3]
        posicion = modelo.model_obj.local.position
        luces = [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1), (1, 1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, -1)]
        for posluz in luces:
            light = gfx.DirectionalLight(color=(1, 1, 1), intensity=intensidad)
            pos = np.sum([[posicion], [posluz]], axis=0)
            pos = pos / np.linalg.norm(pos) * 2 * radio
            light.local.position = pos
            light.look_at(posicion)
            self.scene.add(light)

    def actualizar_camara(self, matriz):
        self.camera.local.matrix = matriz

    def mostrar_ejes(self, size=1.0, thickness=2):
        axis = gfx.AxesHelper(size, thickness)
        self.scene.add(axis)

    def limpiar(self):
        for child in list(self.scene.children):
            if not isinstance(child, gfx.AmbientLight) and not isinstance(child, gfx.DirectionalLight) and not isinstance(child, gfx.AxesHelper):
                self.scene.remove(child)

    def render(self):
        dt = self.clock.get_delta()
        self.mixer.update(dt)
        self.renderer.render(self.scene, self.camera)
        return np.array(self.canvas.draw())
