import re
import os


class CommandInterpreter:
    def __init__(self, media_dir="media"):
        self.media_dir = media_dir
        self.modelos_disponibles = self._escanear_modelos()

    def _escanear_modelos(self):
        modelos = {}
        if os.path.exists(self.media_dir):
            for f in os.listdir(self.media_dir):
                if f.endswith('.glb') or f.endswith('.gltf'):
                    nombre = os.path.splitext(f)[0].lower()
                    modelos[nombre] = os.path.join(self.media_dir, f)
        return modelos

    def interpretar_voz(self, texto):
        if texto is None:
            return None
        texto = texto.lower().strip()
        if not texto:
            return None

        if re.search(r'\b(salir|cerrar|terminar|exit|quit)\b', texto):
            return ("salir", None)

        if re.search(r'\b(activar|encender|prender)\b.*\b(croma|fondo)\b', texto):
            return ("croma_on", None)

        if re.search(r'\b(desactivar|apagar|quitar)\b.*\b(croma|fondo)\b', texto):
            return ("croma_off", None)

        m = re.search(r'\b(mostrar|cargar|poner|abrir)\b\s+(\w+)', texto)
        if m:
            nombre = m.group(2).lower()
            if nombre in self.modelos_disponibles:
                return ("cargar_modelo", self.modelos_disponibles[nombre])
            for key, path in self.modelos_disponibles.items():
                if nombre in key or key in nombre:
                    return ("cargar_modelo", path)

        m = re.search(r'\bescalar\b.*?\b(\d+)\b', texto)
        if m:
            factor = float(m.group(1))
            return ("escalar", factor)

        m = re.search(r'\bescala\b.*?\b(mitad|doble|triple|dobl(e|ar))\b', texto)
        if m:
            word = m.group(1)
            if word in ("mitad",):
                return ("escalar", 0.5)
            elif word in ("doble", "doblar"):
                return ("escalar", 2.0)
            elif word in ("triple",):
                return ("escalar", 3.0)

        m = re.search(r'\b(rotar|girar)\b.*?(\d+)', texto)
        if m:
            grados = float(m.group(2))
            return ("rotar", grados)

        if re.search(r'\b(registrar|guardar)\b.*\b(rostro|cara|face)\b', texto):
            return ("registrar_rostro", None)

        if re.search(r'\b(reconocimiento|face)\b.*\b(activar|on|encender)\b', texto) or \
           re.search(r'\b(activar|on|encender)\b.*\b(reconocimiento|face)\b', texto):
            return ("face_on", None)

        if re.search(r'\b(reconocimiento|face)\b.*\b(desactivar|off|apagar)\b', texto) or \
           re.search(r'\b(desactivar|off|apagar)\b.*\b(reconocimiento|face)\b', texto):
            return ("face_off", None)

        if re.search(r'\b(sigue|seguir|tracking)\b.*\b(cara|rostro|face)\b', texto) or \
           re.search(r'\bmodelo\b.*\b(sigue|siga)\b', texto):
            return ("seguir_cara", None)

        return ("desconocido", texto)

    def interpretar_gesto(self, gesto):
        if gesto is None:
            return None
        mapa = {
            "abierta": ("escalar_mas", None),
            "puño": ("escalar_menos", None),
        }
        return mapa.get(gesto, None)
