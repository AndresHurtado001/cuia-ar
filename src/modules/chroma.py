import cv2
import numpy as np

from ..config import CHROMA_LOWER, CHROMA_UPPER


class ChromaKey:
    def __init__(self, lower=None, upper=None):
        self.lower = lower if lower is not None else CHROMA_LOWER
        self.upper = upper if upper is not None else CHROMA_UPPER
        self.fondo = None

    def set_fondo(self, imagen, tamano=(640, 480)):
        self.fondo = cv2.resize(imagen, tamano)

    def set_fondo_color(self, color=(0, 255, 0)):
        self.fondo = np.full((480, 640, 3), color, dtype=np.uint8)

    def aplicar(self, frame):
        if self.fondo is None:
            self.fondo = np.full(frame.shape, (0, 255, 0), dtype=np.uint8)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mascara = cv2.inRange(hsv, self.lower, self.upper)
        mascara = cv2.GaussianBlur(mascara, (5, 5), 0)
        mascara_fondo = np.stack((mascara, mascara, mascara), axis=2)
        mascara_primerplano = cv2.bitwise_not(mascara_fondo)
        if self.fondo.shape != frame.shape:
            self.fondo = cv2.resize(self.fondo, (frame.shape[1], frame.shape[0]))
        fondo_resized = self.fondo
        if len(fondo_resized.shape) == 2:
            fondo_resized = cv2.cvtColor(fondo_resized, cv2.COLOR_GRAY2BGR)
        primerplano = cv2.bitwise_and(frame, mascara_primerplano)
        fondo = cv2.bitwise_and(fondo_resized, mascara_fondo)
        return cv2.bitwise_or(primerplano, fondo)
