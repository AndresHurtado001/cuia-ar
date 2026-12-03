import cv2
import time
import numpy as np


class VideoCapture:
    def __init__(self, cam_id=0, backend=cv2.CAP_ANY):
        self._cap = cv2.VideoCapture(cam_id, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {cam_id} con backend {backend}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self):
        ret, frame = self._cap.read()
        if not ret:
            return False, None
        return True, frame

    def release(self):
        self._cap.release()

    def is_opened(self):
        return self._cap.isOpened()
