import cv2
import numpy as np
import json
import os

from ..config import FACE_CONFIDENCE, FACE_NMS_THRESHOLD
from ..utils.text_utils import put_text


class FaceRecognizer:
    def __init__(self, db_path="src/known_faces/database.json"):
        self.db_path = db_path
        detector_path = os.path.join(os.path.dirname(__file__), '..', '..', 'dnn', 'face_detection_yunet_2023mar.onnx')
        recognizer_path = os.path.join(os.path.dirname(__file__), '..', '..', 'dnn', 'face_recognition_sface_2021dec.onnx')
        self.detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), FACE_CONFIDENCE, FACE_NMS_THRESHOLD, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")
        self.known_faces = {}
        self.ultima_identidad = None
        self._cargar_db()

    def _cargar_db(self):
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                data = json.load(f)
                for nombre, embedding in data.items():
                    self.known_faces[nombre] = np.array(embedding, dtype=np.float32)

    def _guardar_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {}
        for nombre, embedding in self.known_faces.items():
            data[nombre] = embedding.tolist()
        with open(self.db_path, 'w') as f:
            json.dump(data, f)

    def detectar(self, frame):
        h, w, _ = frame.shape
        self.detector.setInputSize((w, h))
        retval, faces = self.detector.detect(frame)
        if retval and faces is not None and len(faces) > 0:
            return faces
        return None

    def reconocer(self, frame, faces):
        if faces is None or len(faces) == 0:
            self.ultima_identidad = None
            return None, None
        mejor_face = faces[0]
        for face in faces:
            if face[4] > mejor_face[4]:
                mejor_face = face
        if mejor_face[4] < 0.5:
            return None, None
        x1, y1, w_f, h_f = map(int, mejor_face[:4])
        aligned = self.recognizer.alignCrop(frame, mejor_face[:4])
        feature = self.recognizer.feature(aligned)

        mejor_nombre = None
        mejor_dist = float('inf')
        for nombre, emb in self.known_faces.items():
            dist = np.linalg.norm(feature - emb)
            if dist < mejor_dist:
                mejor_dist = dist
                mejor_nombre = nombre

        if mejor_dist < 1.0 and mejor_nombre is not None:
            self.ultima_identidad = mejor_nombre
            return mejor_nombre, mejor_dist
        self.ultima_identidad = None
        return None, None

    def registrar(self, frame, faces, nombre):
        if faces is None or len(faces) == 0:
            return False
        mejor_face = faces[0]
        for face in faces:
            if face[4] > mejor_face[4]:
                mejor_face = face
        aligned = self.recognizer.alignCrop(frame, mejor_face[:4])
        feature = self.recognizer.feature(aligned)
        self.known_faces[nombre] = feature
        self._guardar_db()
        return True

    def dibujar(self, frame, faces, identidad=None):
        if faces is None:
            return frame
        for face in faces:
            x1, y1, w_f, h_f = map(int, face[:4])
            cv2.rectangle(frame, (x1, y1), (x1 + w_f, y1 + h_f), (0, 255, 0), 2)
            if identidad:
                put_text(frame, identidad, (x1, y1 - 10), color=(0, 255, 0), size=0.7)
        return frame
