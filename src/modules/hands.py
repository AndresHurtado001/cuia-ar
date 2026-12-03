import mediapipe as mp
import cv2
import numpy as np
import os


MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'dnn', 'hand_landmarker.task')


class HandTracker:
    def __init__(self, max_num_hands=1, min_detection_confidence=0.7):
        self.mp_drawing = mp.tasks.vision.drawing_utils
        self.mp_connections = mp.tasks.vision.HandLandmarksConnections

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.gesto = None
        self.landmarks = None
        self._timestamp = 0
        self.mirror = False

    def procesar(self, frame_rgb):
        self._timestamp += 1
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.landmarker.detect_for_video(mp_image, self._timestamp)

        self.landmarks = None
        self.gesto = None
        info = None

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            self.landmarks = hand_landmarks
            mano = results.handedness[0][0].category_name if results.handedness else "Right"
            self.mirror = self._detectar_mirror(hand_landmarks, mano)
            self.gesto = self._clasificar_gesto(hand_landmarks, mano)
            info = self._info_palma(hand_landmarks, mano, frame_rgb.shape)
            return self.gesto, hand_landmarks, info
        return None, None, None

    def dibujar(self, frame, landmarks):
        if landmarks is None:
            return
        self.mp_drawing.draw_landmarks(
            frame, landmarks,
            self.mp_connections.HAND_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2, circle_radius=3
            ),
            connection_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(255, 255, 255), thickness=1
            ),
        )
        for i, lm in enumerate(landmarks):
            x = int(lm.x * frame.shape[1])
            y = int(lm.y * frame.shape[0])
            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
            cv2.putText(frame, str(i), (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    def _detectar_mirror(self, landmarks, mano):
        if mano == "Right":
            return landmarks[4].x > landmarks[5].x
        else:
            return landmarks[4].x < landmarks[5].x

    def _dedos_extendidos(self, landmarks, mano):
        tips = [8, 12, 16, 20]
        dedos = []
        pulgar_arriba = False
        if self.mirror:
            if mano == "Right":
                pulgar_arriba = landmarks[4].x > landmarks[3].x
            else:
                pulgar_arriba = landmarks[4].x < landmarks[3].x
        else:
            if mano == "Right":
                pulgar_arriba = landmarks[4].x < landmarks[3].x
            else:
                pulgar_arriba = landmarks[4].x > landmarks[3].x
        dedos.append(1 if pulgar_arriba else 0)
        for tip in tips:
            dedos.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)
        return dedos

    def _clasificar_gesto(self, landmarks, mano):
        dedos = self._dedos_extendidos(landmarks, mano)
        total = sum(dedos)
        if total == 5:
            return "abierta"
        if total == 0:
            return "puño"
        return None

    def _info_palma(self, landmarks, mano, shape):
        h, w = shape[:2]
        palm_base = [5, 9, 13, 17]
        cx = int(sum(landmarks[i].x for i in palm_base) / len(palm_base) * w)
        cy = int(sum(landmarks[i].y for i in palm_base) / len(palm_base) * h)
        dx = landmarks[9].x - landmarks[0].x
        dy = landmarks[9].y - landmarks[0].y
        angle = np.degrees(np.arctan2(dy, dx))

        if self.mirror:
            facing = (mano == "Right" and landmarks[4].x > landmarks[5].x) or \
                     (mano == "Left" and landmarks[4].x < landmarks[5].x)
        else:
            facing = (mano == "Right" and landmarks[4].x < landmarks[5].x) or \
                     (mano == "Left" and landmarks[4].x > landmarks[5].x)

        return {"facing": facing, "cx": cx, "cy": cy, "angle": angle, "mirror": self.mirror}
