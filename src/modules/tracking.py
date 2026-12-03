import cv2
import numpy as np


class CharucoTracker:
    def __init__(self, diccionario, filas, columnas, tamcasilla, tammarcador):
        self.diccionario = cv2.aruco.getPredefinedDictionary(diccionario)
        self.tablero = cv2.aruco.CharucoBoard((filas, columnas), tamcasilla, tammarcador, self.diccionario)
        self.detector = cv2.aruco.CharucoDetector(self.tablero)

    def detectar(self, frame):
        bboxs, ids, markerCorners, markerIds = self.detector.detectBoard(frame)
        return bboxs, ids, markerCorners, markerIds

    def detectar_pose(self, frame, cameraMatrix, distCoeffs):
        bboxs, ids, _, _ = self.detector.detectBoard(frame)
        if ids is not None and len(ids) >= 4:
            ret, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(bboxs, ids, self.tablero, cameraMatrix, distCoeffs, None, None)
            if ret:
                return True, rvec, tvec, bboxs, ids
        return False, None, None, None, None

    def dibujar(self, frame, bboxs, ids, rvec=None, tvec=None, cameraMatrix=None, distCoeffs=None):
        if bboxs is not None and len(bboxs) > 0:
            cv2.aruco.drawDetectedCornersCharuco(frame, bboxs, ids, (0, 255, 0))
        if rvec is not None and tvec is not None:
            cv2.drawFrameAxes(frame, cameraMatrix, distCoeffs, rvec, tvec, 0.05)


class ArucoTracker:
    def __init__(self, diccionario=cv2.aruco.DICT_5X5_50, marker_id=0, marker_size=0.17):
        self.marker_id = marker_id
        self.marker_size = marker_size
        self.diccionario = cv2.aruco.getPredefinedDictionary(diccionario)
        self.detector = cv2.aruco.ArucoDetector(self.diccionario)
        self.objPoints = np.array([
            [-marker_size / 2.0, marker_size / 2.0, 0.0],
            [marker_size / 2.0, marker_size / 2.0, 0.0],
            [marker_size / 2.0, -marker_size / 2.0, 0.0],
            [-marker_size / 2.0, -marker_size / 2.0, 0.0]
        ])

    def detectar_pose(self, frame, cameraMatrix, distCoeffs):
        bboxs, ids, _ = self.detector.detectMarkers(frame)
        if ids is not None and self.marker_id in ids:
            idx = np.where(ids == self.marker_id)[0][0]
            ret, rvec, tvec = cv2.solvePnP(self.objPoints, bboxs[idx], cameraMatrix, distCoeffs)
            if ret:
                return True, rvec, tvec, bboxs, ids
        return False, None, None, None, None

    def dibujar(self, frame, bboxs, ids, rvec=None, tvec=None, cameraMatrix=None, distCoeffs=None):
        if bboxs is not None and ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, bboxs, ids, (0, 255, 0))
        if rvec is not None and tvec is not None:
            cv2.drawFrameAxes(frame, cameraMatrix, distCoeffs, rvec, tvec, 0.05)
