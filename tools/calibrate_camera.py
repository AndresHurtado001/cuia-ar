#!/usr/bin/env python3
"""Genera el tablero CharUco y calibra la cámara.

Uso:
    python tools/calibrate_camera.py --camera 0

El resultado se guarda en ``camara.py`` (en la raíz del repositorio) con las
variables ``cameraMatrix`` y ``distCoeffs`` que usa ``main.py``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.config import (  # noqa: E402
    CHARUCO_COLUMNAS,
    CHARUCO_DICT,
    CHARUCO_FILAS,
    CHARUCO_TAMCASILLA,
    CHARUCO_TAMMARCADOR,
)


def crear_tablero() -> cv2.aruco.CharucoBoard:
    diccionario = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT)
    return cv2.aruco.CharucoBoard(
        (CHARUCO_FILAS, CHARUCO_COLUMNAS),
        CHARUCO_TAMCASILLA,
        CHARUCO_TAMMARCADOR,
        diccionario,
    )


def generar_imagen(tablero: cv2.aruco.CharucoBoard, salida: Path) -> None:
    imagen = tablero.generateImage((CHARUCO_FILAS * 100, CHARUCO_COLUMNAS * 100))
    cv2.imwrite(str(salida), imagen)
    ancho_mm = CHARUCO_FILAS * CHARUCO_TAMCASILLA * 1000
    alto_mm = CHARUCO_COLUMNAS * CHARUCO_TAMCASILLA * 1000
    print(f"Tablero guardado en {salida}")
    print(f"Imprímelo a {ancho_mm:.0f} x {alto_mm:.0f} mm (sin escalar).")


def capturar(camera: int) -> tuple[list, list, int, int]:
    tablero = crear_tablero()
    detector = cv2.aruco.CharucoDetector(tablero)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {camera}")

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    esquinas: list = []
    ids: list = []
    intervalo = 0.4  # segundos entre capturas
    ultima = 0.0

    print("Muestra el tablero desde distintos ángulos.")
    print("Pulsa ESC para terminar la captura.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            ahora = time.time()
            if ahora - ultima > intervalo:
                corners, ids_detectados, _, _ = detector.detectBoard(frame)
                if ids_detectados is not None and len(ids_detectados) >= 6:
                    esquinas.append(corners)
                    ids.append(ids_detectados)
                    ultima = ahora

            if ids:
                cv2.aruco.drawDetectedCornersCharuco(frame, esquinas[-1], ids[-1])

            cv2.putText(
                frame,
                f"Capturas: {len(esquinas)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
            cv2.imshow("Calibracion CharUco", frame)
            if cv2.waitKey(20) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return esquinas, ids, ancho, alto


def calibrar(esquinas: list, ids: list, ancho: int, alto: int):
    tablero = crear_tablero()
    camera_matrix = np.array(
        [[1000.0, 0.0, ancho / 2.0], [0.0, 1000.0, alto / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        + cv2.CALIB_RATIONAL_MODEL
        + cv2.CALIB_FIX_ASPECT_RATIO
    )
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    return cv2.aruco.calibrateCameraCharucoExtended(
        charucoCorners=esquinas,
        charucoIds=ids,
        board=tablero,
        imageSize=(ancho, alto),
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
        flags=flags,
        criteria=criterio,
    )


def guardar_camara(camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> Path:
    salida = RAIZ / "camara.py"
    with salida.open("w", encoding="utf-8") as fichero:
        fichero.write("import numpy as np\n\n")
        fichero.write(f"cameraMatrix = np.{camera_matrix!r}\n")
        fichero.write(f"distCoeffs = np.{dist_coeffs!r}\n")
    return salida


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Índice de cámara")
    parser.add_argument(
        "--board-out",
        type=Path,
        default=RAIZ / "charuco_board.png",
        help="Ruta donde guardar la imagen del tablero",
    )
    parser.add_argument(
        "--solo-tablero",
        action="store_true",
        help="Solo genera la imagen del tablero, sin calibrar",
    )
    args = parser.parse_args()

    tablero = crear_tablero()
    generar_imagen(tablero, args.board_out)
    if args.solo_tablero:
        return 0

    esquinas, ids, ancho, alto = capturar(args.camera)
    if len(esquinas) < 3:
        print("No hay capturas suficientes para calibrar.", file=sys.stderr)
        return 1

    print(f"Calibrando con {len(esquinas)} capturas...")
    ret, camera_matrix, dist_coeffs, *_ = calibrar(esquinas, ids, ancho, alto)
    print(f"Error de reproyección: {ret:.4f} px")
    print(f"Matriz intrínseca:\n{camera_matrix}")
    print(f"Coeficientes de distorsión:\n{dist_coeffs.ravel()}")

    salida = guardar_camara(camera_matrix, dist_coeffs)
    print(f"Calibración guardada en {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
