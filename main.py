#!/usr/bin/env python3
"""
CUIA AR — Aplicación principal integrada
- Realidad Aumentada con marcadores CharUco/ArUco + modelos 3D
- Reconocimiento de voz (segundo plano)
- Reconocimiento facial
- Gestos de mano para interactuar con modelos 3D
"""

import cv2
import numpy as np
import pylinalg as la
import threading
import queue
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    CAM_ID, CAM_BACKEND,
    CHARUCO_DICT, CHARUCO_FILAS, CHARUCO_COLUMNAS,
    CHARUCO_TAMCASILLA, CHARUCO_TAMMARCADOR,
    AR_MARKER_ID, AR_MARKER_SIZE,
    RENDER_WIDTH, RENDER_HEIGHT,
    MEDIA_DIR, WINDOW_TITLE,
    KNOWN_FACES_DB
)
try:
    from src.modules.video import VideoCapture
    from src.modules.chroma import ChromaKey
    from src.modules.tracking import CharucoTracker, ArucoTracker
    from src.modules.renderer_3d import ModeloGLTF, EscenaPYGFX
    from src.modules.face_recognition import FaceRecognizer
    from src.modules.hands import HandTracker
    from src.modules.speech import SpeechRecognizer
    from src.modules.commands import CommandInterpreter
    from src.utils.transform import fromOpencvToPygfx, fov
    from src.utils.blending import alphaBlending
    from src.utils.display import Display, put_text
except ImportError as e:
    print(f"Error importando módulos: {e}")
    print("Asegúrate de tener todas las dependencias instaladas:")
    print("  pip install opencv-python numpy mediapipe speechrecognition pygfx pylinalg rendercanvas pyaudio")
    sys.exit(1)


cmd_queue = queue.Queue()
stop_event = threading.Event()
state = None


class AppState:
    def __init__(self):
        self.chroma_active = False
        self.face_active = False
        self.modelo = None
        self.modelo_path = None
        self.escala = 1.0
        self.ultimo_nombre = None
        self.gesto_actual = None
        self.running = True
        self.show_help = False
        self.show_hands = False
        self.zoom = 1.0
        self._smooth_scale = 1.0
        self._target_rot_y = 0.0
        self._smooth_rot_y = 0.0
        self._modelo_initial_rot = None

        self.frame_count = 0
        self.face_skip = 10
        self.hand_skip = 2
        self.ar_skip = 2

        self._faces_cache = None
        self._landmarks_cache = None
        self._pose_cache = (False, None, None, None, None, None)
        self._rvec_smooth = None
        self._tvec_smooth = None
        self._hand_info = None
        self._last_hand_angle = 0.0
        self.show_glove = False
        self.glove_modelo = None
        self.glove_escena = None


def background_speech():
    speech = SpeechRecognizer()
    while not stop_event.is_set():
        try:
            texto = speech.escuchar()
            if texto:
                cmd_queue.put(texto)
        except Exception:
            pass


def cargar_matriz_camara():
    try:
        import camara
        return camara.cameraMatrix, camara.distCoeffs
    except ImportError:
        pass
    cap = cv2.VideoCapture(CAM_ID, CAM_BACKEND)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cameraMatrix = np.array([[1000, 0, ancho / 2],
                             [0, 1000, alto / 2],
                             [0, 0, 1]], dtype=np.float64)
    distCoeffs = np.zeros((5, 1))
    return cameraMatrix, distCoeffs


def cargar_modelo(escena, path):
    if not path or not os.path.exists(path):
        return
    if state.modelo_path == path:
        return
    nuevo = ModeloGLTF(path)
    if nuevo.model_obj is None:
        return
    escena.limpiar()
    escena.agregar_modelo(nuevo)
    escena.ilumina_modelo(nuevo)
    nuevo.escalar(state.escala)
    state._smooth_scale = state.escala
    state._target_rot_y = 0.0
    state._smooth_rot_y = 0.0
    state._modelo_initial_rot = nuevo.model_obj.local.rotation.copy()
    state.modelo = nuevo
    state.modelo_path = path


def procesar_comandos_voz(cmd_interp, face_recognizer, escena, frame):
    global state
    while not cmd_queue.empty():
        texto = cmd_queue.get()
        accion = cmd_interp.interpretar_voz(texto)
        if accion is None:
            continue
        tipo, valor = accion

        if tipo == "salir":
            print("[VOZ] Saliendo...")
            state.running = False

        elif tipo == "croma_on":
            state.chroma_active = True
            print("[VOZ] Chroma activado")

        elif tipo == "croma_off":
            state.chroma_active = False
            print("[VOZ] Chroma desactivado")

        elif tipo == "cargar_modelo":
            if valor:
                cargar_modelo(escena, valor)
                if state.modelo:
                    print(f"[VOZ] Modelo: {os.path.basename(valor)}")

        elif tipo == "escalar" and state.modelo:
            state.escala = valor
            print(f"[VOZ] Escala: {valor}")

        elif tipo == "rotar" and state.modelo:
            state._target_rot_y += valor
            print(f"[VOZ] Rotación: {valor}°")

        elif tipo == "registrar_rostro":
            faces = face_recognizer.detectar(frame)
            if faces is not None:
                speech_temp = SpeechRecognizer()
                nombre = speech_temp.escuchar_simple()
                if not nombre:
                    nombre = f"persona_{int(time.time())}"
                if face_recognizer.registrar(frame, faces, nombre):
                    print(f"[VOZ] Rostro registrado: {nombre}")
                    state.ultimo_nombre = nombre
            else:
                print("[VOZ] No se detectó rostro")

        elif tipo == "face_on":
            state.face_active = True
            print("[VOZ] Face ON")

        elif tipo == "face_off":
            state.face_active = False
            state.ultimo_nombre = None
            print("[VOZ] Face OFF")

        elif tipo == "seguir_cara":
            state.face_active = True

        elif tipo == "desconocido":
            print(f"[VOZ] No entendí: {valor}")


def escanear_modelos():
    modelos = []
    if os.path.exists(MEDIA_DIR):
        for f in sorted(os.listdir(MEDIA_DIR)):
            if f.endswith('.glb') or f.endswith('.gltf'):
                modelos.append(os.path.join(MEDIA_DIR, f))
    return modelos


def procesar_tecla(key, modelos, escena, display):
    global state
    if key is None or key == 255:
        return

    if key == 27:  # ESC
        state.running = False

    elif key == ord('c'):
        state.chroma_active = not state.chroma_active
        print(f"[TECLA] Chroma {'ON' if state.chroma_active else 'OFF'}")

    elif key == ord('f'):
        state.face_active = not state.face_active
        if not state.face_active:
            state.ultimo_nombre = None
        print(f"[TECLA] Face {'ON' if state.face_active else 'OFF'}")

    elif key == ord('+') or key == ord('='):
        if state.modelo:
            state.escala *= 1.25
            print(f"[TECLA] Escala: {state.escala:.2f}")

    elif key == ord('-') or key == ord('_'):
        if state.modelo:
            state.escala *= 0.8
            print(f"[TECLA] Escala: {state.escala:.2f}")

    elif key == ord('r'):
        if state.modelo:
            state._target_rot_y += 45
            print(f"[TECLA] Rotación: {state._target_rot_y:.0f}°")

    elif key == ord('h'):
        state.show_help = not state.show_help

    elif key == ord('m'):
        state.show_hands = not state.show_hands
        print(f"[TECLA] Manos {'ON' if state.show_hands else 'OFF'}")

    elif key == ord('g'):
        state.show_glove = not state.show_glove
        print(f"[TECLA] Guante AR {'ON' if state.show_glove else 'OFF'}")

    elif key == ord('['):
        state.zoom = max(0.25, state.zoom - 0.25)
        display.set_scale(state.zoom)
        print(f"[TECLA] Zoom: {state.zoom:.0%}")

    elif key == ord(']'):
        state.zoom = min(3.0, state.zoom + 0.25)
        display.set_scale(state.zoom)
        print(f"[TECLA] Zoom: {state.zoom:.0%}")

    elif ord('1') <= key <= ord('9'):
        idx = key - ord('1')
        if idx < len(modelos):
            cargar_modelo(escena, modelos[idx])
            if state.modelo:
                print(f"[TECLA] Modelo: {os.path.basename(modelos[idx])}")


def dibujar_hud(frame, fps, modelos):
    h, w = frame.shape[:2]
    lines = [
        f"FPS: {fps}",
        f"Modelo: {os.path.basename(state.modelo_path) if state.modelo_path else 'N/A'}",
        f"Escala: {state._smooth_scale:.2f}",
        f"Rotación: {state._smooth_rot_y:.0f}°",
        f"Croma: {'ON' if state.chroma_active else 'OFF'}",
        f"Face: {'ON' if state.face_active else 'OFF'}",
        f"Manos: {'ON' if state.show_hands else 'OFF'}",
        f"Guante: {'ON' if state.show_glove else 'OFF'}",
        f"Zoom: {state.zoom:.0%}",
    ]
    if state.ultimo_nombre:
        lines.append(f"Identidad: {state.ultimo_nombre}")
    if state.gesto_actual:
        lines.append(f"Gesto: {state.gesto_actual}")
    if state._hand_info and state.gesto_actual:
        i = state._hand_info
        lines.append(f"Palma: ({i['cx']},{i['cy']}) {i['angle']:.0f}° {'frontal' if i['facing'] else 'reverso'}")
    y0 = 30
    for i, line in enumerate(lines):
        put_text(frame, line, (10, y0 + i * 25), color=(0, 255, 0))

    if state.show_help:
        ayuda = [
            "--- TECLAS ---",
            "1-9  Cargar modelo",
            "+/-  Escalar",
            "R    Rotar 45°",
            "C    Chroma on/off",
            "F    Face on/off",
            "M    Mostrar puntos mano",
            "[/]  Zoom ventana",
            "H    Ocultar ayuda",
            "G    Guante AR on/off",
            "ESC  Salir",
            "",
            "--- GESTOS ---",
            "Abierta (4 dedos)   Escalar +",
            "Puño (0 dedos)      Escalar -",
            "",
            "--- VOZ ---",
            "salir / cerrar / terminar",
            "activar / desactivar croma",
            "mostrar / cargar <modelo>",
            "escalar <n> / escala mitad|doble",
            "rotar <grados>",
            "face on / face off",
            "registrar rostro",
            "seguir cara",
        ]
        if modelos:
            ayuda.append("")
            ayuda.append("--- MODELOS ---")
            for i, m in enumerate(modelos):
                ayuda.append(f"  {i+1}: {os.path.basename(m)}")
        y = 30
        for line in ayuda:
            put_text(frame, line, (w - 280, y), color=(0, 255, 255), size=0.5)
            y += 20
    else:
        put_text(frame, "[H] Ayuda", (w - 100, h - 15), color=(100, 255, 100), size=0.5)


def main():
    global state
    state = AppState()

    print("=== CUIA AR ===")
    print("[1/7] Cámara...", end=" ")
    cap = VideoCapture(CAM_ID, CAM_BACKEND)
    print("OK")

    print("[2/7] Matriz de cámara...", end=" ")
    cameraMatrix, distCoeffs = cargar_matriz_camara()
    print("OK")

    print("[3/7] Trackers CharUco + ArUco...", end=" ")
    charuco = CharucoTracker(CHARUCO_DICT, CHARUCO_FILAS, CHARUCO_COLUMNAS,
                              CHARUCO_TAMCASILLA, CHARUCO_TAMMARCADOR)
    aruco = ArucoTracker(CHARUCO_DICT, AR_MARKER_ID, AR_MARKER_SIZE)
    print("OK")

    print("[4/7] Render 3D (pygfx)...", end=" ")
    fov_val = fov(cameraMatrix, RENDER_WIDTH, RENDER_HEIGHT)
    escena = EscenaPYGFX(fov_val, RENDER_WIDTH, RENDER_HEIGHT)
    escena.iluminar()
    print("OK")

    print("[5/7] Reconocimiento facial...", end=" ")
    face_recognizer = FaceRecognizer(KNOWN_FACES_DB)
    print(f"OK ({len(face_recognizer.known_faces)} rostros conocidos)")

    print("[6/7] Manos (MediaPipe) + Chroma + Guante AR...", end=" ")
    hands = HandTracker()
    chroma = ChromaKey()
    ruta_guante = os.path.join(MEDIA_DIR, "guante.glb")
    if os.path.exists(ruta_guante):
        state.glove_modelo = ModeloGLTF(ruta_guante)
        state.glove_escena = EscenaPYGFX(20, 120, 120)
        state.glove_escena.iluminar()
        state.glove_escena.agregar_modelo(state.glove_modelo)
        state.glove_escena.ilumina_modelo(state.glove_modelo)
        state.glove_modelo.escalar(0.0003)
        print("OK")
    else:
        print("(sin guante) OK")

    print("[7/7] Voz en segundo plano...", end=" ")
    speech_thread = threading.Thread(target=background_speech, daemon=True)
    speech_thread.start()
    print("OK")

    print("\n--- SISTEMA LISTO ---")
    print("Teclas: [1-9] modelo  [+/-] escala  [R] rotar  [C] croma  [F] face  [M] manos  [G] guante  [[/] zoom  [H] ayuda  [ESC] salir")
    print("Voz: 'salir', 'croma on/off', 'mostrar <modelo>', 'escalar <n>', 'rotar <grados>', 'face on/off', 'registrar rostro'")
    print("Gestos: abierta(4 dedos extendidos → escala +)  puño(0 dedos → escala -)")

    modelos = escanear_modelos()
    if modelos:
        print("Modelos 3D disponibles:")
        for i, m in enumerate(modelos):
            print(f"  [{i+1}] {os.path.basename(m)}")

    cmd_interp = CommandInterpreter(MEDIA_DIR)
    display = Display(WINDOW_TITLE)
    fps_times = []
    last_time = time.time()

    while state.running and display.is_running():
        now = time.time()
        fps_times.append(now)
        fps_times = [t for t in fps_times if now - t < 1.0]
        fps = len(fps_times)

        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        state.frame_count += 1
        fc = state.frame_count

        # --- Chroma (rápido, se hace siempre) ---
        if state.chroma_active:
            frame = chroma.aplicar(frame)

        # --- Manos (cada N frames) ---
        if fc % state.hand_skip == 0:
            gesto, landmarks, hand_info = hands.procesar(frame_rgb)
            if gesto == "abierta" and hand_info and not hand_info["facing"]:
                gesto = None
            if gesto:
                state.gesto_actual = gesto
                state._landmarks_cache = landmarks
                if hand_info:
                    state._hand_info = hand_info
                accion = cmd_interp.interpretar_gesto(gesto)
                if accion and state.modelo:
                    tipo = accion[0]
                    if tipo == "escalar_mas":
                        state.escala = min(5.0, state.escala + 0.05)
                        if hand_info:
                            ang = hand_info["angle"]
                            state._target_rot_y += ang - state._last_hand_angle
                            state._last_hand_angle = ang
                    elif tipo == "escalar_menos":
                        state.escala = max(0.1, state.escala - 0.05)
            else:
                state.gesto_actual = None
                state._landmarks_cache = None

        if state.show_hands and state._landmarks_cache is not None:
            hands.dibujar(frame, state._landmarks_cache)
            if state._hand_info:
                i = state._hand_info
                color = (0, 255, 0) if i["facing"] else (0, 0, 255)
                cv2.circle(frame, (i["cx"], i["cy"]), 6, color, -1)
                cv2.putText(frame, "FRENTE" if i["facing"] else "REVERSO",
                            (i["cx"] - 30, i["cy"] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                if state._hand_info:
                    h = state._hand_info
                    cv2.putText(frame, f"mirror={'SI' if h['mirror'] else 'NO'}",
                        (10, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,0), 1)
                ang_rad = np.deg2rad(i["angle"])
                dx, dy = int(40 * np.cos(ang_rad)), int(40 * np.sin(ang_rad))
                cv2.arrowedLine(frame, (i["cx"], i["cy"]),
                                (i["cx"] + dx, i["cy"] + dy), (255, 0, 255), 2)

        # --- Reconocimiento facial (cada N frames) ---
        if state.face_active:
            if fc % state.face_skip == 0:
                faces = face_recognizer.detectar(frame)
                state._faces_cache = faces
                if faces is not None:
                    identidad, _ = face_recognizer.reconocer(frame, faces)
                    if identidad:
                        state.ultimo_nombre = identidad
            frame = face_recognizer.dibujar(frame, state._faces_cache, state.ultimo_nombre)

        # --- AR: detectar marcador y renderizar (cada N frames) ---
        if fc % state.ar_skip == 0:
            ret_pose, rvec, tvec, bboxs, ids = charuco.detectar_pose(frame, cameraMatrix, distCoeffs)
            source = 'charuco'
            if not ret_pose:
                ret_pose, rvec, tvec, bboxs, ids = aruco.detectar_pose(frame, cameraMatrix, distCoeffs)
                source = 'aruco' if ret_pose else None
            state._pose_cache = (ret_pose, rvec, tvec, bboxs, ids, source)
        else:
            ret_pose, rvec, tvec, bboxs, ids, source = state._pose_cache

        if ret_pose:
            alpha = 0.3
            if state._rvec_smooth is None:
                state._rvec_smooth = rvec.copy()
                state._tvec_smooth = tvec.copy()
            else:
                state._rvec_smooth = alpha * rvec + (1 - alpha) * state._rvec_smooth
                state._tvec_smooth = alpha * tvec + (1 - alpha) * state._tvec_smooth
            rvec_s, tvec_s = state._rvec_smooth, state._tvec_smooth
        else:
            rvec_s, tvec_s = rvec, tvec

        if ret_pose and source == 'charuco':
            charuco.dibujar(frame, bboxs, ids, rvec_s, tvec_s, cameraMatrix, distCoeffs)
        elif ret_pose and source == 'aruco':
            aruco.dibujar(frame, bboxs, ids, rvec_s, tvec_s, cameraMatrix, distCoeffs)

        # --- Suavizado de escala y rotación ---
        if state.modelo and state._modelo_initial_rot is not None:
            SCALE_SMOOTH = 0.08
            ROT_SMOOTH = 0.04
            state._smooth_scale += (state.escala - state._smooth_scale) * SCALE_SMOOTH
            state._smooth_rot_y += (state._target_rot_y - state._smooth_rot_y) * ROT_SMOOTH
            state.modelo.escalar(state._smooth_scale)
            yaw_rad = np.deg2rad(state._smooth_rot_y)
            state.modelo.model_obj.local.rotation = la.quat_mul(
                la.quat_from_euler((0, yaw_rad, 0)),
                state._modelo_initial_rot
            )

        if ret_pose and state.modelo:
            pose_matrix = fromOpencvToPygfx(rvec_s, tvec_s)
            escena.actualizar_camara(pose_matrix)
            render_rgba = escena.render()
            if render_rgba.shape[2] == 4:
                render_bgra = cv2.cvtColor(render_rgba, cv2.COLOR_RGBA2BGRA)
                frame_bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                composited = alphaBlending(render_bgra, frame_bgra)
                frame = cv2.cvtColor(composited, cv2.COLOR_BGRA2BGR)

        # --- Guante AR sobre la mano ---
        if state.show_glove and state._hand_info and state.glove_escena and state.glove_modelo:
            hi = state._hand_info
            ang_rad = np.deg2rad(-hi["angle"])
            state.glove_modelo.rotar((0, 0, ang_rad - state._last_hand_angle))
            state._last_hand_angle = -hi["angle"]
            glove_render = state.glove_escena.render()
            if glove_render.shape[2] == 4:
                gr = cv2.cvtColor(glove_render, cv2.COLOR_RGBA2BGRA)
                s = 3.0
                gr = cv2.resize(gr, (int(120 * s), int(120 * s)))
                x0 = hi["cx"] - gr.shape[1] // 2
                y0 = hi["cy"] - gr.shape[0] // 2
                x0 = max(0, min(x0, frame.shape[1] - gr.shape[1]))
                y0 = max(0, min(y0, frame.shape[0] - gr.shape[0]))
                roi = frame[y0:y0+gr.shape[0], x0:x0+gr.shape[1]]
                if roi.shape[:2] == gr.shape[:2]:
                    mascara = gr[:, :, 3] > 0
                    for c in range(3):
                        roi[:, :, c] = np.where(mascara, gr[:, :, c], roi[:, :, c])

        # --- Comandos de voz desde la cola ---
        procesar_comandos_voz(cmd_interp, face_recognizer, escena, frame)

        # --- HUD ---
        dibujar_hud(frame, fps, modelos)

        # --- Mostrar y capturar teclas ---
        key = display.show(frame)
        procesar_tecla(key, modelos, escena, display)

    stop_event.set()
    cap.release()
    display.destroy()
    print("\nPrograma terminado.")


if __name__ == "__main__":
    main()
