# CUIA — Módulos unificados (src/)

Arquitectura del sistema de visión artificial y realidad aumentada con control por voz y gestos.

## Estructura

```
src/
├── config.py                    # Configuración centralizada
├── modules/
│   ├── video.py                 # Captura de cámara
│   ├── chroma.py                # Chroma key (verde)
│   ├── tracking.py              # Tracking ArUco + CharUco
│   ├── renderer_3d.py           # Render 3D con pygfx
│   ├── face_recognition.py      # Reconocimiento facial (YuNet + SFace)
│   ├── hands.py                 # Tracking de manos (MediaPipe)
│   ├── speech.py                # Reconocimiento de voz (Google + Whisper)
│   └── commands.py              # Intérprete de comandos (voz/gestos)
└── utils/
    ├── transform.py             # Transformaciones OpenCV <-> pygfx
    └── blending.py              # Alpha blending (compositing)
```

## Dependencias

- `opencv-python` — Cámara, procesado de imagen, ArUco, DNN (YuNet, SFace)
- `numpy` — Operaciones matriciales
- `mediapipe` — Tracking de manos
- `speechrecognition` — Captura de audio y STT con Google API
- `openai-whisper` — STT offline local (fallback)
- `pygfx` + `pylinalg` + `rendercanvas` — Render 3D off-screen
- `pyaudio` — Microfono (speech_recognition)

## Módulos

### `video.py` — VideoCapture
Captura de cámara con resolución 640x480.
- Lanza excepción si la cámara no se abre.

### `chroma.py` — ChromaKey
Sustitución de fondo verde por una imagen.
- Usa HSV con `CHROMA_LOWER` y `CHROMA_UPPER` de `config.py`.
- Incluye `GaussianBlur` para suavizar la máscara.

### `tracking.py` — CharucoTracker / ArucoTracker
- `CharucoTracker`: Detecta tablero CharUco y estima pose (configurable desde `config.py`).
- `ArucoTracker`: Detecta un marcador ArUco por ID y estima pose con `solvePnP`.

### `renderer_3d.py` — ModeloGLTF / EscenaPYGFX
- `ModeloGLTF`: Carga modelos GLTF/GLB, escala, rota, traslada, anima.
- `EscenaPYGFX`: Escena 3D con cámara, luces, render off-screen a numpy array.
- La imagen resultante se superpone al frame de la cámara para AR.

### `face_recognition.py` — FaceRecognizer
Detección y reconocimiento facial con OpenCV DNN:
- **Detección**: YuNet (`face_detection_yunet_2023mar.onnx`)
- **Reconocimiento**: SFace (`face_recognition_sface_2021dec.onnx`)
- Almacena embeddings en `src/known_faces/database.json` (formato JSON).
- Permite registrar nuevas caras y reconocer contra la base de datos.

### `hands.py` — HandTracker
Detección de manos con MediaPipe.
- Clasifica gestos: `puño`, `abierta`, `señalando`, `pinza`.
- Usa distancias entre landmarks de los dedos.

### `speech.py` — SpeechRecognizer
Reconocimiento de voz con dos motores:
1. **Google Speech Recognition** (online, rápido).
2. **Whisper** (offline, fallback si Google falla).
- `escuchar()`: captura audio del micrófono, intenta Google, si falla usa Whisper.
- `escuchar_simple()`: solo Google.

### `commands.py` — CommandInterpreter
Interpreta texto de voz o gestos en comandos:
- **Voz** (`interpretar_voz`): analiza con regex para detectar:
  - `salir` — salir del programa
  - `croma_on` / `croma_off` — activar/desactivar chroma
  - `cargar_modelo <nombre>` — cargar modelo 3D (escanea `media/` en busca de `.glb`/`.gltf`)
  - `escalar <n>`, `escala mitad/doble/triple`
  - `rotar <grados>`
  - `registrar rostro` — guardar cara actual
  - `face_on` / `face_off` — activar/desactivar reconocimiento facial
  - `seguir cara` — tracking facial
- **Gestos** (`interpretar_gesto`):
  - `abierta` → escalar 1.5
  - `puño` → escalar 0.5
  - `pinza` → arrastrar
  - `señalando` → rotación continua

### `utils/transform.py`
- `fromOpencvToPygfx(rvec, tvec)` — Convierte pose de OpenCV a matriz 4x4 de pygfx.
- `fov(cameraMatrix, ancho, alto)` — Calcula FOV desde la matriz de cámara.
- `rvec_tvec_to_matrix(rvec, tvec)` — rvec/tvec a matriz 4x4.

### `utils/blending.py`
- `alphaBlending(fg, bg, x, y)` — Mezcla dos imágenes con transparencia (soporta BGRA, BGR, escala de grises).

## Configuración (`config.py`)

| Variable | Valor por defecto | Descripción |
|---|---|---|
| `CAM_ID` | 0 | ID de la cámara |
| `CAM_BACKEND` | 0 | Backend OpenCV |
| `CHARUCO_DICT` | `DICT_5X5_50` | Diccionario ArUco |
| `CHARUCO_FILAS / COLUMNAS` | 7 / 11 | Dimensiones tablero CharUco |
| `CHARUCO_TAMCASILLA` | 0.025 | Tamaño casilla (m) |
| `CHARUCO_TAMMARCADOR` | 0.018 | Tamaño marcador (m) |
| `AR_MARKER_ID` | 0 | ID del marcador ArUco |
| `AR_MARKER_SIZE` | 0.17 | Tamaño del marcador (m) |
| `CHROMA_LOWER / UPPER` | `[55,50,50]` / `[85,255,255]` | Rango HSV del verde |
| `SPEECH_TIMEOUT` | 1 | Timeout escucha (s) |
| `SPEECH_PHRASE_LIMIT` | 3 | Límite por frase (s) |
| `SPEECH_LANG` | "es-ES" | Idioma reconocimiento |
| `SPEECH_WHISPER_MODEL` | "base" | Tamaño modelo Whisper |
| `HANDS_MAX_NUM` | 1 | Máximo de manos |
| `HANDS_CONFIDENCE` | 0.7 | Confianza detección manos |
| `FACE_CONFIDENCE` | 0.8 | Confianza detección facial |
| `FACE_SCORE_THRESHOLD` | 0.9 | Umbral score YuNet |
| `FACE_NMS_THRESHOLD` | 0.3 | NMS threshold |
| `KNOWN_FACES_DIR` | "src/known_faces" | Directorio BD facial |
| `KNOWN_FACES_DB` | "src/known_faces/database.json" | Fichero BD facial |
| `RENDER_WIDTH / HEIGHT` | 640 / 480 | Resolución render |
| `RENDER_FOV` | 60 | FOV cámara 3D |
| `MEDIA_DIR` | "media" | Directorio modelos 3D |
| `WINDOW_TITLE` | "CUIA AR" | Título ventana |

## Flujo típico (a implementar en main)

1. `VideoCapture` inicia la cámara.
2. Por cada frame:
   - `ChromaKey.aplicar()` si está activo.
   - `HandTracker.procesar()` si está activo.
   - `FaceRecognizer.detectar() + reconocer()` si está activo.
   - `ArucoTracker` o `CharucoTracker.detectar_pose()` para tracking AR.
   - `EscenaPYGFX.render()` con la pose obtenida para superposición 3D.
   - `SpeechRecognizer.escuchar()` en otro hilo; el texto pasa a `CommandInterpreter.interpretar_voz()`.
3. Los comandos recibidos modifican el estado del programa en tiempo real.
