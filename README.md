# CUIA-AR — Realidad aumentada con visión artificial

Aplicación de escritorio que combina **realidad aumentada**, **renderizado 3D**,
**reconocimiento facial**, **seguimiento de manos** y **control por voz** en tiempo
real usando una webcam.

Proyecto desarrollado para la asignatura *Computación Ubicua e Inteligencia
Ambiental* (CUIA) de la Universidad de Granada, ampliado como pieza de portfolio.

## Características

- **AR con marcadores CharUco y ArUco**: estimación de pose de la cámara y
  superposición de modelos 3D sobre el marcador.
- **Render 3D con [pygfx](https://pygfx.readthedocs.io/)**: carga de modelos
  `.glb`/`.gltf`, escalado, rotación suave y animaciones.
- **Reconocimiento facial**: detección con **YuNet** y reconocimiento con
  **SFace** (OpenCV DNN). Permite registrar caras nuevas por voz.
- **Seguimiento de manos con MediaPipe**: detección de gestos (`abierta`,
  `puño`) para escalar modelos y guante AR.
- **Control por voz**: Google Speech Recognition (online) y Whisper (offline
  como fallback).
- **Chroma key**: sustitución de fondo verde.
- **HUD** con FPS, estado de cada módulo y ayuda integrada.

## Arquitectura

```
main.py                      # Bucle principal y estado de la aplicación
src/
├── config.py                # Parámetros centralizados
├── modules/
│   ├── video.py             # Captura de cámara
│   ├── chroma.py            # Chroma key HSV
│   ├── tracking.py          # CharucoTracker + ArucoTracker
│   ├── renderer_3d.py       # ModeloGLTF + EscenaPYGFX
│   ├── face_recognition.py  # YuNet + SFace
│   ├── hands.py             # MediaPipe Hand Landmarker
│   ├── speech.py            # Google STT + Whisper
│   └── commands.py          # Intérprete de voz y gestos
└── utils/
    ├── transform.py         # OpenCV <-> pygfx
    ├── blending.py          # Alpha compositing
    ├── display.py           # Ventana y teclado
    └── text_utils.py        # Texto en frames
```

## Requisitos

- Python 3.10–3.12 (recomendado; MediaPipe puede no tener wheels para 3.13/3.14)
- Webcam
- Micrófono (solo para control por voz)
- Linux/macOS/Windows con OpenCV con soporte de cámara

Dependencias del sistema para audio (Debian/Ubuntu):

```bash
sudo apt install portaudio19-dev python3-dev
```

> El módulo de voz usa la API online de Google. Whisper es opcional y requiere
> instalar `openai-whisper` (arrastra PyTorch).

## Instalación

```bash
git clone <URL-del-repo> cuia-ar
cd cuia-ar

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Descarga YuNet, SFace y el modelo de manos (~46 MB)
chmod +x scripts/download_models.sh
./scripts/download_models.sh
```

Si quieres el reconocimiento de voz offline:

```bash
pip install openai-whisper
```

## Uso

```bash
python main.py
```

La aplicación debe ejecutarse desde la raíz del repositorio (`media/` y `dnn/`
se resuelven con rutas relativas).

### Teclas

| Tecla | Acción |
|---|---|
| `1`–`9` | Cargar modelo 3D de `media/` |
| `+` / `-` | Escalar modelo |
| `R` | Rotar 45° |
| `C` | Activar/desactivar chroma |
| `F` | Activar/desactivar reconocimiento facial |
| `M` | Mostrar landmarks de la mano |
| `G` | Activar/desactivar guante AR |
| `[` / `]` | Zoom de la ventana |
| `H` | Mostrar/ocultar ayuda |
| `ESC` | Salir |

### Voz

| Comando | Efecto |
|---|---|
| «salir», «cerrar», «terminar» | Cierra la aplicación |
| «activar croma» / «desactivar croma» | Chroma on/off |
| «mostrar cubo», «cargar toro» | Carga un modelo de `media/` |
| «escalar 3», «escala doble» | Cambia la escala |
| «rotar 90» | Rota el modelo |
| «face on» / «face off» | Reconocimiento facial |
| «registrar rostro» | Guarda la cara detectada en la BD |
| «seguir cara» | Activa el seguimiento facial |

### Gestos

| Gesto | Efecto |
|---|---|
| Mano abierta (5 dedos) | Aumentar escala |
| Puño (0 dedos) | Reducir escala |

## Calibración de cámara

El proyecto incluye un script para generar el tablero CharUco y calibrar la
cámara. Genera un `camara.py` que `main.py` carga automáticamente:

```bash
python tools/calibrate_camera.py --camera 0
```

1. Imprime `charuco_board.png` respetando el tamaño indicado.
2. Muestra el tablero a la cámara desde distintos ángulos.
3. Pulsa `ESC` cuando tengas suficientes capturas (mínimo ~10).
4. El script escribe `camara.py` con `cameraMatrix` y `distCoeffs`.

## Estructura de datos

- `src/known_faces/database.json` guarda los embeddings faciales. Está ignorado
  por Git para no publicar datos biométricos.
- Los modelos 3D grandes (`cosa.glb`, `robos.glb`) no se versionan.
- Los modelos DNN se descargan con `scripts/download_models.sh`.

## Créditos

- Prácticas y material docente de **CUIA**, Universidad de Granada.
- Código de la aplicación, arquitectura y ampliaciones: **Andrés Hurtado Morón**.
- Modelos: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) y
  [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide).

## Licencia

MIT. Consulta [LICENSE](LICENSE).
