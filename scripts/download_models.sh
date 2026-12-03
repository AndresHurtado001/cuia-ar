#!/usr/bin/env bash
# Descarga los modelos de OpenCV Zoo / MediaPipe que no se versionan en el repo.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p dnn src/known_faces

download() {
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    echo "[OK] $dest ya existe"
    return
  fi
  echo "[..] Descargando $dest"
  curl -L --fail --retry 3 -C - -o "$dest" "$url"
}

download \
  "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
  "dnn/face_detection_yunet_2023mar.onnx"

download \
  "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
  "dnn/face_recognition_sface_2021dec.onnx"

download \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
  "dnn/hand_landmarker.task"

echo "Modelos listos en dnn/"
