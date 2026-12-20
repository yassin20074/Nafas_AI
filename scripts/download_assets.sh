#!/bin/bash
set -e
wget -q -O face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
echo "✅ MediaPipe face_landmarker.task downloaded successfully."
