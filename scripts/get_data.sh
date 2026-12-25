#!/bin/bash
# Downloads the VisDrone validation photos (78 MB) and two YOLOX models into data/ and models/.
set -e
cd "$(dirname "$0")/.."
mkdir -p data models
curl -L -o data/val.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
unzip -q -o data/val.zip -d data
for model in nano s; do
  curl -L -o "models/yolox_$model.onnx" "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_$model.onnx"
done
echo "Ready: $(ls data/VisDrone2019-DET-val/images | wc -l) photos"
