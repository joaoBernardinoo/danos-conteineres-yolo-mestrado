#!/usr/bin/env bash
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# PyTorch 2.5.1 (CUDA 12.1 no Linux; evita quebra weights_only do PyTorch 2.6 na Ultralytics 8.3.63)
if command -v nvidia-smi >/dev/null 2>&1; then
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
else
  pip install torch==2.5.1 torchvision==0.20.1
fi
pip install -r requirements.txt
mkdir -p repos
[ -d repos/yolo-v1 ] || git clone --depth 1 https://github.com/tanjeffreyz/yolo-v1.git repos/yolo-v1
[ -d repos/yolov12 ] || git clone --depth 1 https://github.com/sunsmarterjie/yolov12.git repos/yolov12
pip install --no-deps -e repos/yolov12
python rodar_experimentos.py e0
echo "Setup concluído! Rode: source .venv/bin/activate && python rodar_experimentos.py all"
