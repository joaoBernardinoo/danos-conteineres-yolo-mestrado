# Setup para Windows com GPU NVIDIA (ex.: RTX 2050 4GB VRAM)
$ErrorActionPreference = "Stop"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path repos | Out-Null
if (!(Test-Path repos\yolo-v1)) { git clone --depth 1 https://github.com/tanjeffreyz/yolo-v1.git repos\yolo-v1 }
if (!(Test-Path repos\yolov12)) { git clone --depth 1 https://github.com/sunsmarterjie/yolov12.git repos\yolov12 }
pip install --no-deps -e repos\yolov12
python rodar_experimentos.py e0
Write-Host "Setup concluido! Rode: python rodar_experimentos.py all"
