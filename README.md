# Detecção de Danos em Contêineres: do YOLOv1 ao YOLOv12 (Mestrado — DCC/IC/UFBA)

Checkpoint completo do projeto do **Grupo 1 (QA2)** — disciplina *Reconhecimento, Classificação e Reconstrução 3D no contexto de Smart Ports* (Prof. Antonio L. Apolinário Júnior, DCC/IC/UFBA).

---

## Status do Checkpoint (o que já está pronto)

### E0 — Preparação, Deduplicação, Split, EDA e Teste do Grid 7×7 (CONCLUÍDO)
- **Dataset:** `Container Damage - Multiclass Detection` (v1i Roboflow Universe, CC BY 4.0 — incluído em `bruto/bbox_dmg_mc.zip`, 25 MB).
- **Deduplicação (pHash 64-bit + espelho + EXIF transpose):** **89 duplicatas removidas** (`531 → 442` imagens únicas, `2.643` caixas).
- **Split estratificado iterativo 70/15/15 (`seed=42`, em `splits/`):**
  - `train.txt`: 310 imagens (`1.747` caixas — Dent 703, Hole 312, Rust 732)
  - `val.txt`: 64 imagens (`402` caixas — Dent 173, Hole 91, Rust 138)
  - `test.txt`: 68 imagens (`494` caixas — Dent 156, Hole 115, Rust 223)
- **EDA (`eda/`):** `5,98` danos/imagem (máx. 72); objetos pequenos (`<32×32 px`, critério COCO): **38,6% em 640 px** vs **14,7% em 1024 px**.
- **Teste do Grid 7×7 do YOLOv1 (`eda/teste_grid_completo.csv`):**
  - Regra canônica (`B=1`, Redmon et al., 2016): **29,8%** dos danos perdidos (teto de recall = **70,2%**).
  - Implementação (`B=2`, `tanjeffreyz/yolo-v1`): **17,0%** dos danos perdidos (teto de recall = **83,0%**).

### Código atualizado para entrega nível Mestrado (`src/`)
- `e1_yolov1.py`: suporte a CUDA/MPS/CPU, `config.DEVICE`, gradient clipping ao descongelar `layer4` (E1b).
- `e2_yolov12.py`: todos os experimentos **E2, E3 (ablações), E4 (Data Augmentation: `noaug` vs padrão vs `domaug` vs `domaug+mixup`) e E5 (otimizadores `AdamW+cos_lr`, `SGD+cos_lr`)**.
- `avaliacao.py`: `mAP@50`, `mAP@50:95`, `AP50` por tamanho (COCO + tercis do dataset), `F1_macro`, **limiar de confiança ótimo por classe (E5.4)**, **decomposição de erros TIDE**, **Bootstrap 95% CI (1.000×)** e **teste pareado**.
- `benchmark.py`: parâmetros, GFLOPs, tamanho em MB, latência média/p50/p95 e FPS (CUDA + MPS).
- `graficos.py`: gera automaticamente todos os gráficos científicos em **300 dpi (PNG + PDF)**.

---

## Como continuar na máquina com RTX 2050 (ou qualquer GPU CUDA)

O `rodar_experimentos.py` **detecta automaticamente GPUs de 4 GB VRAM (como a RTX 2050)** e ajusta o `batch` (`4` em 1024 px, `8` em 640 px, `2` no YOLOv12-S) mantendo o batch efetivo em 64 via acumulação de gradientes (`nbs=64`) e usando FP16 (`amp=True`). Além disso, é **resumível**: se interromper, basta rodar de novo que ele pula os experimentos já concluídos.

### Linux / WSL2
```bash
git clone https://github.com/joaoBernardinoo/danos-conteineres-yolo-mestrado.git
cd danos-conteineres-yolo-mestrado
bash setup_linux_mac.sh
source .venv/bin/activate
python rodar_experimentos.py all
python rodar_avaliacao_final.py
```

### Windows (PowerShell)
```powershell
git clone https://github.com/joaoBernardinoo/danos-conteineres-yolo-mestrado.git
cd danos-conteineres-yolo-mestrado
.\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
python rodar_experimentos.py all
python rodar_avaliacao_final.py
```

### Rodando em blocos separados (opcional)
```bash
python rodar_experimentos.py e1   # YOLOv1 (congelado + layer4)
python rodar_experimentos.py e2   # YOLOv12-N e YOLOv12-S
python rodar_experimentos.py e3   # 640px, binário, YOLO11-N
python rodar_experimentos.py e4   # Data Augmentation: noaug, domaug, domaug+mixup
python rodar_experimentos.py e5   # Otimizações: AdamW+cos_lr, SGD+cos_lr
python rodar_avaliacao_final.py   # Métricas, Bootstrap CI, TIDE, Benchmark e Gráficos 300 dpi
```
