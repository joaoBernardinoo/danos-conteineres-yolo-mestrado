"""
Orquestrador portável e resumível dos experimentos de Mestrado (E0, E1, E2, E3, E4, E5).
Detecta automaticamente CUDA (incluindo GPUs de 4 GB VRAM como RTX 2050), Apple Silicon MPS ou CPU,
e ajusta batch size automaticamente (mantendo batch efetivo = 64 via nbs=64 na Ultralytics).

Uso:
    python rodar_experimentos.py e0          # extrai bruto/bbox_dmg_mc.zip -> dados/
    python rodar_experimentos.py e1          # YOLOv1 (congelado + layer4)
    python rodar_experimentos.py e2          # YOLOv12-N e YOLOv12-S
    python rodar_experimentos.py e3          # Ablações: 640px, binário, YOLO11-N
    python rodar_experimentos.py e4          # Data Augmentation: noaug, domaug, domaug+mixup
    python rodar_experimentos.py e5          # Otimizações: AdamW+cos, SGD+cos
    python rodar_experimentos.py all         # Roda tudo em sequência (pula o que já está pronto)
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

import torch
import e0_dados
import e1_yolov1
import e2_yolov12
from common import selecionar_dispositivo

DADOS = RAIZ / "dados"
BRUTO = RAIZ / "bruto"
SPLITS = RAIZ / "splits"
RUNS = RAIZ / "runs"
PESOS = RAIZ / "pesos"
PREVS = RAIZ / "previsoes"
REPO_V1 = RAIZ / "repos" / "yolo-v1"


def detectar_hardware() -> tuple[str, int, int, int]:
    """Devolve (device, batch_1024, batch_640, workers)."""
    dev = selecionar_dispositivo()
    if dev == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        nome = torch.cuda.get_device_name(0)
        print(f"[HW] CUDA detectado: {nome} ({vram_gb:.1f} GB VRAM)")
        if vram_gb <= 5.5:  # ex: RTX 2050 / RTX 3050 4GB
            return "cuda", 4, 8, 2
        if vram_gb <= 10.0:
            return "cuda", 8, 16, 2
        return "cuda", 16, 24, 2
    if dev == "mps":
        print("[HW] Apple Silicon MPS detectado")
        return "mps", 8, 16, 0
    print("[HW] CPU detectado")
    return "cpu", 4, 8, 0


def limpar_memoria():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def ja_pronto(nome: str) -> bool:
    return (PREVS / f"{nome}_val.json").exists() and (PREVS / f"{nome}_test.json").exists()


def preparar_dados():
    if (DADOS / "images").exists() and any((DADOS / "images").iterdir()):
        print("[ok] dados/images já extraído.")
        return
    print(">>> Extraindo bruto/bbox_dmg_mc.zip para dados/ ...")
    e0_dados.organizar(BRUTO, DADOS)


def rodar_e1(nome: str, dev: str, workers: int, descongelar: str = "nenhum", lr: float = 1e-4, epocas: int = 100):
    if ja_pronto(nome):
        print(f"[skip] {nome} já concluído.")
        return
    batch = 8 if (dev == "cuda" and torch.cuda.get_device_properties(0).total_memory < 5.5 * 1024**3) else 16
    print(f"\n{'='*70}\n>>> INICIANDO {nome} (device={dev}, batch={batch}, descongelar={descongelar}, lr={lr})\n{'='*70}", flush=True)
    t0 = time.time()
    best = e1_yolov1.treinar(
        REPO_V1, DADOS, SPLITS / "train.txt", SPLITS / "val.txt",
        RUNS / nome, epocas=epocas, batch=batch, lr=lr, paciencia=20,
        descongelar=descongelar, workers=workers, seed=42, device=dev,
    )
    for conj in ("val", "test"):
        e1_yolov1.prever(
            REPO_V1, DADOS, SPLITS / f"{conj}.txt", best,
            PREVS / f"{nome}_{conj}.json", device=dev, nome_modelo=nome,
        )
    print(f">>> {nome} concluído em {(time.time() - t0)/60:.1f} min.", flush=True)
    limpar_memoria()


def rodar_yolo(nome: str, dev: str, batch_1024: int, batch_640: int, workers: int, epochs: int = 80):
    if ja_pronto(nome):
        print(f"[skip] {nome} já concluído.")
        return
    cfg = e2_yolov12.config_experimento(nome)
    imgsz = cfg["imgsz"]
    batch = batch_640 if imgsz <= 640 else batch_1024
    # YOLOv12-S em 4GB VRAM precisa de batch=2 ou 4 em 1024px
    if dev == "cuda" and "yolov12s" in nome and imgsz >= 1024 and batch > 2 and torch.cuda.get_device_properties(0).total_memory < 5.5 * 1024**3:
        batch = 2
    print(f"\n{'='*70}\n>>> INICIANDO {nome} (device={dev}, imgsz={imgsz}, batch={batch}, epochs={epochs})\n{'='*70}", flush=True)
    t0 = time.time()
    best = e2_yolov12.treinar(
        nome, pasta_dados=DADOS, pasta_splits=SPLITS, pasta_runs=RUNS, pasta_pesos=PESOS,
        epochs=epochs, batch=batch, workers=workers, seed=42, device=dev, cache=False, patience=25,
    )
    for conj in ("val", "test"):
        e2_yolov12.prever(
            best, DADOS, SPLITS / f"{conj}.txt",
            PREVS / f"{nome}_{conj}.json",
            imgsz=imgsz, device=dev, nome_modelo=nome, lote=max(1, batch),
        )
    print(f">>> {nome} concluído em {(time.time() - t0)/60:.1f} min.", flush=True)
    limpar_memoria()


if __name__ == "__main__":
    alvo = sys.argv[1:] if len(sys.argv) > 1 else ["all"]
    preparar_dados()
    if alvo == ["e0"]:
        sys.exit(0)

    dev, b1024, b640, workers = detectar_hardware()
    if "all" in alvo or "e1" in alvo:
        rodar_e1("E1_yolov1", dev, workers, descongelar="nenhum", lr=1e-4, epocas=100)
        rodar_e1("E1b_yolov1_layer4", dev, workers, descongelar="layer4", lr=5e-5, epocas=100)
    if "all" in alvo or "e2" in alvo:
        rodar_yolo("E2_yolov12n", dev, b1024, b640, workers)
        rodar_yolo("E2_yolov12s", dev, b1024, b640, workers)
    if "all" in alvo or "e3" in alvo:
        rodar_yolo("E3.1_yolov12n_640", dev, b1024, b640, workers)
        rodar_yolo("E3.3_yolov12n_binario", dev, b1024, b640, workers)
        rodar_yolo("E3.4_yolo11n", dev, b1024, b640, workers)
    if "all" in alvo or "e4" in alvo:
        rodar_yolo("E4.0_yolov12n_noaug", dev, b1024, b640, workers)
        rodar_yolo("E4.1_yolov12n_domaug", dev, b1024, b640, workers)
        rodar_yolo("E4.2_yolov12n_domaug_mixup", dev, b1024, b640, workers)
    if "all" in alvo or "e5" in alvo:
        rodar_yolo("E5.1a_yolov12n_adamw_cos", dev, b1024, b640, workers)
        rodar_yolo("E5.1b_yolov12n_sgd_cos", dev, b1024, b640, workers)
    print("\n=== TODOS OS EXPERIMENTOS SOLICITADOS CONCLUÍDOS ===")
    print("Agora rode: python rodar_avaliacao_final.py")
