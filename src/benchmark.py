"""
Eficiência: latência, FPS, parâmetros e FLOPs, medidos do MESMO jeito para todos os modelos.

Como medimos (e por quê):
- Mesma GPU (a T4 do Colab), uma imagem por vez (batch 1), em float32.
- Só a rede (forward), sem pré-processamento (ler/redimensionar a imagem) e sem pós-processamento
  (NMS). Assim comparamos as arquiteturas, e não o código em volta delas.
- 20 passadas de aquecimento (a GPU demora a "acordar") e média de 200 passadas, com
  torch.cuda.synchronize() para medir o tempo real da GPU.
- FPS = 1000 / latência (ms).
- FLOPs contados pelo próprio PyTorch (torch.utils.flop_counter), que inclui convoluções, camadas
  lineares e a atenção. FLOPs dependem da resolução: sempre informe a resolução junto.
Os YOLOs da Ultralytics são medidos com fuse() (convolução + BatchNorm juntas), que é como eles
rodam na inferência. Observação: os números oficiais do YOLOv12 (ex.: 1,6 ms) usam TensorRT;
aqui é PyTorch puro, então os valores absolutos serão maiores, mas a comparação é justa.
"""
from __future__ import annotations

import copy
import platform
import subprocess
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from common import selecionar_dispositivo, sincronizar_dispositivo


def _nome_dispositivo(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            return f"{chip} (MPS)"
        except Exception:
            return "Apple Silicon (MPS)"
    return platform.processor() or "CPU"


def contar_parametros(modelo: torch.nn.Module) -> float:
    return sum(p.numel() for p in modelo.parameters()) / 1e6


@torch.no_grad()
def contar_gflops(modelo: torch.nn.Module, tamanho: int, device="cpu") -> float:
    m = copy.deepcopy(modelo).to(device).eval().float()
    x = torch.zeros(1, 3, tamanho, tamanho, device=device)
    contador = FlopCounterMode(display=False)
    with contador:
        m(x)
    return contador.get_total_flops() / 1e9


@torch.no_grad()
def medir_latencia(modelo: torch.nn.Module, tamanho: int, device=None, n_aquecer=20, n_medir=200) -> dict:
    device = torch.device(selecionar_dispositivo(device))
    m = modelo.to(device).eval().float()
    x = torch.rand(1, 3, tamanho, tamanho, device=device)
    for _ in range(n_aquecer):
        m(x)
    sincronizar_dispositivo(device)
    tempos = []
    for _ in range(n_medir):
        sincronizar_dispositivo(device)
        t0 = time.perf_counter()
        m(x)
        sincronizar_dispositivo(device)
        tempos.append((time.perf_counter() - t0) * 1000)
    t = torch.tensor(tempos)
    return {
        "latencia_ms": round(float(t.mean()), 2),
        "desvio_ms": round(float(t.std()), 2),
        "latencia_p50_ms": round(float(t.median()), 2),
        "latencia_p95_ms": round(float(torch.quantile(t, 0.95)), 2),
        "FPS": round(1000 / float(t.mean()), 1),
        "dispositivo": _nome_dispositivo(device),
    }


def modelo_yolov1(pasta_repo, pesos):
    from e1_yolov1 import TAM, carregar_modelo
    modelo, _ = carregar_modelo(pasta_repo, pesos, device="cpu")
    return modelo, TAM


def modelo_ultralytics(pesos, tamanho):
    from ultralytics import YOLO
    m = YOLO(str(pesos)).model
    m = m.fuse() if hasattr(m, "fuse") else m
    return m.eval(), tamanho


def avaliar_eficiencia(nome, modelo, tamanho, device=None, n_medir=200, caminho_pesos=None) -> dict:
    linha = {"experimento": nome, "entrada_px": tamanho,
             "parametros_M": round(contar_parametros(modelo), 2),
             "GFLOPs": round(contar_gflops(modelo, tamanho), 1)}
    if caminho_pesos and Path(caminho_pesos).exists():
        linha["peso_MB"] = round(Path(caminho_pesos).stat().st_size / (1024 * 1024), 1)
    linha.update(medir_latencia(modelo, tamanho, device, n_medir=n_medir))
    print(f"{nome}: {linha['parametros_M']} M parâmetros | {linha['GFLOPs']} GFLOPs @ {tamanho}px | "
          f"{linha['latencia_ms']} ± {linha['desvio_ms']} ms (p50={linha['latencia_p50_ms']}, p95={linha['latencia_p95_ms']}) | "
          f"{linha['FPS']} FPS ({linha['dispositivo']})")
    return linha
