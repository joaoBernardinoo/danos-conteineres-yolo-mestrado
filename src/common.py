"""
Funções e constantes usadas por todas as etapas do projeto.

Formato dos rótulos (padrão YOLO): um arquivo .txt por imagem, uma linha por caixa:
    classe x_centro y_centro largura altura
com as quatro coordenadas normalizadas entre 0 e 1 (relativas à largura/altura da imagem).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

# IDs das classes, conforme a página do dataset no Hugging Face (Guztavu/container-damage)
CLASSES = ["Dent", "Hole", "Rust"]
CLASSES_PT = {"Dent": "amassado", "Hole": "furo", "Rust": "ferrugem"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Prefixos usados ao organizar o dataset numa pasta única
PREFIXO_DANO = "dmg_"
PREFIXO_SEM_DANO = "nodmg_"


# ----------------------------------------------------------------------------
# Rótulos
# ----------------------------------------------------------------------------
def ler_rotulos(caminho_txt: str | Path) -> np.ndarray:
    """Lê um .txt no formato YOLO e devolve um array (N, 5): classe, cx, cy, w, h.

    - Arquivo ausente ou vazio  -> array vazio (imagem sem dano / fundo).
    - Linhas com polígono (classe x1 y1 x2 y2 ...), que alguns exports do Roboflow
      usam, são convertidas para a caixa que envolve o polígono.
    """
    caminho_txt = Path(caminho_txt)
    if not caminho_txt.exists():
        return np.zeros((0, 5), dtype=np.float32)
    linhas = []
    for linha in caminho_txt.read_text().strip().splitlines():
        partes = linha.split()
        if len(partes) < 5:
            continue
        cls = int(float(partes[0]))
        valores = [float(v) for v in partes[1:]]
        if len(valores) == 4:
            cx, cy, w, h = valores
        else:  # polígono -> caixa envolvente
            xs, ys = valores[0::2], valores[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        cx = float(np.clip(cx, 0.0, 1.0))
        cy = float(np.clip(cy, 0.0, 1.0))
        w = float(np.clip(w, 0.0, 1.0))
        h = float(np.clip(h, 0.0, 1.0))
        if w <= 1e-6 or h <= 1e-6:
            continue
        linhas.append([cls, cx, cy, w, h])
    if not linhas:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(linhas, dtype=np.float32)


def caminho_rotulo(caminho_img: str | Path) -> Path:
    """Caminho do rótulo de uma imagem na estrutura padrão dados/images -> dados/labels."""
    p = Path(caminho_img)
    return p.parent.parent / "labels" / (p.stem + ".txt")


def tamanho_imagem(caminho_img: str | Path) -> tuple[int, int]:
    """(largura, altura) lendo só o cabeçalho do arquivo (rápido)."""
    with Image.open(caminho_img) as im:
        return im.size


def yolo_para_xyxy_px(rotulos: np.ndarray, largura: int, altura: int) -> np.ndarray:
    """Converte (cx, cy, w, h) normalizados para (x1, y1, x2, y2) em pixels."""
    if len(rotulos) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    cx, cy, w, h = rotulos[:, 1], rotulos[:, 2], rotulos[:, 3], rotulos[:, 4]
    x1 = (cx - w / 2) * largura
    y1 = (cy - h / 2) * altura
    x2 = (cx + w / 2) * largura
    y2 = (cy + h / 2) * altura
    return np.stack([x1, y1, x2, y2], axis=1)


# ----------------------------------------------------------------------------
# Listas de arquivos e tabelas
# ----------------------------------------------------------------------------
def listar_imagens(pasta: str | Path) -> list[Path]:
    pasta = Path(pasta)
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in IMG_EXTS)


def ler_lista(caminho: str | Path) -> list[str]:
    """Lê um arquivo com um nome (ou caminho) por linha, ignorando linhas vazias."""
    return [l.strip() for l in Path(caminho).read_text().splitlines() if l.strip()]


def salvar_lista(itens, caminho: str | Path) -> None:
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    Path(caminho).write_text("\n".join(str(i) for i in itens) + "\n")


def ler_csv(caminho: str | Path) -> list[dict]:
    with open(caminho, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def salvar_csv(linhas: list[dict], caminho: str | Path) -> None:
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    if not linhas:
        Path(caminho).write_text("")
        return
    campos = list(linhas[0].keys())
    for l in linhas[1:]:
        for k in l.keys():
            if k not in campos:
                campos.append(k)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def salvar_json(obj, caminho: str | Path) -> None:
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ler_json(caminho: str | Path):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def eh_sem_dano(nome_imagem: str) -> bool:
    return Path(nome_imagem).name.startswith(PREFIXO_SEM_DANO)


def garantir_pasta(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ambiente_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def selecionar_dispositivo(device: str | None = None) -> str:
    """Seleciona automaticamente 'cuda', 'mps' (Apple Silicon) ou 'cpu'."""
    if device:
        return str(device)
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sincronizar_dispositivo(device) -> None:
    import torch
    tipo = device.type if hasattr(device, "type") else str(device).split(":")[0]
    if tipo == "cuda":
        torch.cuda.synchronize()
    elif tipo == "mps":
        torch.mps.synchronize()
