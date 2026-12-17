"""
E0 · Passo 4: análise exploratória (EDA).

Cada medida responde a uma pergunta que embasa decisões dos experimentos:
- Distribuição das classes           -> o quanto o dataset é desbalanceado (Hole é a classe rara?)
- Caixas por imagem                  -> o quanto os danos são agrupados
- Tamanho das caixas (% da imagem)   -> o quanto os danos são pequenos
- Objetos "pequenos" em 640 e 1024   -> quantos danos ficam abaixo de 32x32 px depois do
                                        redimensionamento (definição de objeto pequeno do COCO).
                                        Justifica a ablação de resolução (E3.1).
Gera figuras PNG e um eda_resumo.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, CLASSES_PT, ler_csv, ler_lista, ler_rotulos, salvar_csv

PEQUENO_COCO = 32 ** 2  # área em pixels abaixo da qual o COCO considera o objeto pequeno
MEDIO_COCO = 96 ** 2


def coletar_caixas(pasta_dados: Path, nomes: list[str], info: dict) -> np.ndarray:
    """Devolve (N, 7): classe, cx, cy, w, h, largura_img, altura_img."""
    linhas = []
    for nome in nomes:
        r = ler_rotulos(pasta_dados / "labels" / (Path(nome).stem + ".txt"))
        if len(r):
            W, H = int(info[nome]["largura"]), int(info[nome]["altura"])
            linhas.append(np.hstack([r, np.tile([W, H], (len(r), 1))]))
    return np.vstack(linhas) if linhas else np.zeros((0, 7))


def area_px_redimensionada(caixas: np.ndarray, imgsz: int) -> np.ndarray:
    """Área (px) de cada caixa depois de redimensionar a imagem para o lado maior = imgsz,
    como o YOLOv12 faz (letterbox)."""
    W, H = caixas[:, 5], caixas[:, 6]
    escala = imgsz / np.maximum(W, H)
    return (caixas[:, 3] * W * escala) * (caixas[:, 4] * H * escala)


def analisar(pasta_dados: str | Path, saida: str | Path | None = None,
             pasta_splits: str | Path | None = None) -> list[dict]:
    pasta_dados = Path(pasta_dados)
    saida = Path(saida) if saida else pasta_dados.parent / "eda"
    saida.mkdir(parents=True, exist_ok=True)
    inv = ler_csv(pasta_dados / "inventario.csv")
    info = {l["imagem"]: l for l in inv}

    # quais imagens analisar: todas (sem duplicatas) e, se houver split, cada conjunto
    grupos = {}
    if pasta_splits and Path(pasta_splits).exists():
        for nome in ("train", "val", "test"):
            grupos[nome] = ler_lista(Path(pasta_splits) / f"{nome}.txt")
        grupos = {"todas": sorted(set(sum(grupos.values(), [])))} | grupos
    else:
        grupos["todas"] = [l["imagem"] for l in inv]

    resumo = []
    for gnome, nomes in grupos.items():
        com_dano = [n for n in nomes if int(info[n]["n_caixas"]) > 0]
        cx = coletar_caixas(pasta_dados, com_dano, info)
        linha = {"conjunto": gnome, "imagens": len(nomes), "imagens_com_dano": len(com_dano),
                 "caixas": len(cx),
                 "caixas_por_imagem_media": round(len(cx) / max(len(com_dano), 1), 2),
                 "caixas_por_imagem_max": max((int(info[n]["n_caixas"]) for n in com_dano), default=0)}
        for k, c in enumerate(CLASSES):
            m = cx[:, 0] == k
            linha[f"caixas_{c}"] = int(m.sum())
            linha[f"%_{c}"] = round(100 * m.mean(), 1) if len(cx) else 0
            area_rel = cx[m, 3] * cx[m, 4] * 100
            linha[f"area_mediana_%img_{c}"] = round(float(np.median(area_rel)), 3) if m.any() else None
        for imgsz in (448, 640, 1024):
            a = area_px_redimensionada(cx, imgsz) if len(cx) else np.zeros(0)
            linha[f"%_pequenos_em_{imgsz}px"] = round(100 * (a < PEQUENO_COCO).mean(), 1) if len(a) else 0
            for k, c in enumerate(CLASSES):
                m = cx[:, 0] == k
                linha[f"%_pequenos_{c}_em_{imgsz}px"] = round(100 * (a[m] < PEQUENO_COCO).mean(), 1) if m.any() else None
        resumo.append(linha)
        if gnome == "todas":
            _figuras(cx, com_dano, info, saida)

    salvar_csv(resumo, saida / "eda_resumo.csv")
    t = resumo[0]
    print(f"{t['imagens_com_dano']} imagens com dano, {t['caixas']} caixas, "
          f"{t['caixas_por_imagem_media']} caixas por imagem em média (máx. {t['caixas_por_imagem_max']}).")
    print("Classes: " + ", ".join(f"{c} {t[f'caixas_{c}']} ({t[f'%_{c}']}%)" for c in CLASSES))
    print(f"Objetos pequenos (<32x32 px, critério COCO): {t['%_pequenos_em_640px']}% em 640 px "
          f"vs {t['%_pequenos_em_1024px']}% em 1024 px")
    print(f"Figuras e tabela em {saida}")
    return resumo


def _figuras(cx: np.ndarray, com_dano: list[str], info: dict, saida: Path) -> None:
    cores = ["#4C72B0", "#C44E52", "#DD8452"]
    rotulos = [f"{c}\n({CLASSES_PT[c]})" for c in CLASSES]

    # 1) distribuição das classes
    fig, ax = plt.subplots(figsize=(5, 3.5))
    cont = [int((cx[:, 0] == k).sum()) for k in range(len(CLASSES))]
    barras = ax.bar(rotulos, cont, color=cores)
    ax.bar_label(barras, labels=[f"{n}\n({100*n/max(sum(cont),1):.0f}%)" for n in cont], padding=2)
    ax.set_ylabel("nº de caixas")
    ax.set_title("Distribuição das classes")
    ax.set_ylim(0, max(cont + [1]) * 1.25)
    fig.tight_layout(); fig.savefig(saida / "eda_classes.png", dpi=150); plt.close(fig)

    # 2) caixas por imagem
    fig, ax = plt.subplots(figsize=(5, 3.5))
    n_por_img = [int(info[n]["n_caixas"]) for n in com_dano]
    ax.hist(n_por_img, bins=range(1, max(n_por_img + [2]) + 2), color="#4C72B0", edgecolor="white")
    ax.axvline(np.mean(n_por_img), color="k", ls="--", label=f"média = {np.mean(n_por_img):.1f}")
    ax.set_xlabel("caixas por imagem"); ax.set_ylabel("nº de imagens")
    ax.set_title("Danos por imagem"); ax.legend()
    fig.tight_layout(); fig.savefig(saida / "eda_caixas_por_imagem.png", dpi=150); plt.close(fig)

    # 3) tamanho relativo das caixas por classe (escala log)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.logspace(-3, 2, 40)
    for k, c in enumerate(CLASSES):
        a = cx[cx[:, 0] == k, 3] * cx[cx[:, 0] == k, 4] * 100
        if len(a):
            ax.hist(a, bins=bins, alpha=0.55, label=c, color=cores[k])
    ax.set_xscale("log"); ax.set_xlabel("área da caixa (% da imagem, escala log)")
    ax.set_ylabel("nº de caixas"); ax.set_title("Tamanho dos danos"); ax.legend()
    fig.tight_layout(); fig.savefig(saida / "eda_tamanho_caixas.png", dpi=150); plt.close(fig)

    # 4) % de objetos pequenos (COCO) em 448 vs 640 vs 1024 por classe
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(CLASSES)); larg = 0.25
    cores_res = ["#D4DFEE", "#8CAAD4", "#2B5C8F"]
    for j, imgsz in enumerate((448, 640, 1024)):
        a = area_px_redimensionada(cx, imgsz)
        vals = [100 * (a[cx[:, 0] == k] < PEQUENO_COCO).mean() if (cx[:, 0] == k).any() else 0
                for k in range(len(CLASSES))]
        b = ax.bar(x + (j - 1) * larg, vals, larg, label=f"{imgsz} px", color=cores_res[j])
        ax.bar_label(b, fmt="%.0f%%", padding=2, fontsize=8)
    ax.set_xticks(x, rotulos); ax.set_ylabel("% de caixas < 32×32 px")
    ax.set_title("Danos 'pequenos' (critério COCO) por resolução de entrada")
    ax.legend(); ax.set_ylim(0, 115)
    fig.tight_layout(); fig.savefig(saida / "eda_pequenos_640_vs_1024.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--saida", default=None)
    a = ap.parse_args()
    analisar(a.dados, a.saida, a.splits)
