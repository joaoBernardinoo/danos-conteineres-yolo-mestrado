"""
Gráficos científicos (300 dpi, PNG + PDF) para a entrega final de Mestrado.
Paleta colorblind-safe (Okabe-Ito), estilo limpo pronto para relatório/artigo LaTeX e slides.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from avaliacao import carregar_gt, carregar_previsoes
from common import CLASSES, ler_json, ler_lista

# Paleta Okabe-Ito (colorblind-safe)
CORES_MODELOS = [
    "#E69F00",  # laranja
    "#56B4E9",  # azul claro
    "#009E73",  # verde
    "#0072B2",  # azul escuro
    "#D55E00",  # vermelho-laranja
    "#CC79A7",  # magenta
    "#332288",  # índigo
]
CORES_CLASSE = {"Dent": (0, 114, 178), "Hole": (213, 94, 0), "Rust": (0, 158, 115)}
CORES_CLASSE_HEX = {"Dent": "#0072B2", "Hole": "#D55E00", "Rust": "#009E73"}


def _configurar_estilo():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
    })


def _salvar(fig, destino_sem_ext: Path):
    destino_sem_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino_sem_ext.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(destino_sem_ext.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_comparativo_principal(metricas: list[dict], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 2: Barras agrupadas com IC 95% (bootstrap) para mAP50, mAP50-95 e AP50 por classe."""
    _configurar_estilo()
    chaves = ["mAP50", "mAP50-95", "AP50_Dent", "AP50_Hole", "AP50_Rust"]
    rotulos_m = ["mAP@50", "mAP@50:95", "AP@50 Dent", "AP@50 Hole", "AP@50 Rust"]
    n_mod = len(metricas)
    x = np.arange(len(chaves))
    larg = 0.8 / max(n_mod, 1)

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, m in enumerate(metricas):
        nome = nomes_curtos.get(m["experimento"], m["experimento"])
        vals = [float(m.get(k, 0) or 0) * 100 for k in chaves]
        yerr_lo, yerr_hi = [], []
        for k, v in zip(chaves, vals):
            lo = m.get(f"{k}_ic95_inf")
            hi = m.get(f"{k}_ic95_sup")
            if lo is not None and hi is not None and not np.isnan(lo):
                yerr_lo.append(max(0.0, v - lo * 100))
                yerr_hi.append(max(0.0, hi * 100 - v))
            else:
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
        offset = (i - (n_mod - 1) / 2) * larg
        barras = ax.bar(x + offset, vals, larg * 0.92, label=nome,
                        color=CORES_MODELOS[i % len(CORES_MODELOS)],
                        yerr=[yerr_lo, yerr_hi], capsize=2.5,
                        error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
        for b, v in zip(barras, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.2, rotation=0)

    ax.set_xticks(x, rotulos_m)
    ax.set_ylabel("Desempenho (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Comparação Principal no Conjunto de Teste (barras de erro = IC 95% bootstrap)")
    ax.legend(ncol=min(n_mod, 3), frameon=True, loc="upper right")
    _salvar(fig, destino)


def plot_curvas_pr(jsons_metricas: list[Path], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 3: Painel 1x4 com curvas Precision-Recall (Macro, Dent, Hole, Rust)."""
    _configurar_estilo()
    paineis = [("macro", "Global (Macro)"), ("Dent", "Dent (amassado)"),
               ("Hole", "Hole (furo)"), ("Rust", "Rust (ferrugem)")]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8), sharey=True)
    dados = [ler_json(p) for p in jsons_metricas]

    for ax, (chave, titulo) in zip(axes, paineis):
        for i, d in enumerate(dados):
            m = d["metricas"]
            pr = d.get("pr_curvas", {})
            if chave not in pr or "recall" not in pr:
                continue
            exp = m["experimento"]
            nome = nomes_curtos.get(exp, exp)
            ap = m["mAP50"] if chave == "macro" else m.get(f"AP50_{chave}", 0)
            ax.plot(pr["recall"], pr[chave], lw=2.0,
                    color=CORES_MODELOS[i % len(CORES_MODELOS)],
                    label=f"{nome} ({ap*100:.1f}%)")
        ax.set_title(titulo)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.04)
        ax.legend(fontsize=7.3, loc="lower left", frameon=True)
    axes[0].set_ylabel("Precision (IoU ≥ 0,50)")
    fig.suptitle("Curvas Precision–Recall Comparativas no Conjunto de Teste", fontweight="bold", y=1.02)
    fig.tight_layout()
    _salvar(fig, destino)


def plot_ablacao_deltas(baseline: dict, comparados: list[tuple[str, dict, dict | None]], destino: Path):
    """Fig. 4: Ganho/perda (delta em pontos percentuais) sobre o baseline E2_yolov12n."""
    _configurar_estilo()
    labels = [c[0] for c in comparados]
    d_map = [(c[1]["mAP50"] - baseline["mAP50"]) * 100 for c in comparados]
    d_hole = [(c[1].get("AP50_Hole", 0) - baseline.get("AP50_Hole", 0)) * 100 for c in comparados]
    sig_map = [bool(c[2] and c[2].get("mAP50", {}).get("significativo_95")) for c in comparados]
    sig_hole = [bool(c[2] and c[2].get("AP50_Hole", {}).get("significativo_95")) for c in comparados]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, max(3.8, 0.55 * len(labels) + 1.5)), sharey=True)
    y = np.arange(len(labels))
    for ax, vals, sigs, titulo in [
        (axes[0], d_map, sig_map, f"Δ mAP@50 vs. Baseline ({baseline['mAP50']*100:.1f}%)"),
        (axes[1], d_hole, sig_hole, f"Δ AP@50 Hole vs. Baseline ({baseline.get('AP50_Hole',0)*100:.1f}%)"),
    ]:
        cores = ["#009E73" if v >= 0 else "#D55E00" for v in vals]
        ax.barh(y, vals, color=cores, height=0.62, edgecolor="#333333", linewidth=0.5)
        ax.axvline(0, color="black", lw=1.0)
        lim = max(5.0, max(abs(v) for v in vals) * 1.32)
        ax.set_xlim(-lim, lim)
        for yi, v, s in zip(y, vals, sigs):
            star = " *" if s else ""
            ha = "left" if v >= 0 else "right"
            dx = 0.4 if v >= 0 else -0.4
            ax.text(v + dx, yi, f"{v:+.1f} pp{star}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Diferença em pontos percentuais (pp)")
        ax.set_title(titulo)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle("Estudo de Ablação e Otimizações (* = p < 0,05 via bootstrap pareado)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _salvar(fig, destino)


def plot_por_tamanho(metricas: list[dict], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 5: AP50 estratificado pelos tercis de área (Pequeno / Médio / Grande) do teste."""
    _configurar_estilo()
    chaves = ["AP50_tercil_P", "AP50_tercil_M", "AP50_tercil_G"]
    rotulos = ["Pequeno (1º tercil)", "Médio (2º tercil)", "Grande (3º tercil)"]
    x = np.arange(3)
    n_mod = len(metricas)
    larg = 0.78 / max(n_mod, 1)

    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    for i, m in enumerate(metricas):
        nome = nomes_curtos.get(m["experimento"], m["experimento"])
        vals = [float(m.get(k, 0) or 0) * 100 for k in chaves]
        offset = (i - (n_mod - 1) / 2) * larg
        b = ax.bar(x + offset, vals, larg * 0.92, label=nome, color=CORES_MODELOS[i % len(CORES_MODELOS)])
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=7.5)
    ax.set_xticks(x, rotulos)
    ax.set_ylabel("AP@50 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Desempenho Estratificado pelo Tamanho do Dano (Tercis de Área no Teste)")
    ax.legend(ncol=min(n_mod, 3), loc="upper left", frameon=True)
    _salvar(fig, destino)


def plot_pareto(linhas_ef: list[dict], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 6: Fronteira de Pareto (mAP50 vs Latência ms e mAP50 vs GFLOPs)."""
    _configurar_estilo()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, eixo_x, rot_x, ref_30fps in [
        (axes[0], "latencia_ms", "Latência (ms / imagem, menor é melhor)", True),
        (axes[1], "GFLOPs", "Custo Computacional (GFLOPs, menor é melhor)", False),
    ]:
        pts = [(float(l[eixo_x]), float(l["mAP50"]) * 100, float(l["parametros_M"]),
                nomes_curtos.get(l["experimento"], l["experimento"]))
               for l in linhas_ef if eixo_x in l and "mAP50" in l]
        for i, (xv, yv, pm, nome) in enumerate(pts):
            tam = max(60, min(650, pm * 22))
            ax.scatter(xv, yv, s=tam, color=CORES_MODELOS[i % len(CORES_MODELOS)],
                       alpha=0.85, edgecolors="black", linewidth=0.8, zorder=3)
            ax.annotate(f"{nome}\n({pm:.1f}M)", (xv, yv), xytext=(6, 4),
                        textcoords="offset points", fontsize=7.8)
        # Fronteira de Pareto (minimizar X, maximizar Y)
        pts_ord = sorted(pts, key=lambda t: t[0])
        front = []
        melhor_y = -1.0
        for p in pts_ord:
            if p[1] > melhor_y:
                front.append(p)
                melhor_y = p[1]
        if len(front) >= 2:
            ax.plot([p[0] for p in front], [p[1] for p in front],
                    ls="--", color="#333333", lw=1.3, label="Fronteira de Pareto", zorder=2)
        if ref_30fps:
            ax.axvline(33.3, color="#D55E00", ls=":", lw=1.2, label="Tempo real (30 FPS = 33,3 ms)")
        ax.set_xlabel(rot_x)
        ax.set_ylabel("mAP@50 (%)")
        ax.set_ylim(0, 105)
        ax.legend(loc="lower right", frameon=True)
    disp = linhas_ef[0].get("dispositivo", "") if linhas_ef else ""
    fig.suptitle(f"Trade-off Precisão × Eficiência — Hardware: {disp}", fontweight="bold", y=1.02)
    fig.tight_layout()
    _salvar(fig, destino)


def plot_tide_erros(metricas: list[dict], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 7a: Decomposição de erros estilo TIDE por modelo."""
    _configurar_estilo()
    cats = [("TIDE_Loc", "Localização (Loc)", "#E69F00"),
            ("TIDE_Cls", "Classificação (Cls)", "#56B4E9"),
            ("TIDE_Dup", "Duplicata (Dup)", "#CC79A7"),
            ("TIDE_Bkg", "Falso Positivo Fundo (Bkg)", "#D55E00"),
            ("TIDE_Miss", "Omissão (Miss)", "#444444")]
    labels = [nomes_curtos.get(m["experimento"], m["experimento"]) for m in metricas]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, max(3.6, 0.55 * len(labels) + 1.5)))
    left = np.zeros(len(labels))
    for chave, rot, cor in cats:
        vals = np.array([int(m.get(chave, 0) or 0) for m in metricas], float)
        ax.barh(y, vals, left=left, label=rot, color=cor, height=0.6)
        for yi, v, lf in zip(y, vals, left):
            if v >= 12:
                ax.text(lf + v / 2, yi, f"{int(v)}", ha="center", va="center",
                        color="white", fontsize=8, fontweight="bold")
        left += vals
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Número total de erros no conjunto de teste (limiar ótimo na validação)")
    ax.set_title("Decomposição de Erros por Tipo (Estilo TIDE)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True)
    _salvar(fig, destino)


def plot_confusao_comparativa(jsons_metricas: list[Path], nomes_curtos: dict[str, str], destino: Path):
    """Fig. 7b: Matrizes de confusão normalizadas lado a lado com contagem absoluta + %."""
    _configurar_estilo()
    dados = [ler_json(p) for p in jsons_metricas]
    n = len(dados)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n + 0.6, 4.3))
    if n == 1:
        axes = [axes]
    im = None
    for ax, d in zip(axes, dados):
        M = np.array(d["matriz_confusao"], int)
        rot = d["rotulos_matriz"]
        norm = M / np.maximum(M.sum(1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(rot)):
            for j in range(len(rot)):
                if i == len(rot) - 1 and j == len(rot) - 1:
                    continue
                txt = f"{M[i, j]}\n({norm[i, j]*100:.0f}%)" if i < len(rot) - 1 else f"{M[i, j]}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.52 else "black")
        ax.set_xticks(range(len(rot)), rot, rotation=20)
        ax.set_yticks(range(len(rot)), rot)
        exp = d["metricas"]["experimento"]
        lim = d["metricas"]["limiar_conf"]
        ax.set_title(f"{nomes_curtos.get(exp, exp)}\n(limiar={lim:.2f})", fontsize=10)
        ax.set_xlabel("Previsto")
        ax.grid(False)
    axes[0].set_ylabel("Verdadeiro")
    fig.subplots_adjust(right=0.91, wspace=0.25)
    cbar_ax = fig.add_axes([0.93, 0.16, 0.018, 0.70])
    fig.colorbar(im, cax=cbar_ax, label="Proporção por linha (Recall)")
    fig.suptitle("Matrizes de Confusão Comparativas no Conjunto de Teste", fontweight="bold", y=1.02)
    _salvar(fig, destino)


def plot_qualitativo_comparativo(pasta_dados: Path, lista_test: Path, modelos: list[tuple[str, Path, float]],
                                 destino: Path, n_imgs: int = 4):
    """Fig. 9: Grade qualitativa curada lado a lado: GT | Modelo 1 | Modelo 2 | Modelo 3."""
    nomes_all = ler_lista(lista_test)
    gt_all = carregar_gt(pasta_dados, nomes_all, binario=False)
    # Seleciona imagens representativas: (1) tem Hole pequeno, (2) tem 3 classes, (3) muitos danos, (4) Dent+Rust
    escolhidas = []
    com_hole = sorted([n for n, g in gt_all.items() if (g["classes"] == 1).any()],
                      key=lambda n: min((x2 - x1) * (y2 - y1) for (x1, y1, x2, y2), c in zip(gt_all[n]["caixas"], gt_all[n]["classes"]) if c == 1))
    if com_hole:
        escolhidas.append(com_hole[0])
    tres_cls = [n for n, g in gt_all.items() if len(set(g["classes"].tolist())) == 3 and n not in escolhidas]
    if tres_cls:
        escolhidas.append(tres_cls[0])
    densas = sorted([n for n in nomes_all if n not in escolhidas], key=lambda n: -len(gt_all[n]["caixas"]))
    for n in densas:
        if len(escolhidas) >= n_imgs:
            break
        escolhidas.append(n)

    prevs = [(rot, carregar_previsoes(pj, escolhidas)[1], lim) for rot, pj, lim in modelos]
    n_cols = 1 + len(prevs)
    fig, axes = plt.subplots(len(escolhidas), n_cols, figsize=(3.6 * n_cols, 3.6 * len(escolhidas)))
    if len(escolhidas) == 1:
        axes = axes[None, :]

    def _desenhar(img_path: Path, caixas, classes_idx, scores=None):
        with Image.open(img_path) as im:
            im = im.convert("RGB")
        d = ImageDraw.Draw(im)
        esp = max(2, im.width // 220)
        for idx_b, ((x1, y1, x2, y2), c) in enumerate(zip(caixas, classes_idx)):
            cl = CLASSES[int(c)] if int(c) < len(CLASSES) else "dano"
            cor = CORES_CLASSE.get(cl, (220, 0, 0))
            d.rectangle([x1, y1, x2, y2], outline=cor, width=esp)
            lbl = f"{cl} {scores[idx_b]:.2f}" if scores is not None else cl
            tx, ty = max(0, x1), max(0, y1 - 14)
            d.rectangle([tx, ty, tx + len(lbl) * 6 + 6, ty + 14], fill=cor)
            d.text((tx + 3, ty + 1), lbl, fill=(255, 255, 255))
        return np.asarray(im)

    for r, nome in enumerate(escolhidas):
        img_p = pasta_dados / "images" / nome
        g = gt_all[nome]
        axes[r, 0].imshow(_desenhar(img_p, g["caixas"], g["classes"]))
        if r == 0:
            axes[r, 0].set_title("Ground Truth", fontweight="bold")
        axes[r, 0].set_ylabel(f"Img {r+1} ({len(g['caixas'])} danos)", fontsize=9, fontweight="bold")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])

        for c_idx, (rot, pdict, lim) in enumerate(prevs, start=1):
            p = pdict[nome]
            m = p["scores"] >= lim
            axes[r, c_idx].imshow(_desenhar(img_p, p["caixas"][m], p["classes"][m], p["scores"][m]))
            if r == 0:
                axes[r, c_idx].set_title(rot, fontweight="bold")
            axes[r, c_idx].set_xticks([]); axes[r, c_idx].set_yticks([])

    fig.suptitle("Análise Qualitativa Comparativa (Azul=Dent · Laranja=Hole · Verde=Rust)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _salvar(fig, destino)
