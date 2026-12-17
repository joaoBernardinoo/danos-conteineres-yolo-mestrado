"""
Avaliação comum: o MESMO script e o MESMO conjunto de teste para todos os modelos.

Por quê: o YOLOv1 e o YOLOv12 vêm de códigos diferentes (o repositório do YOLOv1 nem calcula mAP,
e a Ultralytics calcula do jeito dela). Então os dois exportam as previsões num formato comum e
este script calcula tudo da mesma forma.

Formato comum das previsões (JSON):
    {"modelo": "E2_yolov12n", "binario": false, "tamanho_entrada": 1024,
     "deteccoes": [{"imagem": "dmg_x.jpg", "classe": 0, "bbox": [x, y, w, h], "score": 0.87}, ...]}
    bbox em pixels da imagem ORIGINAL, no padrão COCO (canto superior esquerdo + largura e altura).

Métricas:
    mAP50, mAP50-95 e AP por classe -> pycocotools (ferramenta oficial do COCO)
    precisão, recall e F1            -> num limiar de confiança fixo, ESCOLHIDO NA VALIDAÇÃO
                                        (o que maximiza o F1), e aplicado ao teste
    matriz de confusão               -> com linha/coluna "fundo" (dano perdido / alarme falso)
    falso positivo em fotos sem dano -> % das imagens sem dano em que o modelo aponta algum dano
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from common import CLASSES, ler_json, ler_lista, ler_rotulos, salvar_csv, salvar_json, tamanho_imagem

IOU_ACERTO = 0.5
MAX_DET = 300  # detecções por imagem consideradas no mAP (mesmo valor da validação da Ultralytics)


# ----------------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------------
def carregar_gt(pasta_dados, nomes, binario=False) -> dict:
    """{nome: {"W", "H", "caixas": (N, 4) xyxy px, "classes": (N,)}}"""
    gt = {}
    for nome in nomes:
        W, H = tamanho_imagem(Path(pasta_dados) / "images" / nome)
        r = ler_rotulos(Path(pasta_dados) / "labels" / (Path(nome).stem + ".txt"))
        cx, cy, w, h = (r[:, k] for k in range(1, 5)) if len(r) else [np.zeros(0)] * 4
        caixas = np.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1) \
            if len(r) else np.zeros((0, 4))
        classes = np.zeros(len(r), int) if binario else r[:, 0].astype(int) if len(r) else np.zeros(0, int)
        gt[nome] = {"W": W, "H": H, "caixas": caixas, "classes": classes}
    return gt


def carregar_previsoes(caminho_json, nomes) -> tuple[dict, dict]:
    """Devolve (meta, {nome: {"caixas": xyxy, "scores", "classes"}}) só para as imagens de `nomes`."""
    p = ler_json(caminho_json)
    por_img = {n: {"caixas": [], "scores": [], "classes": []} for n in nomes}
    for d in p["deteccoes"]:
        if d["imagem"] in por_img:
            x, y, w, h = d["bbox"]
            por_img[d["imagem"]]["caixas"].append([x, y, x + w, y + h])
            por_img[d["imagem"]]["scores"].append(d["score"])
            por_img[d["imagem"]]["classes"].append(0 if p.get("binario") else d["classe"])
    for v in por_img.values():
        v["caixas"] = np.array(v["caixas"], float).reshape(-1, 4)
        v["scores"] = np.array(v["scores"], float)
        v["classes"] = np.array(v["classes"], int)
    meta = {k: v for k, v in p.items() if k != "deteccoes"}
    return meta, por_img


def iou_matriz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


# ----------------------------------------------------------------------------
# mAP com pycocotools
# ----------------------------------------------------------------------------
def map_coco(gt: dict, prev: dict, classes: list[str]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ids = {n: i + 1 for i, n in enumerate(gt)}
    imgs, anns, k = [], [], 1
    for n, g in gt.items():
        imgs.append({"id": ids[n], "file_name": n, "width": g["W"], "height": g["H"]})
        for (x1, y1, x2, y2), c in zip(g["caixas"], g["classes"]):
            anns.append({"id": k, "image_id": ids[n], "category_id": int(c) + 1, "iscrowd": 0,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
            k += 1
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    res = [{"image_id": ids[n], "category_id": int(c) + 1, "score": float(s),
            "bbox": [x1, y1, x2 - x1, y2 - y1]}
           for n, p in prev.items() for (x1, y1, x2, y2), s, c in zip(p["caixas"], p["scores"], p["classes"])]
    out = {"mAP50": 0.0, "mAP50-95": 0.0, "AP50_S": float("nan"), "AP50_M": float("nan"),
           "AP50_L": float("nan"), "AR10": 0.0, "AR300": 0.0}
    out.update({f"AP50_{c}": 0.0 for c in classes}); out.update({f"AP50-95_{c}": 0.0 for c in classes})
    if not res:
        return out
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {"images": imgs, "annotations": anns, "categories": cats}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(res)
        E = COCOeval(coco_gt, coco_dt, "bbox")
        E.params.maxDets = [1, 10, MAX_DET]
        E.evaluate(); E.accumulate(); E.summarize()
    # Calculamos direto da curva (em vez de E.stats), porque o resumo da pycocotools fixa 100
    # detecções por imagem para o mAP50-95 e nós usamos MAX_DET.
    prec = E.eval["precision"]  # [IoU (10), recall (101), classe, área, maxDets]
    rec = E.eval["recall"]      # [IoU (10), classe, área, maxDets]
    todas, em50 = prec[:, :, :, 0, -1], prec[0, :, :, 0, -1]
    out["mAP50-95"] = float(todas[todas > -1].mean()) if (todas > -1).any() else 0.0
    out["mAP50"] = float(em50[em50 > -1].mean()) if (em50 > -1).any() else 0.0
    for idx_a, rot_a in [(1, "S"), (2, "M"), (3, "L")]:
        p50_a = prec[0, :, :, idx_a, -1]
        out[f"AP50_{rot_a}"] = float(p50_a[p50_a > -1].mean()) if (p50_a > -1).any() else float("nan")
    r10, r300 = rec[:, :, 0, 1], rec[:, :, 0, 2]
    out["AR10"] = float(r10[r10 > -1].mean()) if (r10 > -1).any() else 0.0
    out["AR300"] = float(r300[r300 > -1].mean()) if (r300 > -1).any() else 0.0
    pr_curvas = {"recall": np.linspace(0.0, 1.0, prec.shape[1]).round(4).tolist()}
    pr_por_cls = []
    for i, c in enumerate(classes):
        p_all, p50 = prec[:, :, i, 0, -1], prec[0, :, i, 0, -1]
        out[f"AP50-95_{c}"] = float(p_all[p_all > -1].mean()) if (p_all > -1).any() else float("nan")
        out[f"AP50_{c}"] = float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan")
        curva_c = np.where(p50 > -1, p50, 0.0)
        pr_curvas[c] = np.round(curva_c, 4).tolist()
        pr_por_cls.append(curva_c)
    pr_curvas["macro"] = np.round(np.mean(pr_por_cls, axis=0), 4).tolist() if pr_por_cls else []
    out["_pr_curvas"] = pr_curvas
    return out


def map_por_tercil_area(gt: dict, prev: dict, classes: list[str]) -> dict:
    """AP50 estratificado pelos tercis de área (P/M/G) do próprio conjunto de teste."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    areas = [(x2 - x1) * (y2 - y1) for g in gt.values() for (x1, y1, x2, y2) in g["caixas"]]
    if len(areas) < 6:
        return {"AP50_tercil_P": float("nan"), "AP50_tercil_M": float("nan"), "AP50_tercil_G": float("nan")}
    q1, q2 = np.quantile(areas, [1 / 3, 2 / 3])
    ids = {n: i + 1 for i, n in enumerate(gt)}
    imgs, anns, k = [], [], 1
    for n, g in gt.items():
        imgs.append({"id": ids[n], "file_name": n, "width": g["W"], "height": g["H"]})
        for (x1, y1, x2, y2), c in zip(g["caixas"], g["classes"]):
            anns.append({"id": k, "image_id": ids[n], "category_id": int(c) + 1, "iscrowd": 0,
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
            k += 1
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    res = [{"image_id": ids[n], "category_id": int(c) + 1, "score": float(s),
            "bbox": [x1, y1, x2 - x1, y2 - y1]}
           for n, p in prev.items() for (x1, y1, x2, y2), s, c in zip(p["caixas"], p["scores"], p["classes"])]
    if not res:
        return {"AP50_tercil_P": 0.0, "AP50_tercil_M": 0.0, "AP50_tercil_G": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {"images": imgs, "annotations": anns, "categories": cats}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(res)
        E = COCOeval(coco_gt, coco_dt, "bbox")
        E.params.maxDets = [1, 10, MAX_DET]
        E.params.areaRng = [[0, 1e10], [0, float(q1)], [float(q1), float(q2)], [float(q2), 1e10]]
        E.params.areaRngLbl = ["all", "P", "M", "G"]
        E.evaluate(); E.accumulate()
    prec = E.eval["precision"]
    out = {}
    for idx_a, rot_a in [(1, "P"), (2, "M"), (3, "G")]:
        p50 = prec[0, :, :, idx_a, -1]
        out[f"AP50_tercil_{rot_a}"] = float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan")
    return out


# ----------------------------------------------------------------------------
# Precisão, recall, F1 e escolha do limiar
# ----------------------------------------------------------------------------
def casar_deteccoes(gt: dict, prev: dict, n_classes: int):
    """Casamento guloso por score (padrão COCO), por classe, com IoU >= 0,5.
    Devolve (scores, acerto, classe) de todas as detecções e o nº de caixas reais por classe.
    Como o casamento segue a ordem do score, o resultado para qualquer limiar t é só filtrar
    score >= t (não precisa casar de novo)."""
    scores, acertos, classes = [], [], []
    n_gt = np.zeros(n_classes, int)
    for n, g in gt.items():
        p = prev[n]
        for c in range(n_classes):
            gc = g["caixas"][g["classes"] == c]
            n_gt[c] += len(gc)
            m = p["classes"] == c
            pc, sc = p["caixas"][m], p["scores"][m]
            ordem = np.argsort(-sc)
            pc, sc = pc[ordem], sc[ordem]
            ious = iou_matriz(pc, gc)
            usado = np.zeros(len(gc), bool)
            for i in range(len(pc)):
                ok = False
                if len(gc):
                    cand = np.where(~usado, ious[i], -1)
                    j = int(cand.argmax())
                    if cand[j] >= IOU_ACERTO:
                        usado[j], ok = True, True
                scores.append(sc[i]); acertos.append(ok); classes.append(c)
    return np.array(scores), np.array(acertos, bool), np.array(classes, int), n_gt


def prf(scores, acertos, classes, n_gt, limiar, classe=None):
    m = scores >= limiar
    if classe is not None:
        m &= classes == classe
        total_gt = n_gt[classe]
    else:
        total_gt = n_gt.sum()
    tp = int(acertos[m].sum()); fp = int(m.sum() - tp); fn = int(total_gt - tp)
    p = tp / max(tp + fp, 1); r = tp / max(total_gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return float(p), float(r), float(f1), tp, fp, fn


def escolher_limiar(gt_val, prev_val, n_classes) -> tuple[float, np.ndarray, np.ndarray]:
    """Limiar de confiança que maximiza o F1 (todas as classes juntas) na VALIDAÇÃO."""
    s, a, c, n_gt = casar_deteccoes(gt_val, prev_val, n_classes)
    grade = np.round(np.arange(0.01, 0.96, 0.01), 2)
    f1s = np.array([prf(s, a, c, n_gt, t)[2] for t in grade])
    return float(grade[int(f1s.argmax())]), grade, f1s


def escolher_limiares_por_classe(gt_val, prev_val, n_classes) -> list[float]:
    """E5.4: escolhe um limiar de confiança ótimo por classe na VALIDAÇÃO (maximiza F1_c)."""
    s, a, c, n_gt = casar_deteccoes(gt_val, prev_val, n_classes)
    grade = np.round(np.arange(0.05, 0.91, 0.01), 2)
    limiares = []
    for k in range(n_classes):
        f1s = np.array([prf(s, a, c, n_gt, t, classe=k)[2] for t in grade])
        limiares.append(float(grade[int(f1s.argmax())]))
    return limiares


def decomposicao_erros_tide(gt: dict, prev: dict, n_classes: int, limiar: float) -> dict:
    """Decomposição de erros estilo TIDE no limiar escolhido:
    - Loc: mesma classe, 0.1 <= IoU < 0.5
    - Cls: classe diferente, IoU >= 0.5
    - Dup: mesma classe, IoU >= 0.5, mas GT já casado por score maior
    - Bkg: IoU < 0.1 com qualquer GT (falso positivo puro de fundo)
    - Miss: GT sem nenhuma predição (de qualquer classe) com IoU >= 0.1
    """
    cont = {"TP": 0, "Loc": 0, "Cls": 0, "Dup": 0, "Bkg": 0, "Miss": 0}
    for n, g in gt.items():
        p = prev[n]
        m = p["scores"] >= limiar
        pc, sc, pk = p["caixas"][m], p["scores"][m], p["classes"][m]
        ordem = np.argsort(-sc)
        pc, sc, pk = pc[ordem], sc[ordem], pk[ordem]
        gc, gk = g["caixas"], g["classes"]
        usado_g = np.zeros(len(gc), bool)
        gt_tocado = np.zeros(len(gc), bool)
        ious = iou_matriz(pc, gc)
        for i in range(len(pc)):
            if len(gc) == 0:
                cont["Bkg"] += 1
                continue
            row = ious[i]
            gt_tocado |= (row >= 0.1)
            mesma = (gk == pk[i])
            # 1) TP: mesma classe, IoU >= 0.5, GT ainda livre
            cand_tp = np.where(mesma & (~usado_g), row, -1.0)
            if cand_tp.max() >= IOU_ACERTO:
                usado_g[int(cand_tp.argmax())] = True
                cont["TP"] += 1
                continue
            # 2) Dup: mesma classe, IoU >= 0.5, GT já usado
            cand_dup = np.where(mesma & usado_g, row, -1.0)
            if cand_dup.max() >= IOU_ACERTO:
                cont["Dup"] += 1
                continue
            # 3) Cls: classe diferente, IoU >= 0.5
            cand_cls = np.where(~mesma, row, -1.0)
            if cand_cls.max() >= IOU_ACERTO:
                cont["Cls"] += 1
                continue
            # 4) Loc: mesma classe, 0.1 <= IoU < 0.5 (ou qualquer classe 0.1 <= IoU < 0.5)
            if row.max() >= 0.1:
                cont["Loc"] += 1
            else:
                cont["Bkg"] += 1
        cont["Miss"] += int((~usado_g & ~gt_tocado).sum())
    return cont


def _casar_por_imagem(gt: dict, prev: dict, n_classes: int):
    """Pré-casa detecções por imagem para bootstrap rápido (B=1000 em <2s)."""
    nomes = list(gt.keys())
    por_img = []
    for n in nomes:
        g, p = gt[n], prev[n]
        sc_list, ac_list, cl_list = [], [], []
        n_gt = np.zeros(n_classes, int)
        for c in range(n_classes):
            gc = g["caixas"][g["classes"] == c]
            n_gt[c] = len(gc)
            m = p["classes"] == c
            pc, sc = p["caixas"][m], p["scores"][m]
            ordem = np.argsort(-sc)
            pc, sc = pc[ordem], sc[ordem]
            ious = iou_matriz(pc, gc)
            usado = np.zeros(len(gc), bool)
            for i in range(len(pc)):
                ok = False
                if len(gc):
                    cand = np.where(~usado, ious[i], -1)
                    j = int(cand.argmax())
                    if cand[j] >= IOU_ACERTO:
                        usado[j], ok = True, True
                sc_list.append(sc[i]); ac_list.append(ok); cl_list.append(c)
        por_img.append((np.array(sc_list, float), np.array(ac_list, bool), np.array(cl_list, int), n_gt))
    return por_img


def _ap50_101(scores: np.ndarray, acertos: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    ordem = np.argsort(-scores)
    tp = np.cumsum(acertos[ordem])
    fp = np.cumsum(~acertos[ordem])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1)
    # envelope monotônico (interpolação 101 pontos padrão COCO)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r_grid = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(rec, r_grid, side="left")
    p_interp = np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)
    return float(p_interp.mean())


def bootstrap_ci(gt: dict, prev: dict, classes: list[str], limiar: float,
                 n_boot: int = 1000, seed: int = 42) -> dict:
    """Bootstrap não-paramétrico por imagem (B=1000) para IC 95% de mAP50, AP50 por classe e F1_macro."""
    nc = len(classes)
    por_img = _casar_por_imagem(gt, prev, nc)
    n_imgs = len(por_img)
    rng = np.random.default_rng(seed)
    amostras = {k: [] for k in ["mAP50", "F1_macro"] + [f"AP50_{c}" for c in classes]}
    for _ in range(n_boot):
        idx = rng.integers(0, n_imgs, size=n_imgs)
        sc = np.concatenate([por_img[i][0] for i in idx]) if n_imgs else np.zeros(0)
        ac = np.concatenate([por_img[i][1] for i in idx]) if n_imgs else np.zeros(0, bool)
        cl = np.concatenate([por_img[i][2] for i in idx]) if n_imgs else np.zeros(0, int)
        n_gt = np.sum([por_img[i][3] for i in idx], axis=0)
        aps, f1s = [], []
        for k, c in enumerate(classes):
            mk = cl == k
            ap = _ap50_101(sc[mk], ac[mk], int(n_gt[k]))
            amostras[f"AP50_{c}"].append(ap)
            if not np.isnan(ap):
                aps.append(ap)
            _, _, fk, *_ = prf(sc, ac, cl, n_gt, limiar, classe=k)
            f1s.append(fk)
        amostras["mAP50"].append(float(np.mean(aps)) if aps else 0.0)
        amostras["F1_macro"].append(float(np.mean(f1s)) if f1s else 0.0)
    out = {}
    for k, vals in amostras.items():
        v = np.array([x for x in vals if not np.isnan(x)])
        if len(v):
            lo, hi = np.percentile(v, [2.5, 97.5])
            out[f"{k}_ic95_inf"] = round(float(lo), 4)
            out[f"{k}_ic95_sup"] = round(float(hi), 4)
    return out


def bootstrap_pareado(gt: dict, prev_a: dict, prev_b: dict, classes: list[str],
                      n_boot: int = 1000, seed: int = 42) -> dict:
    """Teste bootstrap pareado (A - B) por imagem para mAP50 e AP50 por classe."""
    nc = len(classes)
    pi_a = _casar_por_imagem(gt, prev_a, nc)
    pi_b = _casar_por_imagem(gt, prev_b, nc)
    n_imgs = len(pi_a)
    rng = np.random.default_rng(seed)
    deltas = {k: [] for k in ["mAP50"] + [f"AP50_{c}" for c in classes]}
    for _ in range(n_boot):
        idx = rng.integers(0, n_imgs, size=n_imgs)
        def _eval(pi):
            sc = np.concatenate([pi[i][0] for i in idx])
            ac = np.concatenate([pi[i][1] for i in idx])
            cl = np.concatenate([pi[i][2] for i in idx])
            n_gt = np.sum([pi[i][3] for i in idx], axis=0)
            res = {}
            aps = []
            for k, c in enumerate(classes):
                mk = cl == k
                ap = _ap50_101(sc[mk], ac[mk], int(n_gt[k]))
                res[f"AP50_{c}"] = ap
                if not np.isnan(ap):
                    aps.append(ap)
            res["mAP50"] = float(np.mean(aps)) if aps else 0.0
            return res
        ra, rb = _eval(pi_a), _eval(pi_b)
        for k in deltas:
            if not (np.isnan(ra[k]) or np.isnan(rb[k])):
                deltas[k].append(ra[k] - rb[k])
    out = {}
    for k, vals in deltas.items():
        v = np.array(vals)
        if len(v):
            lo, hi = np.percentile(v, [2.5, 97.5])
            p_val = 2 * min(float(np.mean(v <= 0)), float(np.mean(v >= 0)))
            out[k] = {"delta": round(float(v.mean()), 4),
                      "ic95_inf": round(float(lo), 4),
                      "ic95_sup": round(float(hi), 4),
                      "p_valor": round(min(p_val, 1.0), 4),
                      "significativo_95": bool(lo > 0 or hi < 0)}
    return out


# ----------------------------------------------------------------------------
# Matriz de confusão e falsos positivos
# ----------------------------------------------------------------------------
def matriz_confusao(gt, prev, n_classes, limiar) -> np.ndarray:
    """Linhas = classe verdadeira (+ fundo), colunas = classe prevista (+ fundo).
    [classe, fundo] = dano perdido; [fundo, classe] = alarme falso."""
    M = np.zeros((n_classes + 1, n_classes + 1), int)
    fundo = n_classes
    for n, g in gt.items():
        p = prev[n]
        m = p["scores"] >= limiar
        pc, pk = p["caixas"][m], p["classes"][m]
        ious = iou_matriz(g["caixas"], pc)
        usado_g, usado_p = np.zeros(len(g["caixas"]), bool), np.zeros(len(pc), bool)
        if ious.size:
            for gi, pi in sorted(zip(*np.where(ious >= IOU_ACERTO)), key=lambda t: -ious[t]):
                if not usado_g[gi] and not usado_p[pi]:
                    usado_g[gi] = usado_p[pi] = True
                    M[g["classes"][gi], pk[pi]] += 1
        for gi in np.flatnonzero(~usado_g):
            M[g["classes"][gi], fundo] += 1
        for pi in np.flatnonzero(~usado_p):
            M[fundo, pk[pi]] += 1
    return M


def falsos_positivos_sem_dano(gt, prev, limiar) -> dict:
    sem = [n for n, g in gt.items() if len(g["caixas"]) == 0]
    if not sem:
        return {"imagens_sem_dano": 0, "%_sem_dano_com_alarme": None, "alarmes_por_imagem_sem_dano": None}
    n_det = [int((prev[n]["scores"] >= limiar).sum()) for n in sem]
    return {"imagens_sem_dano": len(sem),
            "%_sem_dano_com_alarme": round(float(100 * np.mean([k > 0 for k in n_det])), 1),
            "alarmes_por_imagem_sem_dano": round(float(np.mean(n_det)), 2)}


# ----------------------------------------------------------------------------
# Função principal
# ----------------------------------------------------------------------------
def avaliar(pasta_dados, lista_test, prev_test, lista_val=None, prev_val=None, saida=None, nome=None):
    """Avalia um modelo no teste. Se receber as previsões da validação, escolhe o limiar nela."""
    nomes_t = ler_lista(lista_test)
    meta, pt = carregar_previsoes(prev_test, nomes_t)
    binario = bool(meta.get("binario"))
    classes = ["dano"] if binario else CLASSES
    nc = len(classes)
    nome = nome or meta.get("modelo", Path(prev_test).stem)
    gt_t = carregar_gt(pasta_dados, nomes_t, binario)

    linha = {"experimento": nome, "tarefa": "binária" if binario else "3 classes",
             "entrada_px": meta.get("tamanho_entrada")}
    res_map = map_coco(gt_t, pt, classes)
    pr_curvas = res_map.pop("_pr_curvas", {})
    linha.update({k: round(v, 4) if isinstance(v, float) and not np.isnan(v) else v for k, v in res_map.items()})
    res_terc = map_por_tercil_area(gt_t, pt, classes)
    linha.update({k: round(v, 4) if isinstance(v, float) and not np.isnan(v) else v for k, v in res_terc.items()})

    if prev_val and lista_val:
        nomes_v = ler_lista(lista_val)
        _, pv = carregar_previsoes(prev_val, nomes_v)
        gt_v = carregar_gt(pasta_dados, nomes_v, binario)
        limiar, grade, f1s = escolher_limiar(gt_v, pv, nc)
        limiares_cls = escolher_limiares_por_classe(gt_v, pv, nc)
        origem = "validação"
    else:
        limiar, grade, f1s = escolher_limiar(gt_t, pt, nc)
        limiares_cls = escolher_limiares_por_classe(gt_t, pt, nc)
        origem = "TESTE (atenção: sem previsões de validação)"
    s, a, c, n_gt = casar_deteccoes(gt_t, pt, nc)
    p, r, f1, tp, fp, fn = prf(s, a, c, n_gt, limiar)
    linha.update({"limiar_conf": limiar, "limiar_escolhido_em": origem,
                  "precisao": round(p, 4), "recall": round(r, 4), "F1": round(f1, 4),
                  "VP": tp, "FP": fp, "FN": fn})
    f1s_cls, f1s_cls_opt = [], []
    for k, cl in enumerate(classes):
        pk, rk, fk, *_ = prf(s, a, c, n_gt, limiar, classe=k)
        f1s_cls.append(fk)
        linha.update({f"P_{cl}": round(pk, 4), f"R_{cl}": round(rk, 4), f"F1_{cl}": round(fk, 4)})
        _, _, fk_opt, *_ = prf(s, a, c, n_gt, limiares_cls[k], classe=k)
        f1s_cls_opt.append(fk_opt)
        linha[f"F1_{cl}_limiar_cls"] = round(fk_opt, 4)
        linha[f"limiar_{cl}"] = limiares_cls[k]
    linha["F1_macro"] = round(float(np.mean(f1s_cls)), 4)
    linha["F1_macro_limiar_cls"] = round(float(np.mean(f1s_cls_opt)), 4)
    linha.update(falsos_positivos_sem_dano(gt_t, pt, limiar))
    tide = decomposicao_erros_tide(gt_t, pt, nc, limiar)
    for tk, tv in tide.items():
        linha[f"TIDE_{tk}"] = tv
    ci = bootstrap_ci(gt_t, pt, classes, limiar, n_boot=1000, seed=42)
    linha.update(ci)

    if saida:
        saida = Path(saida); saida.mkdir(parents=True, exist_ok=True)
        M = matriz_confusao(gt_t, pt, nc, limiar)
        _plot_confusao(M, classes, saida / f"confusao_{nome}.png", f"{nome} (limiar {limiar:.2f})")
        _plot_f1(grade, f1s, limiar, saida / f"f1_limiar_{nome}.png", nome, origem)
        salvar_json({"metricas": linha, "matriz_confusao": M.tolist(),
                     "rotulos_matriz": classes + ["fundo"], "pr_curvas": pr_curvas,
                     "tide": tide}, saida / f"metricas_{nome}.json")
    return linha


def _plot_confusao(M, classes, destino, titulo):
    rot = classes + ["fundo"]
    fig, ax = plt.subplots(figsize=(1.3 * len(rot) + 2, 1.1 * len(rot) + 1.5))
    norm = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(rot)):
        for j in range(len(rot)):
            if i == len(rot) - 1 and j == len(rot) - 1:
                continue
            ax.text(j, i, f"{M[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(rot)), rot); ax.set_yticks(range(len(rot)), rot)
    ax.set_xlabel("previsto"); ax.set_ylabel("verdadeiro"); ax.set_title(titulo, fontsize=10)
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def _plot_f1(grade, f1s, limiar, destino, nome, origem):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(grade, f1s)
    ax.axvline(limiar, color="k", ls="--", label=f"limiar = {limiar:.2f}")
    ax.set_xlabel("limiar de confiança"); ax.set_ylabel("F1")
    ax.set_title(f"{nome}: F1 x limiar ({origem.split(' ')[0]})", fontsize=10); ax.legend()
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


def desenhar_exemplos(pasta_dados, lista, prev_json, limiar, destino, n=6, seed=0, lado=420):
    """Grade de imagens do teste: caixas reais em verde, previstas em vermelho."""
    nomes = [x for x in ler_lista(lista) if len(ler_rotulos(Path(pasta_dados) / "labels" / (Path(x).stem + ".txt")))]
    rng = np.random.default_rng(seed)
    nomes = list(rng.choice(nomes, size=min(n, len(nomes)), replace=False))
    meta, prev = carregar_previsoes(prev_json, nomes)
    classes = ["dano"] if meta.get("binario") else CLASSES
    gt = carregar_gt(pasta_dados, nomes, bool(meta.get("binario")))
    cols = 3
    folha = Image.new("RGB", (cols * lado, ((len(nomes) + cols - 1) // cols) * lado), "white")
    for k, nome in enumerate(nomes):
        with Image.open(Path(pasta_dados) / "images" / nome) as im:
            im = im.convert("RGB")
        d = ImageDraw.Draw(im)
        esp = max(2, im.width // 300)
        for (x1, y1, x2, y2) in gt[nome]["caixas"]:
            d.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=esp)
        p = prev[nome]
        for (x1, y1, x2, y2), s, c in zip(p["caixas"], p["scores"], p["classes"]):
            if s >= limiar:
                d.rectangle([x1, y1, x2, y2], outline=(230, 0, 0), width=esp)
                d.text((x1 + 3, y1 + 2), f"{classes[c]} {s:.2f}", fill=(255, 40, 40))
        im.thumbnail((lado - 6, lado - 6))
        folha.paste(im, ((k % cols) * lado + 3, (k // cols) * lado + 3))
    folha.save(destino, quality=90)
    return destino


def tabela(linhas: list[dict], destino=None, colunas=None):
    import pandas as pd
    df = pd.DataFrame(linhas)
    if colunas:
        df = df[[c for c in colunas if c in df.columns]]
    if destino:
        salvar_csv(df.to_dict("records"), destino)
    return df
